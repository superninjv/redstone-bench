"""FarmOptEnv: deterministic bounding-box RL environment for Minecraft farm design & optimization.

An agent builds or modifies a farm strictly inside a W×H×D bounding box (starting from empty
void or a seed schematic) and receives exact, deterministic scalar rewards measured by the real
Java Edition MC 26.3 + Carpet verification oracle:
  items_per_hour, effective_mspt, items_per_hour_per_mspt, items_per_hour_per_block.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..litematic import load_litematic
from ..oracle import OracleRunner, verify_farm
from ..patch import inspect_region_window, write_volume_to_litematic
from ..volume import BlockState, Coord, Volume


@dataclass
class FarmTask:
    size: tuple[int, int, int]
    target_item: str
    seed_schematic: str | None = None
    ticks: int = 6000
    warmup_ticks: int = 200
    random_tick_speed: int = 3
    spawn_mobs: bool = False
    origin: Coord = (0, 64, 0)
    afk_local: Coord | None = None


class FarmOptEnv:
    """Gym-style RL environment for designing high-yield, low-MSPT farms in a fixed bounding box."""

    def __init__(
        self,
        task: FarmTask,
        runner: OracleRunner,
        work_dir: str,
        max_steps: int = 25,
        reward_mode: str = "delta",
    ) -> None:
        self.task = task
        self.runner = runner
        self.work_dir = work_dir
        self.max_steps = max_steps
        self.reward_mode = reward_mode

        os.makedirs(self.work_dir, exist_ok=True)
        self._cur_path = os.path.join(self.work_dir, "farm_opt_cur.litematic")
        self._vol: Volume | None = None
        self._afk_local: Coord | None = None
        self._step_idx = 0
        self._best_score = 0.0
        self._last_eval: dict[str, Any] | None = None
        self._last_region_view: dict[str, Any] | None = None

    def close(self) -> None:
        if os.path.exists(self._cur_path):
            os.remove(self._cur_path)

    def _in_bounds(self, x: int, y: int, z: int) -> bool:
        sx, sy, sz = self.task.size
        return 0 <= x < sx and 0 <= y < sy and 0 <= z < sz

    def _set_block_in_vol(self, x: int, y: int, z: int, block: str, props: dict[str, str] | None = None) -> bool:
        assert self._vol is not None
        if not self._in_bounds(x, y, z):
            return False
        short = block.split(":", 1)[1] if ":" in block else block
        if short in ("air", "cave_air", "void_air"):
            self._vol.blocks.pop((x, y, z), None)
            self._vol.block_entities.pop((x, y, z), None)
            return True
        norm_props = tuple(sorted((str(k), str(v)) for k, v in (props or {}).items()))
        self._vol.blocks[(x, y, z)] = BlockState(name=short, props=norm_props)
        return True

    def _build_obs(self) -> dict[str, Any]:
        assert self._vol is not None
        hist = Counter(bs.name for bs in self._vol.blocks.values())
        return {
            "size": list(self.task.size),
            "volume_blocks": self.task.size[0] * self.task.size[1] * self.task.size[2],
            "target_item": self.task.target_item,
            "non_air_blocks": len(self._vol.blocks),
            "block_histogram": dict(hist.most_common(20)),
            "afk_local": list(self._afk_local) if self._afk_local else None,
            "steps_remaining": self.max_steps - self._step_idx,
            "best_score": round(self._best_score, 3),
            "last_eval": self._last_eval,
            "region_view": self._last_region_view,
            "action_schema": [
                "set_block(pos=[x,y,z], block='...', props={...})",
                "batch_set_blocks(blocks=[{pos, block, props}, ...])",
                "fill_box(p1=[x1,y1,z1], p2=[x2,y2,z2], block='...', props={...})",
                "remove_block(pos=[x,y,z])",
                "set_afk(pos=[x,y,z])",
                "inspect_region(pos=[x,y,z], radius=3)",
                "evaluate()",
            ],
        }

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step_idx = 0
        self._best_score = 0.0
        self._last_eval = None
        self._last_region_view = None
        self._afk_local = self.task.afk_local

        if self.task.seed_schematic:
            loaded = load_litematic(self.task.seed_schematic)
            xs = [c[0] for c in loaded.blocks] or [0]
            ys = [c[1] for c in loaded.blocks] or [0]
            zs = [c[2] for c in loaded.blocks] or [0]
            mx, my, mz = min(xs), min(ys), min(zs)
            vol = Volume(name=f"farm_opt_{self.task.target_item}", size=self.task.size)
            for (x, y, z), bs in loaded.blocks.items():
                lx, ly, lz = x - mx, y - my, z - mz
                if self._in_bounds(lx, ly, lz):
                    vol.blocks[(lx, ly, lz)] = bs
            for (x, y, z), te in loaded.block_entities.items():
                lx, ly, lz = x - mx, y - my, z - mz
                if self._in_bounds(lx, ly, lz):
                    vol.block_entities[(lx, ly, lz)] = te
            self._vol = vol
        else:
            self._vol = Volume(name=f"farm_opt_{self.task.target_item}", size=self.task.size)

        return self._build_obs(), {"seed_schematic": self.task.seed_schematic}

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        assert self._vol is not None, "Call reset() before step()"
        self._step_idx += 1
        atype = str(action.get("type", ""))
        info: dict[str, Any] = {"action_type": atype}
        reward = 0.0
        terminated = False

        if atype == "set_block":
            p = action["pos"]
            ok = self._set_block_in_vol(int(p[0]), int(p[1]), int(p[2]), str(action["block"]), action.get("props"))
            if not ok:
                info["error"] = f"Position {p} outside bounding box {self.task.size}"
                reward = -0.1
        elif atype == "batch_set_blocks":
            applied = rejected = 0
            for item in action.get("blocks", []):
                p = item["pos"]
                if self._set_block_in_vol(int(p[0]), int(p[1]), int(p[2]), str(item["block"]), item.get("props")):
                    applied += 1
                else:
                    rejected += 1
            info["applied"] = applied
            info["rejected"] = rejected
            if rejected > 0:
                reward = -0.05
        elif atype == "fill_box":
            p1, p2 = action["p1"], action["p2"]
            x1, x2 = sorted((int(p1[0]), int(p2[0])))
            y1, y2 = sorted((int(p1[1]), int(p2[1])))
            z1, z2 = sorted((int(p1[2]), int(p2[2])))
            applied = rejected = 0
            for x in range(x1, x2 + 1):
                for y in range(y1, y2 + 1):
                    for z in range(z1, z2 + 1):
                        if self._set_block_in_vol(x, y, z, str(action["block"]), action.get("props")):
                            applied += 1
                        else:
                            rejected += 1
            info["applied"] = applied
            info["rejected"] = rejected
            if rejected > 0:
                reward = -0.05
        elif atype == "remove_block":
            p = action["pos"]
            if not self._set_block_in_vol(int(p[0]), int(p[1]), int(p[2]), "air"):
                info["error"] = f"Position {p} outside bounding box {self.task.size}"
                reward = -0.1
        elif atype == "set_afk":
            p = action["pos"]
            self._afk_local = (int(p[0]), int(p[1]), int(p[2]))
        elif atype == "inspect_region":
            p = action["pos"]
            r = int(action.get("radius", 3))
            self._last_region_view = inspect_region_window(self._vol, (int(p[0]), int(p[1]), int(p[2])), radius=min(6, max(1, r)))
        elif atype == "evaluate":
            if not self._vol.blocks:
                info["error"] = "Cannot evaluate an empty bounding box"
                reward = -0.1
            else:
                write_volume_to_litematic(self._vol, self._cur_path)
                ev = verify_farm(
                    schematic_path=self._cur_path,
                    runner=self.runner,
                    origin=self.task.origin,
                    afk_local=self._afk_local,
                    ticks=self.task.ticks,
                    warmup_ticks=self.task.warmup_ticks,
                    random_tick_speed=self.task.random_tick_speed,
                    spawn_mobs=self.task.spawn_mobs,
                    keep_pasted=False,
                )
                self._last_eval = ev
                target_short = self.task.target_item.split(":", 1)[-1]
                target_rate = float(ev["per_item_per_hour"].get(target_short, 0.0))
                mspt = float(ev["sprint"]["effective_mspt"])
                # Primary scalar score: target items/hr normalized by MSPT cost
                score = target_rate / max(mspt, 0.1)
                if self.reward_mode == "delta":
                    reward = round(score - self._best_score, 4)
                else:
                    reward = round(score, 4)
                if score > self._best_score:
                    self._best_score = score
                info["target_items_per_hour"] = target_rate
                info["score"] = round(score, 4)
        else:
            info["error"] = f"Unknown action type '{atype}'"
            reward = -0.1

        truncated = (not terminated) and (self._step_idx >= self.max_steps)
        return self._build_obs(), reward, terminated, truncated, info
