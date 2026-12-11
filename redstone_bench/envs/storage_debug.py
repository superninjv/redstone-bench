"""StorageDebugEnv: SWE-bench-style RL environment for debugging real TMC storage circuits.

Programmatically injects realistic redstone/storage bugs (missing locking torch, cut dust,
broken repeater, flipped comparator mode, rotated delivery hopper) into real .litematic
schematics, then grades agent repairs against the real Java Edition MC 26.3 + Carpet oracle.
"""

from __future__ import annotations

import os
import random
import shutil
from dataclasses import dataclass
from typing import Any

from ..configure import configure_litematic_filters, detect_filter_slices
from ..graph import extract_circuit_graph
from ..litematic import load_litematic
from ..oracle import OracleRunner, verify_storage_sort
from ..patch import inspect_region_window, patch_litematic
from ..volume import Coord

BUG_TYPES = (
    "missing_torch",
    "cut_wire",
    "missing_repeater",
    "comparator_subtract",
    "rotated_hopper",
)


@dataclass
class StorageTask:
    schematic_path: str
    inject_items: dict[str, int]
    input_pos_local: Coord | None = None
    input_mode: str = "container"
    ticks: int = 400
    origin: Coord = (0, 64, 0)
    target_slice_index: int | None = None


@dataclass
class BugManifest:
    bug_type: str
    pos: Coord
    original_block: str
    original_props: dict[str, str]
    description: str


def inject_storage_bug(
    in_path: str,
    out_path: str,
    rng: random.Random,
    bug_type: str | None = None,
    near_pos: Coord | None = None,
    near_radius: int = 3,
) -> BugManifest:
    """Inject a realistic redstone/storage fault into a working .litematic and return ground truth."""
    vol = load_litematic(in_path)
    candidates_by_type: dict[str, list[tuple[Coord, str, dict[str, str]]]] = {k: [] for k in BUG_TYPES}

    def in_scope(c: Coord) -> bool:
        if near_pos is None:
            return True
        return (
            abs(c[0] - near_pos[0]) <= near_radius
            and abs(c[1] - near_pos[1]) <= near_radius
            and abs(c[2] - near_pos[2]) <= near_radius
        )

    for pos, bs in vol.blocks.items():
        if not in_scope(pos):
            continue
        props = dict(bs.props)
        if bs.name in ("redstone_wall_torch", "redstone_torch"):
            candidates_by_type["missing_torch"].append((pos, bs.name, props))
        elif bs.name == "redstone_wire":
            candidates_by_type["cut_wire"].append((pos, bs.name, props))
        elif bs.name == "repeater":
            candidates_by_type["missing_repeater"].append((pos, bs.name, props))
        elif bs.name == "comparator" and props.get("mode", "compare") == "compare":
            candidates_by_type["comparator_subtract"].append((pos, bs.name, props))
        elif bs.name == "hopper" and props.get("facing", "down") != "down":
            candidates_by_type["rotated_hopper"].append((pos, bs.name, props))

    chosen_type = bug_type
    if chosen_type is None:
        avail = [t for t in BUG_TYPES if candidates_by_type[t]]
        if not avail:
            raise ValueError(f"No injectable redstone/hopper components found in {in_path}")
        chosen_type = rng.choice(avail)

    cands = candidates_by_type.get(chosen_type, [])
    if not cands:
        raise ValueError(f"No candidates for bug_type='{chosen_type}' in {in_path}")

    pos, orig_blk, orig_props = rng.choice(cands)
    if chosen_type in ("missing_torch", "cut_wire", "missing_repeater"):
        patch_litematic(in_path, out_path, remove_blocks=[pos])
        desc = f"Removed {orig_blk} at {pos}"
    elif chosen_type == "comparator_subtract":
        bad_props = dict(orig_props)
        bad_props["mode"] = "subtract"
        patch_litematic(in_path, out_path, set_blocks=[{"pos": list(pos), "block": orig_blk, "props": bad_props}])
        desc = f"Flipped comparator at {pos} from compare to subtract mode"
    elif chosen_type == "rotated_hopper":
        rot_order = ("north", "east", "south", "west")
        cur_f = orig_props.get("facing", "north")
        next_f = rot_order[(rot_order.index(cur_f) + 2) % 4] if cur_f in rot_order else "east"
        bad_props = dict(orig_props)
        bad_props["facing"] = next_f
        patch_litematic(in_path, out_path, set_blocks=[{"pos": list(pos), "block": orig_blk, "props": bad_props}])
        desc = f"Rotated hopper at {pos} from facing={cur_f} to facing={next_f}"
    else:
        raise ValueError(f"Unsupported bug_type: {chosen_type}")

    return BugManifest(
        bug_type=chosen_type,
        pos=pos,
        original_block=orig_blk,
        original_props=orig_props,
        description=desc,
    )


class StorageDebugEnv:
    """Gym-style RL environment for diagnosing and fixing broken Minecraft storage circuits."""

    def __init__(
        self,
        tasks: list[StorageTask],
        runner: OracleRunner,
        work_dir: str,
        max_steps: int = 12,
        sparse_reward: bool = False,
        step_penalty: float = 0.02,
    ) -> None:
        if not tasks:
            raise ValueError("StorageDebugEnv requires at least one StorageTask")
        self.tasks = tasks
        self.runner = runner
        self.work_dir = work_dir
        self.max_steps = max_steps
        self.sparse_reward = sparse_reward
        self.step_penalty = step_penalty

        os.makedirs(self.work_dir, exist_ok=True)
        self._cur_path = os.path.join(self.work_dir, "storage_debug_cur.litematic")
        self._rng = random.Random(0)
        self._task: StorageTask | None = None
        self._bug: BugManifest | None = None
        self._step_idx = 0
        self._last_oracle: dict[str, Any] | None = None
        self._last_region_view: dict[str, Any] | None = None

    def close(self) -> None:
        if os.path.exists(self._cur_path):
            os.remove(self._cur_path)

    def _run_oracle(self) -> dict[str, Any]:
        assert self._task is not None
        return verify_storage_sort(
            schematic_path=self._cur_path,
            runner=self.runner,
            inject_items=self._task.inject_items,
            origin=self._task.origin,
            input_pos_local=self._task.input_pos_local,
            input_mode=self._task.input_mode,
            ticks=self._task.ticks,
            keep_pasted=False,
        )

    def _build_obs(self) -> dict[str, Any]:
        vol = load_litematic(self._cur_path)
        g = extract_circuit_graph(vol)
        slices, _ = detect_filter_slices(self._cur_path)
        return {
            "schematic_name": vol.name,
            "size": list(vol.size),
            "steps_remaining": self.max_steps - self._step_idx,
            "graph_summary": g.to_dict(include_geometry=False),
            "filter_slices": [
                {
                    "index": i,
                    "pos": list(s.pos),
                    "comparator_pos": list(s.comparator_pos),
                    "downstream_containers": s.downstream_containers,
                    "existing_items": s.existing_items,
                    "existing_ss": s.existing_ss,
                }
                for i, s in enumerate(slices)
            ],
            "last_oracle": self._last_oracle,
            "region_view": self._last_region_view,
            "action_schema": [
                "inspect_region(pos=[x,y,z], radius=3)",
                "set_block(pos=[x,y,z], block='...', props={...})",
                "remove_block(pos=[x,y,z])",
                "configure_filter(slice_index=i, item='minecraft:...', idle_ss=2)",
                "submit()",
            ],
        }

    def _compute_shaped_reward(self, oracle_res: dict[str, Any]) -> float:
        if oracle_res["passed"]:
            return 1.0
        if self.sparse_reward:
            return -self.step_penalty
        # Partial credit for routing progress & unbroken filter slices
        routed_frac = 0.0
        n_cfg = 0
        for r in oracle_res["routing"].values():
            if r["configured_slice"] and r["injected"] > 0:
                n_cfg += 1
                routed_frac += min(1.0, r["routed_to_target"] / r["injected"])
        routed_frac = routed_frac / n_cfg if n_cfg else 0.0
        broken = len(oracle_res["broken_filters"])
        filter_health = 1.0 / (1.0 + broken)
        return round(0.5 * routed_frac + 0.3 * filter_health - self.step_penalty, 4)

    def reset(
        self,
        seed: int | None = None,
        task_index: int | None = None,
        bug_type: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._rng = random.Random(seed)
        self._task = self.tasks[task_index] if task_index is not None else self._rng.choice(self.tasks)
        self._step_idx = 0
        self._last_region_view = None

        near_pos = None
        if self._task.target_slice_index is not None:
            slices, _ = detect_filter_slices(self._task.schematic_path)
            if 0 <= self._task.target_slice_index < len(slices):
                near_pos = slices[self._task.target_slice_index].comparator_pos
        elif self._task.input_pos_local is not None:
            near_pos = self._task.input_pos_local

        self._bug = inject_storage_bug(
            self._task.schematic_path,
            self._cur_path,
            rng=self._rng,
            bug_type=bug_type,
            near_pos=near_pos,
        )
        self._last_oracle = self._run_oracle()
        info = {
            "ground_truth_bug": {
                "bug_type": self._bug.bug_type,
                "pos": list(self._bug.pos),
                "original_block": self._bug.original_block,
                "original_props": self._bug.original_props,
                "description": self._bug.description,
            },
            "bug_reproduced_in_oracle": not self._last_oracle["passed"],
        }
        return self._build_obs(), info

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        assert self._task is not None, "Call reset() before step()"
        self._step_idx += 1
        atype = str(action.get("type", ""))
        info: dict[str, Any] = {"action_type": atype}
        reward = -self.step_penalty
        terminated = False

        if atype == "inspect_region":
            p = action["pos"]
            r = int(action.get("radius", 3))
            vol = load_litematic(self._cur_path)
            self._last_region_view = inspect_region_window(vol, (int(p[0]), int(p[1]), int(p[2])), radius=min(6, max(1, r)))
            info["inspected_blocks"] = self._last_region_view["block_count"]
        elif atype == "set_block":
            res = patch_litematic(
                self._cur_path,
                self._cur_path,
                set_blocks=[{
                    "pos": action["pos"],
                    "block": action["block"],
                    "props": action.get("props") or {},
                }],
            )
            info["patch"] = res
        elif atype == "remove_block":
            p = action["pos"]
            res = patch_litematic(self._cur_path, self._cur_path, remove_blocks=[(int(p[0]), int(p[1]), int(p[2]))])
            info["patch"] = res
        elif atype == "configure_filter":
            slices, _ = detect_filter_slices(self._cur_path)
            sidx = int(action["slice_index"])
            if not (0 <= sidx < len(slices)):
                info["error"] = f"slice_index {sidx} out of range (0..{len(slices)-1})"
                reward = -0.1
            else:
                # Build full item list preserving untouched slices where possible
                items = [
                    (s.existing_items[0] if s.existing_items else "minecraft:stone")
                    for s in slices
                ]
                items[sidx] = str(action["item"])
                info["configure"] = configure_litematic_filters(
                    self._cur_path,
                    self._cur_path,
                    items=items[: sidx + 1],
                    target_idle_ss=int(action.get("idle_ss", 2)),
                )
        elif atype in ("submit", "verify"):
            self._last_oracle = self._run_oracle()
            reward = self._compute_shaped_reward(self._last_oracle)
            terminated = bool(self._last_oracle["passed"])
            info["oracle_passed"] = terminated
        else:
            info["error"] = f"Unknown action type '{atype}'"
            reward = -0.1

        truncated = (not terminated) and (self._step_idx >= self.max_steps)
        return self._build_obs(), reward, terminated, truncated, info
