#!/usr/bin/env python3
"""Stateful CLI driver for running RL & LLM-agent rollouts on redstone-bench tasks.

Designed so any tool-using model (Codex, Claude, custom RL policy) can interact with
StorageDebugEnv and FarmOptEnv step-by-step against the real Java MC 26.3 + Carpet oracle,
without leaking ground-truth bug spoilers during an active episode.

Required environment variables:
  REDSTONE_CORPUS_DIR             Root directory containing storage-catalog/Archive/...
  REDSTONE_ORACLE_HOST            Oracle RCON host (default: 127.0.0.1)
  REDSTONE_ORACLE_PORT            Oracle RCON port (default: 25576)
  REDSTONE_ORACLE_PASSWORD_FILE   Path to oracle RCON password file (or REDSTONE_ORACLE_PASSWORD)
  REDSTONE_ORACLE_SHARED_DIR      Path to oracle world/scripts/shared directory
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any

# Allow running directly from repo root without editable install
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from redstone_bench.configure import configure_litematic_filters, detect_filter_slices
from redstone_bench.envs.farm_opt import FarmOptEnv, FarmTask
from redstone_bench.envs.storage_debug import StorageDebugEnv, StorageTask, inject_storage_bug
from redstone_bench.graph import extract_circuit_graph
from redstone_bench.litematic import load_litematic
from redstone_bench.ontology import lift_minecraft_ontology
from redstone_bench.oracle import OracleRunner, resolve_oracle_config, verify_farm, verify_storage_sort
from redstone_bench.patch import inspect_region_window, patch_litematic, write_volume_to_litematic
from redstone_bench.volume import BlockState, Volume

SESSION_DIR = os.path.join(REPO_ROOT, ".scratch", "eval_session")
STATE_PATH = os.path.join(SESSION_DIR, "state.json")
CUR_SCHEM_PATH = os.path.join(SESSION_DIR, "current.litematic")
TRAJ_DIR = os.path.join(SESSION_DIR, "trajectories")

TT005_REL = "storage-catalog/Archive/TT_tricks-and-tips/TT005_How_to_Use_1X_Hopper_Filters/attachments/TT005_basic_fixed_filters.litematic"


def build_task_registry() -> dict[str, dict[str, Any]]:
    corpus = os.environ.get("REDSTONE_CORPUS_DIR", "")
    tt005 = os.path.join(corpus, TT005_REL) if corpus else TT005_REL
    return {
        "storage_missing_torch": {
            "env": "storage",
            "description": "ImpulseSV SS3 filter slice with a missing locking redstone torch -> diagnose via real MC 26.3 oracle & 3D inspect_region, repair block, pass verify_sort.",
            "schematic_path": tt005,
            "inject_items": {"redstone": 16},
            "input_pos_local": [0, 4, 1],
            "input_mode": "entity",
            "ticks": 400,
            "origin": [0, 64, 0],
            "target_slice_index": 0,
            "bug_type": "missing_torch",
            "max_steps": 12,
        },
        "storage_cut_wire": {
            "env": "storage",
            "description": "ImpulseSV SS3 filter slice with a broken redstone dust line -> hopper never unlocks and items back up in filter.",
            "schematic_path": tt005,
            "inject_items": {"redstone": 16},
            "input_pos_local": [0, 4, 1],
            "input_mode": "entity",
            "ticks": 400,
            "origin": [0, 64, 0],
            "target_slice_index": 0,
            "bug_type": "cut_wire",
            "max_steps": 12,
        },
        "storage_missing_repeater": {
            "env": "storage",
            "description": "ImpulseSV SS3 filter slice with a missing repeater feeding the torch inverter.",
            "schematic_path": tt005,
            "inject_items": {"redstone": 16},
            "input_pos_local": [0, 4, 1],
            "input_mode": "entity",
            "ticks": 400,
            "origin": [0, 64, 0],
            "target_slice_index": 0,
            "bug_type": "missing_repeater",
            "max_steps": 12,
        },
        "storage_rotated_hopper": {
            "env": "storage",
            "description": "ImpulseSV SS3 filter slice with a misoriented delivery hopper -> items stall or misroute instead of reaching storage.",
            "schematic_path": tt005,
            "inject_items": {"redstone": 16},
            "input_pos_local": [0, 4, 1],
            "input_mode": "entity",
            "ticks": 400,
            "origin": [0, 64, 0],
            "target_slice_index": 0,
            "bug_type": "rotated_hopper",
            "max_steps": 12,
        },
        "storage_ss2_cut_wire": {
            "env": "storage",
            "description": "Compact 2-dust SS2 filter slice (Slice 1) with a broken redstone dust line.",
            "schematic_path": tt005,
            "inject_items": {"redstone": 16},
            "input_pos_local": [0, 4, 8],
            "input_mode": "entity",
            "ticks": 400,
            "origin": [0, 64, 0],
            "target_slice_index": 1,
            "bug_type": "cut_wire",
            "max_steps": 12,
        },
        "farm_sugarcane_void": {
            "env": "farm",
            "description": "Build a self-contained sugar_cane farm from empty air inside a 7x6x5 bounding box. Graded at vanilla random_tick_speed=3 (18,000 ticks = 15 min) by target_items_per_hour / max(mspt, 0.1).",
            "size": [7, 6, 5],
            "target_item": "sugar_cane",
            "ticks": 18000,
            "warmup_ticks": 200,
            "random_tick_speed": 3,
            "spawn_mobs": False,
            "origin": [0, 64, 0],
            "afk_local": [3, 5, 2],
            "max_steps": 15,
        },
        "farm_bamboo_void": {
            "env": "farm",
            "description": "Build a self-contained bamboo farm from empty air inside a 7x8x5 bounding box. Graded at vanilla random_tick_speed=3 (12,000 ticks = 10 min) by target_items_per_hour / max(mspt, 0.1).",
            "size": [7, 8, 5],
            "target_item": "bamboo",
            "ticks": 12000,
            "warmup_ticks": 200,
            "random_tick_speed": 3,
            "spawn_mobs": False,
            "origin": [0, 64, 0],
            "afk_local": [3, 7, 2],
            "max_steps": 15,
        },
    }


def _make_runner() -> OracleRunner:
    return OracleRunner(**resolve_oracle_config())


def _save_state(state: dict[str, Any]) -> None:
    os.makedirs(SESSION_DIR, exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _load_state() -> dict[str, Any]:
    if not os.path.exists(STATE_PATH):
        raise SystemExit("No active episode. Run `python3 evals/eval_cli.py reset <task_id>` first.")
    with open(STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _append_traj(traj_path: str, rec: dict[str, Any]) -> None:
    os.makedirs(TRAJ_DIR, exist_ok=True)
    with open(traj_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _storage_obs(state: dict[str, Any], region_view: dict[str, Any] | None = None) -> dict[str, Any]:
    vol = load_litematic(CUR_SCHEM_PATH)
    g = extract_circuit_graph(vol)
    slices, _ = detect_filter_slices(CUR_SCHEM_PATH)
    ont = lift_minecraft_ontology(vol, g)
    return {
        "task_id": state["task_id"],
        "env": "storage",
        "size": list(vol.size),
        "steps_used": state["steps_used"],
        "steps_remaining": state["max_steps"] - state["steps_used"],
        "archetype": ont["archetype"],
        "subsystems": ont["subsystems"],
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
        "last_oracle": state["last_oracle"],
        "region_view": region_view,
        "actions": [
            '{"type":"inspect_region","pos":[x,y,z],"radius":3}',
            '{"type":"set_block","pos":[x,y,z],"block":"...","props":{...}}',
            '{"type":"remove_block","pos":[x,y,z]}',
            '{"type":"configure_filter","slice_index":0,"item":"minecraft:...","idle_ss":2}',
            '{"type":"submit"}',
        ],
    }


def _farm_obs(state: dict[str, Any], region_view: dict[str, Any] | None = None) -> dict[str, Any]:
    vol = load_litematic(CUR_SCHEM_PATH) if os.path.exists(CUR_SCHEM_PATH) else Volume(name=state["task_id"], size=tuple(state["task"]["size"]))
    return {
        "task_id": state["task_id"],
        "env": "farm",
        "size": state["task"]["size"],
        "target_item": state["task"]["target_item"],
        "non_air_blocks": len(vol.blocks),
        "afk_local": state["afk_local"],
        "steps_used": state["steps_used"],
        "steps_remaining": state["max_steps"] - state["steps_used"],
        "best_score": state["best_score"],
        "last_eval": state["last_eval"],
        "region_view": region_view,
        "actions": [
            '{"type":"set_block","pos":[x,y,z],"block":"...","props":{...}}',
            '{"type":"batch_set_blocks","blocks":[{"pos":[x,y,z],"block":"...","props":{...}}]}',
            '{"type":"fill_box","p1":[x1,y1,z1],"p2":[x2,y2,z2],"block":"...","props":{...}}',
            '{"type":"remove_block","pos":[x,y,z]}',
            '{"type":"set_afk","pos":[x,y,z]}',
            '{"type":"inspect_region","pos":[x,y,z],"radius":3}',
            '{"type":"evaluate"}',
        ],
    }


def cmd_list(_args: argparse.Namespace) -> int:
    reg = build_task_registry()
    for tid, spec in reg.items():
        print(f"  {tid:26s} [{spec['env']:7s}] {spec['description']}")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    reg = build_task_registry()
    if args.task_id not in reg:
        print(f"Unknown task_id '{args.task_id}'. Available: {list(reg.keys())}", file=sys.stderr)
        return 2
    spec = reg[args.task_id]
    os.makedirs(SESSION_DIR, exist_ok=True)
    run_id = f"{args.task_id}_{int(time.time())}"
    traj_path = os.path.join(TRAJ_DIR, f"{run_id}.jsonl")

    if spec["env"] == "storage":
        runner = _make_runner()
        rng = random.Random(args.seed)
        slices, _ = detect_filter_slices(spec["schematic_path"])
        tidx = spec.get("target_slice_index")
        near_pos = slices[tidx].comparator_pos if (tidx is not None and 0 <= tidx < len(slices)) else tuple(spec["input_pos_local"])
        bug = inject_storage_bug(
            spec["schematic_path"],
            CUR_SCHEM_PATH,
            rng=rng,
            bug_type=spec["bug_type"],
            near_pos=near_pos,
        )
        oracle_res = verify_storage_sort(
            schematic_path=CUR_SCHEM_PATH,
            runner=runner,
            inject_items=spec["inject_items"],
            origin=tuple(spec["origin"]),
            input_pos_local=tuple(spec["input_pos_local"]),
            input_mode=spec["input_mode"],
            ticks=spec["ticks"],
            keep_pasted=False,
        )
        state = {
            "run_id": run_id,
            "traj_path": traj_path,
            "task_id": args.task_id,
            "env": "storage",
            "task": spec,
            "seed": args.seed,
            "steps_used": 0,
            "max_steps": spec["max_steps"],
            "terminated": False,
            "truncated": False,
            "best_reward": 0.0,
            "last_oracle": oracle_res,
            "ground_truth_bug": {
                "bug_type": bug.bug_type,
                "pos": list(bug.pos),
                "original_block": bug.original_block,
                "original_props": bug.original_props,
                "description": bug.description,
            },
        }
        _save_state(state)
        obs = _storage_obs(state)
        _append_traj(traj_path, {"event": "reset", "task_id": args.task_id, "seed": args.seed, "initial_passed": oracle_res["passed"]})
        print(json.dumps({"obs": obs, "info": {"run_id": run_id, "bug_reproduced_in_oracle": not oracle_res["passed"]}}, indent=2))
        return 0

    # Farm environment: start from empty bounding box
    vol = Volume(name=args.task_id, size=tuple(spec["size"]))
    write_volume_to_litematic(vol, CUR_SCHEM_PATH)
    state = {
        "run_id": run_id,
        "traj_path": traj_path,
        "task_id": args.task_id,
        "env": "farm",
        "task": spec,
        "seed": args.seed,
        "steps_used": 0,
        "max_steps": spec["max_steps"],
        "terminated": False,
        "truncated": False,
        "best_score": 0.0,
        "afk_local": spec["afk_local"],
        "last_eval": None,
    }
    _save_state(state)
    obs = _farm_obs(state)
    _append_traj(traj_path, {"event": "reset", "task_id": args.task_id, "seed": args.seed})
    print(json.dumps({"obs": obs, "info": {"run_id": run_id}}, indent=2))
    return 0


def _step_storage(state: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    spec = state["task"]
    atype = str(action.get("type", ""))
    reward = -0.02
    terminated = False
    info: dict[str, Any] = {"action_type": atype}
    region_view = None

    if atype == "inspect_region":
        p = action["pos"]
        r = int(action.get("radius", 3))
        vol = load_litematic(CUR_SCHEM_PATH)
        region_view = inspect_region_window(vol, (int(p[0]), int(p[1]), int(p[2])), radius=min(6, max(1, r)))
        info["inspected_blocks"] = region_view["block_count"]
    elif atype == "set_block":
        info["patch"] = patch_litematic(
            CUR_SCHEM_PATH,
            CUR_SCHEM_PATH,
            set_blocks=[{"pos": action["pos"], "block": action["block"], "props": action.get("props") or {}}],
        )
    elif atype == "remove_block":
        p = action["pos"]
        info["patch"] = patch_litematic(CUR_SCHEM_PATH, CUR_SCHEM_PATH, remove_blocks=[(int(p[0]), int(p[1]), int(p[2]))])
    elif atype == "configure_filter":
        slices, _ = detect_filter_slices(CUR_SCHEM_PATH)
        sidx = int(action["slice_index"])
        items = [(s.existing_items[0] if s.existing_items else "minecraft:stone") for s in slices]
        items[sidx] = str(action["item"])
        info["configure"] = configure_litematic_filters(
            CUR_SCHEM_PATH,
            CUR_SCHEM_PATH,
            items=items[: sidx + 1],
            target_idle_ss=int(action.get("idle_ss", 2)),
        )
    elif atype in ("submit", "verify"):
        runner = _make_runner()
        res = verify_storage_sort(
            schematic_path=CUR_SCHEM_PATH,
            runner=runner,
            inject_items=spec["inject_items"],
            origin=tuple(spec["origin"]),
            input_pos_local=tuple(spec["input_pos_local"]),
            input_mode=spec["input_mode"],
            ticks=spec["ticks"],
            keep_pasted=False,
        )
        state["last_oracle"] = res
        terminated = bool(res["passed"])
        info["oracle_passed"] = terminated
        if terminated:
            reward = 1.0
        else:
            routed_frac = 0.0
            n_cfg = 0
            for r in res["routing"].values():
                if r["configured_slice"] and r["injected"] > 0:
                    n_cfg += 1
                    routed_frac += min(1.0, r["routed_to_target"] / r["injected"])
            routed_frac = routed_frac / n_cfg if n_cfg else 0.0
            broken = len(res["broken_filters"])
            reward = round(0.5 * routed_frac + 0.3 * (1.0 / (1.0 + broken)) - 0.02, 4)
    else:
        info["error"] = f"Unknown action type '{atype}'"
        reward = -0.1

    state["steps_used"] += 1
    state["terminated"] = terminated
    state["truncated"] = (not terminated) and (state["steps_used"] >= state["max_steps"])
    state["best_reward"] = max(state["best_reward"], reward)
    _save_state(state)
    obs = _storage_obs(state, region_view=region_view)
    return {"obs": obs, "reward": reward, "terminated": terminated, "truncated": state["truncated"], "info": info}


def _step_farm(state: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    spec = state["task"]
    sx, sy, sz = spec["size"]
    vol = load_litematic(CUR_SCHEM_PATH)
    vol.size = (sx, sy, sz)

    def set_b(x: int, y: int, z: int, block: str, props: dict[str, str] | None = None) -> bool:
        if not (0 <= x < sx and 0 <= y < sy and 0 <= z < sz):
            return False
        short = block.split(":", 1)[1] if ":" in block else block
        if short in ("air", "cave_air", "void_air"):
            vol.blocks.pop((x, y, z), None)
            return True
        vol.blocks[(x, y, z)] = BlockState(name=short, props=tuple(sorted((str(k), str(v)) for k, v in (props or {}).items())))
        return True

    atype = str(action.get("type", ""))
    reward = 0.0
    info: dict[str, Any] = {"action_type": atype}
    region_view = None
    mutated = False

    if atype == "set_block":
        p = action["pos"]
        if not set_b(int(p[0]), int(p[1]), int(p[2]), str(action["block"]), action.get("props")):
            info["error"] = f"Position {p} outside bounding box {[sx, sy, sz]}"
            reward = -0.1
        else:
            mutated = True
    elif atype == "batch_set_blocks":
        applied = rejected = 0
        for item in action.get("blocks", []):
            p = item["pos"]
            if set_b(int(p[0]), int(p[1]), int(p[2]), str(item["block"]), item.get("props")):
                applied += 1
            else:
                rejected += 1
        info["applied"] = applied
        info["rejected"] = rejected
        mutated = applied > 0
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
                    if set_b(x, y, z, str(action["block"]), action.get("props")):
                        applied += 1
                    else:
                        rejected += 1
        info["applied"] = applied
        info["rejected"] = rejected
        mutated = applied > 0
        if rejected > 0:
            reward = -0.05
    elif atype == "remove_block":
        p = action["pos"]
        if not set_b(int(p[0]), int(p[1]), int(p[2]), "air"):
            info["error"] = f"Position {p} outside bounding box {[sx, sy, sz]}"
            reward = -0.1
        else:
            mutated = True
    elif atype == "set_afk":
        state["afk_local"] = [int(v) for v in action["pos"]]
    elif atype == "inspect_region":
        p = action["pos"]
        region_view = inspect_region_window(vol, (int(p[0]), int(p[1]), int(p[2])), radius=min(6, max(1, int(action.get("radius", 3)))))
    elif atype == "evaluate":
        if not vol.blocks:
            info["error"] = "Cannot evaluate an empty bounding box"
            reward = -0.1
        else:
            write_volume_to_litematic(vol, CUR_SCHEM_PATH)
            runner = _make_runner()
            ev = verify_farm(
                schematic_path=CUR_SCHEM_PATH,
                runner=runner,
                origin=tuple(spec["origin"]),
                afk_local=tuple(state["afk_local"]) if state["afk_local"] else None,
                ticks=spec["ticks"],
                warmup_ticks=spec["warmup_ticks"],
                random_tick_speed=spec["random_tick_speed"],
                spawn_mobs=spec["spawn_mobs"],
                keep_pasted=False,
            )
            state["last_eval"] = ev
            target_short = spec["target_item"].split(":", 1)[-1]
            rate = float(ev["per_item_per_hour"].get(target_short, 0.0))
            mspt = float(ev["sprint"]["effective_mspt"])
            score = round(rate / max(mspt, 0.1), 4)
            reward = round(score - state["best_score"], 4)
            if score > state["best_score"]:
                state["best_score"] = score
            info["target_items_per_hour"] = rate
            info["score"] = score
    else:
        info["error"] = f"Unknown action type '{atype}'"
        reward = -0.1

    if mutated:
        write_volume_to_litematic(vol, CUR_SCHEM_PATH)

    state["steps_used"] += 1
    state["truncated"] = state["steps_used"] >= state["max_steps"]
    _save_state(state)
    obs = _farm_obs(state, region_view=region_view)
    return {"obs": obs, "reward": reward, "terminated": False, "truncated": state["truncated"], "info": info}


def cmd_step(args: argparse.Namespace) -> int:
    state = _load_state()
    if state["terminated"] or state["truncated"]:
        print(json.dumps({"error": "Episode already ended. Run `summary` or `reset <task_id>`."}))
        return 1
    action = json.loads(args.action_json)
    out = _step_storage(state, action) if state["env"] == "storage" else _step_farm(state, action)
    _append_traj(state["traj_path"], {
        "event": "step",
        "step": state["steps_used"],
        "action": action,
        "reward": out["reward"],
        "terminated": out["terminated"],
        "truncated": out["truncated"],
        "info": out["info"],
    })
    print(json.dumps(out, indent=2))
    return 0


def cmd_summary(_args: argparse.Namespace) -> int:
    state = _load_state()
    summary = {
        "run_id": state["run_id"],
        "task_id": state["task_id"],
        "env": state["env"],
        "steps_used": state["steps_used"],
        "max_steps": state["max_steps"],
        "terminated": state["terminated"],
        "truncated": state["truncated"],
        "traj_path": state["traj_path"],
    }
    if state["env"] == "storage":
        summary["passed"] = bool(state["last_oracle"]["passed"])
        summary["best_reward"] = state["best_reward"]
        if state["terminated"] or state["truncated"]:
            summary["ground_truth_bug"] = state["ground_truth_bug"]
    else:
        summary["best_score"] = state["best_score"]
        if state["last_eval"]:
            summary["last_items_per_hour"] = state["last_eval"]["items_per_hour"]
            summary["last_mspt"] = state["last_eval"]["sprint"]["effective_mspt"]
    print(json.dumps(summary, indent=2))
    return 0


def cmd_smoke_test(_args: argparse.Namespace) -> int:
    """Verify every StorageDebugEnv task fails on injected bug and passes on ground-truth repair,
    and every FarmOptEnv task resets & grades cleanly in real Java MC 26.3."""
    reg = build_task_registry()
    runner = _make_runner()
    work_dir = os.path.join(REPO_ROOT, ".scratch", "smoke_suite")
    os.makedirs(work_dir, exist_ok=True)
    failures = 0

    for tid, spec in reg.items():
        if spec["env"] == "storage":
            task = StorageTask(
                schematic_path=spec["schematic_path"],
                inject_items=spec["inject_items"],
                input_pos_local=tuple(spec["input_pos_local"]),
                input_mode=spec["input_mode"],
                ticks=spec["ticks"],
                origin=tuple(spec["origin"]),
                target_slice_index=spec["target_slice_index"],
            )
            env = StorageDebugEnv([task], runner=runner, work_dir=work_dir, max_steps=6)
            obs, info = env.reset(seed=42, bug_type=spec["bug_type"])
            gt = info["ground_truth_bug"]
            repro = info["bug_reproduced_in_oracle"]
            obs2, r, term, _trunc, sinfo = env.step({
                "type": "set_block",
                "pos": gt["pos"],
                "block": gt["original_block"],
                "props": gt["original_props"],
            })
            obs3, r_sub, term_sub, _trunc2, sub_info = env.step({"type": "submit"})
            tps = obs3["last_oracle"]["sprint"]["effective_tps"]
            ok = repro and term_sub and r_sub == 1.0
            status = "OK" if ok else "FAIL"
            print(f"[{status}] {tid:26s} bug={gt['description']} | repro={repro} | repair_pass={term_sub} | tps={tps:.0f}")
            if not ok:
                failures += 1
            env.close()
        else:
            ftask = FarmTask(
                size=tuple(spec["size"]),
                target_item=spec["target_item"],
                ticks=1000,  # quick smoke sprint
                warmup_ticks=100,
                random_tick_speed=spec["random_tick_speed"],
                spawn_mobs=spec["spawn_mobs"],
                origin=tuple(spec["origin"]),
                afk_local=tuple(spec["afk_local"]),
            )
            fenv = FarmOptEnv(ftask, runner=runner, work_dir=work_dir, max_steps=5)
            fenv.reset()
            fenv.step({"type": "set_block", "pos": [1, 0, 1], "block": "chest"})
            obs, r, _, _, einfo = fenv.step({"type": "evaluate"})
            tps = obs["last_eval"]["sprint"]["effective_tps"]
            print(f"[OK] {tid:26s} empty+chest evaluate OK | mspt={obs['last_eval']['sprint']['effective_mspt']:.3f} | tps={tps:.0f}")
            fenv.close()

    # Clean up smoke scratch dir
    for fn in os.listdir(work_dir):
        os.remove(os.path.join(work_dir, fn))
    os.rmdir(work_dir)
    print(f"Smoke test finished: {len(reg) - failures}/{len(reg)} tasks verified live in MC 26.3.")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stateful RL evaluation CLI for redstone-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List available RL tasks").set_defaults(func=cmd_list)

    p_r = sub.add_parser("reset", help="Reset episode for a task_id")
    p_r.add_argument("task_id")
    p_r.add_argument("--seed", type=int, default=42)
    p_r.set_defaults(func=cmd_reset)

    p_s = sub.add_parser("step", help="Execute one JSON action in the active episode")
    p_s.add_argument("action_json")
    p_s.set_defaults(func=cmd_step)

    sub.add_parser("summary", help="Print active episode scoreboard").set_defaults(func=cmd_summary)
    sub.add_parser("smoke-test", help="Verify all tasks fail on bug and pass on repair in real MC 26.3").set_defaults(func=cmd_smoke_test)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
