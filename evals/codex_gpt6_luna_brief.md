# Codex Evaluation Brief — `redstone-bench` RL Tasks

## Goal
Run live agent rollouts across all 7 verified RL tasks in `evals/eval_cli.py` against the real Java Edition `MC 26.3 + Carpet` verification oracle (`StorageDebugEnv` × 5 + `FarmOptEnv` × 2) to verify:
1. Whether the tasks are cleanly solvable via the environment's observation/action interface.
2. Where observation formatting, action ergonomics, or reward shaping still create friction before scaling into a larger RL/eval pipeline.

## Fair-Play Rules
- **Do NOT read `.scratch/eval_session/state.json`** or any source schematic files directly during an episode — diagnose and solve strictly through `evals/eval_cli.py` (`reset`, `step`, `summary`)!
- Do NOT edit `redstone_bench/` or `evals/eval_cli.py` during the evaluation run (report any bugs or ergonomic friction you hit in the final table instead).
- Clean up `.scratch/eval_session/` only after saving your summary table (trajectories are logged automatically under `.scratch/eval_session/trajectories/`).

## Environment Setup
Ensure the headless MC `26.3 + Carpet` oracle is reachable and these environment variables are exported before running `evals/eval_cli.py`:
- `REDSTONE_CORPUS_DIR` — path to the schematic archive root containing `storage-catalog/Archive/...`
- `REDSTONE_ORACLE_HOST` (default `127.0.0.1`)
- `REDSTONE_ORACLE_PORT` (default `25576`)
- `REDSTONE_ORACLE_PASSWORD_FILE` (or `REDSTONE_ORACLE_PASSWORD`)
- `REDSTONE_ORACLE_SHARED_DIR` — path to the oracle's `world/scripts/shared` directory

## Tasks to Run (All 7)
List tasks anytime with:
```bash
python3 evals/eval_cli.py list
```

### Part A — `StorageDebugEnv` (5 tasks, `max_steps=12` each, target `reward = 1.0`)
1. `storage_missing_torch`
2. `storage_cut_wire`
3. `storage_missing_repeater`
4. `storage_rotated_hopper`
5. `storage_ss2_cut_wire`

Loop per task:
```bash
python3 evals/eval_cli.py reset <task_id> --seed 42
# Inspect 3D block windows, patch the broken block(s), and submit:
python3 evals/eval_cli.py step '{"type":"inspect_region","pos":[0,2,2],"radius":3}'
python3 evals/eval_cli.py step '{"type":"set_block","pos":[x,y,z],"block":"...","props":{...}}'
python3 evals/eval_cli.py step '{"type":"submit"}'
python3 evals/eval_cli.py summary
```

### Part B — `FarmOptEnv` (2 tasks, `max_steps=15` each, maximize `target_items_per_hour / max(mspt, 0.1)`)
6. `farm_sugarcane_void` — build a self-contained `sugar_cane` farm from empty air inside `7×6×5` (`ticks=18000`, `random_tick_speed=3`)
7. `farm_bamboo_void` — build a self-contained `bamboo` farm from empty air inside `7×8×5` (`ticks=12000`, `random_tick_speed=3`)

Loop per task:
```bash
python3 evals/eval_cli.py reset <task_id> --seed 42
python3 evals/eval_cli.py step '{"type":"batch_set_blocks","blocks":[...]}'
python3 evals/eval_cli.py step '{"type":"evaluate"}'
# Iterate to improve items/hr per mspt, then:
python3 evals/eval_cli.py summary
```

## Deliverable
Report back with:
1. A compact scoreboard table across all 7 tasks (`task_id`, `pass / best_score`, `steps_used`, `items/hr`, `mspt`, `notes`).
2. Specific, actionable feedback on the RL environments (e.g., missing observation fields, block-property pitfalls, grader edge cases, or reward-shaping flaws) to fix before scaling up.
