# redstone-bench

Zero-dependency Python toolkit, headless Java Edition verification oracle, MCP server, and Gym-style RL environments for Technical Minecraft (TMC) storage systems and farms.

Core parsing, graph extraction, filter configuration, lossless `.litematic` patching, and the stdio MCP server use the Python standard library only. Runtime verification executes against a real headless Fabric + Carpet Minecraft Java Edition server so quasi-connectivity, BUD updates, hopper hashing, instant rails, block-event ordering, and water-stream item physics run under real vanilla mechanics.

## What's Included

- **Unified NBT / `.litematic` / `.mca` decoders** (`1.12–26.x`, including MC 26.x `dimensions/minecraft/*` layouts and modern `components` item schemas)
- **Typed circuit state-machine graph & static DRC** (`redstone-bench inspect`, `batch`, `extract-world`):
  - Exact vanilla comparator signal strengths (`0–15`) for 64-stack, 16-stack, and unstackable items
  - Directed edges for `ITEM_PUSH`, `ITEM_PULL`, `SIGNAL_READ`, `SIGNAL_PROP`, `SIGNAL_SIDE`, `REPEATER_LOCK`, `HOPPER_LOCK`, and `QC_POWER`
  - Static checks for unlocked hoppers, QC sites, feedback loops, and chunk-border crossings
- **Out-of-game filter hopper configurator** (`redstone-bench slices`, `configure`):
  - Detects comparator-monitored filter hoppers and traces downstream chests/barrels/shulkers
  - Computes overflow-proof vanilla counts for 64-stack (`41 + 1+1+1+1`) and 16-stack (`10 + 1+1+1+1`) items, rejects unstackables, flags non-overflow-proof SS2 (`--idle-ss 1`) configs, and preserves the schematic's exact NBT tag types & item schema (`legacy`, `components_json`, `components_nbt`)
- **Lossless `.litematic` block patcher, from-scratch writer & 3D ASCII/JSON window viewer** (`redstone_bench/patch.py`)
- **Headless Java Edition + Carpet verification oracle** (`redstone-bench verify-sort`, `verify-farm`, plus `locationality_sweep`):
  - Two-pass `without_updates` pasting, container/entity item injection, exact N-tick uncapped `/tick sprint` (typically 2,000–7,500 TPS on a void superflat world), Carpet AFK bot spawning, item conservation checks, filter integrity checks, and `items/hr` + `mspt` measurement
- **Stdio MCP server** (`redstone-bench-mcp`) exposing 9 tools (`inspect_schematic`, `inspect_world_box`, `list_filter_slices`, `configure_filters`, `inspect_region`, `patch_schematic`, `verify_sort`, `locationality_sweep`, `verify_farm`)
- **Gym-compatible RL environments** (`redstone_bench.envs`):
  - `StorageDebugEnv`: programmatically injects realistic redstone/storage faults (`missing_torch`, `cut_wire`, `missing_repeater`, `comparator_subtract`, `rotated_hopper`) and grades repairs against real Java Edition sorting
  - `FarmOptEnv`: bounding-box (`W×H×D`) farm construction/optimization from empty air or a seed schematic with deterministic `items_per_hour / max(mspt, 0.1)` reward

## Install

```bash
pip install -e .
```

Requires Python 3.11+. No third-party Python dependencies.

## CLI Quickstart

```bash
# Inspect a schematic's circuit graph and static DRC
redstone-bench inspect path/to/hall.litematic

# Batch-extract graph summaries across a directory of schematics
redstone-bench batch path/to/schematics --out corpus_graphs.jsonl

# Extract a live bounding box from a Minecraft world (.mca)
redstone-bench extract-world path/to/world --box -80,-64,-704,47,120,-673 --dimension overworld

# List detected filter hoppers & configure them from a plain-text or JSON item list
redstone-bench slices path/to/hall.litematic
redstone-bench configure path/to/hall.litematic --items items.txt --out configured.litematic
```

## Headless Java Edition Oracle Setup

1. Run a local void-superflat Fabric server with `fabric-api` and `fabric-carpet` (avoid gameplay-altering mods if you want strict vanilla parity).
2. Enable RCON in `server.properties` (localhost-only) and copy [`redstone_bench/scripts/oracle.sc`](redstone_bench/scripts/oracle.sc) into `<server>/world/scripts/oracle.sc`.
3. Point `redstone-bench` at the server via environment variables:

```bash
export REDSTONE_ORACLE_HOST=127.0.0.1
export REDSTONE_ORACLE_PORT=25576
export REDSTONE_ORACLE_PASSWORD_FILE=/path/to/.rcon-password
export REDSTONE_ORACLE_SHARED_DIR=/path/to/world/scripts/shared

# Run a simulated sort & filter-integrity check
redstone-bench verify-sort configured.litematic --inject stone=32,ender_pearl=16 --ticks 1200

# Benchmark a farm (real random ticks + Carpet AFK bot)
redstone-bench verify-farm sugarcane_farm.litematic --ticks 18000 --warmup 200 --no-mobs
```

## RL Environments & MCP

```python
from redstone_bench import OracleRunner, resolve_oracle_config, StorageDebugEnv, StorageTask

runner = OracleRunner(**resolve_oracle_config())
env = StorageDebugEnv(
    tasks=[StorageTask("filter.litematic", inject_items={"redstone": 16}, input_pos_local=(0, 4, 1), input_mode="entity")],
    runner=runner,
    work_dir=".scratch/eval",
)
obs, info = env.reset(seed=0, bug_type="missing_torch")
# obs["last_oracle"] contains the live MC failure report; use inspect_region / set_block / submit
```

Start the stdio MCP server with:

```bash
redstone-bench-mcp
```

## License

MIT — see [LICENSE.md](LICENSE.md).
