# Direction

Build an open, community-usable toolchain and RL/reasoning benchmark for Minecraft Technical Storage & Redstone engineering:

1. **Formal Representation (Milestone 1 — active):** Parse `.litematic` schematics and live `.mca` world slices into a unified typed state-machine graph (containers with exact comparator signal strengths, item-flow edges, signal-propagation edges with game-tick latencies, static DRC checks for QC/chunk-borders/unlocked hoppers, and compact semantic summaries for LLMs/GNNs).
2. **Headless Cycle-Accurate Verification Oracle (Milestone 2):** Drive a headless Fabric + Carpet + Carpet-TIS-Addition superflat testbench at 100–500+ TPS to paste schematics, inject item/shulker stress manifests, assert zero lost/misrouted items and filter integrity, and collect MSPT + sub-tick microtiming traces.
3. **Storage Compiler + MCP + RL Environment (Milestone 3):** Compose modular schematics with port contracts, optimize layout/MSPT/latency, auto-port legacy designs to current MC versions, and expose the graph + oracle via MCP and a clean Gym-style RL API.

License: MIT (open community contribution).
