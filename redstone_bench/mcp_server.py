"""Zero-dependency stdio MCP server exposing redstone-bench to LLM & RL agents.

Exposes static graph/DRC inspection, filter hopper configuration, and real headless Java
MC 26.3 + Carpet verification (verify_sort, locationality_sweep, verify_farm) over standard
MCP JSON-RPC 2.0 stdio transport.

Configure oracle connection via environment variables:
  REDSTONE_ORACLE_HOST (default: 127.0.0.1)
  REDSTONE_ORACLE_PORT (default: 25576)
  REDSTONE_ORACLE_PASSWORD or REDSTONE_ORACLE_PASSWORD_FILE
  REDSTONE_ORACLE_SHARED_DIR
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any

from .configure import configure_litematic_filters, detect_filter_slices
from .graph import extract_circuit_graph
from .litematic import load_litematic
from .mca import extract_world_box
from .ontology import lift_minecraft_ontology
from .oracle import (
    OracleRunner,
    locationality_sweep,
    resolve_oracle_config,
    verify_farm,
    verify_storage_sort,
)
from .patch import inspect_region_window, patch_litematic

SERVER_INFO = {"name": "redstone-bench", "version": "0.2.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_schematic",
        "description": "Parse a .litematic schematic into a typed redstone/storage state-machine graph with static DRC (unlocked hoppers, QC sites, chunk-border crossings, filter slices).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to .litematic file"},
                "full_graph": {"type": "boolean", "default": False, "description": "Include full nodes and edges arrays"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "inspect_world_box",
        "description": "Extract a bounding box from a live Minecraft .mca world (1.12–26.3) into the typed redstone/storage state-machine graph and DRC report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "world_dir": {"type": "string", "description": "Path to Minecraft world directory"},
                "box": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 6,
                    "maxItems": 6,
                    "description": "Inclusive [x1, y1, z1, x2, y2, z2]",
                },
                "dimension": {"type": "string", "enum": ["overworld", "nether", "end"], "default": "overworld"},
                "name": {"type": "string"},
            },
            "required": ["world_dir", "box"],
        },
    },
    {
        "name": "list_filter_slices",
        "description": "Detect all comparator-monitored filter hoppers in a .litematic schematic, trace downstream chests/barrels/shulkers, and report current items and signal strength.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "configure_filters",
        "description": "Configure filter hoppers in a .litematic schematic from an ordered list of Minecraft item IDs with exact overflow-proof 64-stack & 16-stack counts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "in_path": {"type": "string"},
                "out_path": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "target_idle_ss": {"type": "integer", "enum": [1, 2, 3], "default": 2},
                "filler_item": {"type": "string", "default": "minecraft:stick"},
                "filler_name": {"type": "string", "default": "rb_filter_filler"},
            },
            "required": ["in_path", "out_path", "items"],
        },
    },
    {
        "name": "verify_sort",
        "description": "Paste a storage .litematic into the headless Java MC 26.3 + Carpet oracle, inject test items, sprint N real game ticks, and verify item conservation, filter integrity, routing accuracy, and MSPT.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "schematic_path": {"type": "string"},
                "inject_items": {"type": "object", "additionalProperties": {"type": "integer"}},
                "origin": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3, "default": [0, 64, 0]},
                "input_pos_local": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                "input_mode": {"type": "string", "enum": ["container", "entity"], "default": "container"},
                "ticks": {"type": "integer", "default": 1200},
            },
            "required": ["schematic_path", "inject_items"],
        },
    },
    {
        "name": "locationality_sweep",
        "description": "Run verify_sort across multiple chunk-relative (dx, dz) offsets in real Java MC 26.3 to detect hopper-hashing and locational redstone failures.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "schematic_path": {"type": "string"},
                "inject_items": {"type": "object", "additionalProperties": {"type": "integer"}},
                "base_origin": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3, "default": [0, 64, 0]},
                "offsets": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                },
                "input_pos_local": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                "input_mode": {"type": "string", "enum": ["container", "entity"], "default": "container"},
                "ticks": {"type": "integer", "default": 800},
            },
            "required": ["schematic_path", "inject_items"],
        },
    },
    {
        "name": "verify_farm",
        "description": "Paste a farm .litematic into the headless Java MC 26.3 + Carpet oracle, spawn a Carpet AFK bot, sprint N real game ticks, and return deterministic items/hr, MSPT, and volume efficiency.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "schematic_path": {"type": "string"},
                "origin": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3, "default": [0, 64, 0]},
                "afk_local": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                "ticks": {"type": "integer", "default": 6000},
                "warmup_ticks": {"type": "integer", "default": 200},
                "random_tick_speed": {"type": "integer", "default": 3},
                "spawn_mobs": {"type": "boolean", "default": True},
            },
            "required": ["schematic_path"],
        },
    },
    {
        "name": "inspect_region",
        "description": "Inspect a local 3D block neighborhood around [x, y, z] in a .litematic schematic, returning Y-layer ASCII cross-sections and exact block states/properties/items.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "pos": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                "radius": {"type": "integer", "default": 3},
            },
            "required": ["path", "pos"],
        },
    },
    {
        "name": "lift_ontology",
        "description": "Lift a .litematic schematic or live .mca world box from raw blocks/netlist into the Level-2/3 functional ontology (EncodedBinaryBus, FilterSlice, ShulkerBoxLoader/Unloader, StorageBank, DropperElevator, WaterStreamBus, contracts, archetype, and coverage).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to .litematic file or world dir (if box is provided)"},
                "box": {"type": "array", "items": {"type": "integer"}, "minItems": 6, "maxItems": 6},
                "dimension": {"type": "string", "enum": ["overworld", "nether", "end"], "default": "overworld"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "patch_schematic",
        "description": "Surgically set or remove individual blocks (with exact blockstate properties) in a .litematic schematic without altering untouched NBT.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "in_path": {"type": "string"},
                "out_path": {"type": "string"},
                "set_blocks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "pos": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                            "block": {"type": "string"},
                            "props": {"type": "object", "additionalProperties": {"type": "string"}},
                        },
                        "required": ["pos", "block"],
                    },
                },
                "remove_blocks": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                },
            },
            "required": ["in_path", "out_path"],
        },
    },
]


def _make_runner() -> OracleRunner:
    return OracleRunner(**resolve_oracle_config())


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "inspect_schematic":
        vol = load_litematic(args["path"])
        return extract_circuit_graph(vol).to_dict(include_geometry=bool(args.get("full_graph", False)))

    if name == "inspect_world_box":
        b = args["box"]
        vol = extract_world_box(
            args["world_dir"],
            (int(b[0]), int(b[1]), int(b[2])),
            (int(b[3]), int(b[4]), int(b[5])),
            dimension=args.get("dimension", "overworld"),
            name=args.get("name"),
        )
        return extract_circuit_graph(vol).to_dict(include_geometry=False)

    if name == "list_filter_slices":
        slices, meta = detect_filter_slices(args["path"])
        return {
            **meta,
            "slice_count": len(slices),
            "slices": [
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
        }

    if name == "configure_filters":
        return configure_litematic_filters(
            in_path=args["in_path"],
            out_path=args["out_path"],
            items=list(args["items"]),
            target_idle_ss=int(args.get("target_idle_ss", 2)),
            filler_item=str(args.get("filler_item", "minecraft:stick")),
            filler_name=str(args.get("filler_name", "rb_filter_filler")),
        )

    if name == "verify_sort":
        orig = tuple(int(x) for x in args.get("origin", [0, 64, 0]))
        inp = tuple(int(x) for x in args["input_pos_local"]) if args.get("input_pos_local") else None
        return verify_storage_sort(
            schematic_path=args["schematic_path"],
            runner=_make_runner(),
            inject_items=args["inject_items"],
            origin=orig,
            input_pos_local=inp,
            input_mode=str(args.get("input_mode", "container")),
            ticks=int(args.get("ticks", 1200)),
        )

    if name == "locationality_sweep":
        orig = tuple(int(x) for x in args.get("base_origin", [0, 64, 0]))
        inp = tuple(int(x) for x in args["input_pos_local"]) if args.get("input_pos_local") else None
        offs = [(int(o[0]), int(o[1])) for o in args["offsets"]] if args.get("offsets") else None
        return locationality_sweep(
            schematic_path=args["schematic_path"],
            runner=_make_runner(),
            inject_items=args["inject_items"],
            base_origin=orig,
            offsets=offs,
            input_pos_local=inp,
            input_mode=str(args.get("input_mode", "container")),
            ticks=int(args.get("ticks", 800)),
        )

    if name == "verify_farm":
        orig = tuple(int(x) for x in args.get("origin", [0, 64, 0]))
        afk = tuple(int(x) for x in args["afk_local"]) if args.get("afk_local") else None
        return verify_farm(
            schematic_path=args["schematic_path"],
            runner=_make_runner(),
            origin=orig,
            afk_local=afk,
            ticks=int(args.get("ticks", 6000)),
            warmup_ticks=int(args.get("warmup_ticks", 200)),
            random_tick_speed=int(args.get("random_tick_speed", 3)),
            spawn_mobs=bool(args.get("spawn_mobs", True)),
        )

    if name == "inspect_region":
        vol = load_litematic(args["path"])
        p = args["pos"]
        return inspect_region_window(vol, (int(p[0]), int(p[1]), int(p[2])), radius=int(args.get("radius", 3)))

    if name == "lift_ontology":
        if args.get("box"):
            b = args["box"]
            vol = extract_world_box(
                args["path"],
                (int(b[0]), int(b[1]), int(b[2])),
                (int(b[3]), int(b[4]), int(b[5])),
                dimension=args.get("dimension", "overworld"),
            )
        else:
            vol = load_litematic(args["path"])
        return lift_minecraft_ontology(vol)

    if name == "patch_schematic":
        rems = [(int(c[0]), int(c[1]), int(c[2])) for c in args.get("remove_blocks", [])]
        return patch_litematic(
            in_path=args["in_path"],
            out_path=args["out_path"],
            set_blocks=args.get("set_blocks"),
            remove_blocks=rems,
        )

    raise KeyError(f"Unknown tool: {name}")


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            continue
        if method == "initialize":
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            })
        elif method == "ping":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                result = dispatch_tool(tname, targs)
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "isError": False,
                    },
                })
            except Exception as e:
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}],
                        "isError": True,
                    },
                })
        elif req_id is not None:
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
