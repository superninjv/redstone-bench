"""Typed redstone & storage state-machine graph extractor and static DRC.

Turns any Volume (from .litematic or live .mca world slice) into a formal directed typed
graph G = (V, E) with vanilla-accurate comparator signal strengths, hopper/dropper item-flow
edges, game-tick signal propagation latencies, QC links, motif detection (item filters,
feedback clocks, external ports), and static DRC findings (chunk-border crossings, unlocked
hopper hotspots).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .volume import BlockState, Coord, Volume

# Cardinal and vertical unit vectors in Minecraft coordinates (+X east, +Y up, +Z south)
DIRS: dict[str, Coord] = {
    "north": (0, 0, -1),
    "south": (0, 0, 1),
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "up": (0, 1, 0),
    "down": (0, -1, 0),
}

OPPOSITE: dict[str, str] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
    "up": "down",
    "down": "up",
}

PERPENDICULAR: dict[str, tuple[str, str]] = {
    "north": ("east", "west"),
    "south": ("east", "west"),
    "east": ("north", "south"),
    "west": ("north", "south"),
}

# Container slot capacities in Java Edition (used for exact comparator signal-strength math)
CONTAINER_SLOTS: dict[str, int] = {
    "hopper": 5,
    "dropper": 9,
    "dispenser": 9,
    "crafter": 9,
    "chest": 27,
    "trapped_chest": 27,
    "barrel": 27,
    "furnace": 3,
    "blast_furnace": 3,
    "smoker": 3,
    "brewing_stand": 5,
    "decorated_pot": 1,
    "chiseled_bookshelf": 6,
}

# Non-stackable (max stack 1) and 16-stack item suffixes/names for exact comparator math
STACK_16_ITEMS = frozenset({
    "ender_pearl", "snowball", "egg", "bucket", "armor_stand", "honey_bottle",
    "written_book", "writable_book", "blue_egg", "brown_egg",
})
STACK_16_SUFFIXES = ("_sign", "_hanging_sign", "_banner")
STACK_1_SUFFIXES = (
    "_sword", "_pickaxe", "_axe", "_shovel", "_hoe", "_helmet", "_chestplate",
    "_leggings", "_boots", "_shulker_box", "_boat", "_chest_boat", "_minecart",
    "_horse_armor", "_music_disc", "_bucket", "_stew", "_soup", "_bed",
)
STACK_1_EXACT = frozenset({
    "shulker_box", "bow", "crossbow", "trident", "shield", "elytra", "fishing_rod",
    "flint_and_steel", "shears", "totem_of_undying", "potion", "splash_potion",
    "lingering_potion", "enchanted_book", "saddle", "mace", "minecart", "spyglass",
    "brush", "goat_horn", "cake", "water_bucket", "lava_bucket", "milk_bucket",
    "powder_snow_bucket", "bundle",
})

LOGIC_BLOCKS = frozenset({
    "redstone_wire", "repeater", "comparator", "redstone_torch", "redstone_wall_torch",
    "observer", "redstone_block", "target", "daylight_detector", "sculk_sensor",
    "calibrated_sculk_sensor", "lever", "tripwire_hook", "detector_rail",
    "powered_rail", "activator_rail", "copper_bulb", "exposed_copper_bulb",
    "weathered_copper_bulb", "oxidized_copper_bulb", "waxed_copper_bulb",
    "waxed_exposed_copper_bulb", "waxed_weathered_copper_bulb", "waxed_oxidized_copper_bulb",
    "lectern", "lightning_rod",
})

ACTUATOR_BLOCKS = frozenset({
    "piston", "sticky_piston", "piston_head", "moving_piston", "note_block",
    "redstone_lamp", "bell", "iron_door", "iron_trapdoor",
})

TRANSPORT_BLOCKS = frozenset({
    "water", "ice", "packed_ice", "blue_ice", "soul_sand", "magma_block",
    "honey_block", "slime_block", "cobweb", "powder_snow", "rail",
})

QC_CAPABLE_BLOCKS = frozenset({"piston", "sticky_piston", "dropper", "dispenser"})

# Blocks that are definitely non-opaque / transparent to redstone conduction & comparator pass-through
NON_SOLID_NAMES = frozenset({
    "air", "cave_air", "void_air", "glass", "tinted_glass", "water", "lava",
    "redstone_wire", "repeater", "comparator", "redstone_torch", "redstone_wall_torch",
    "lever", "tripwire_hook", "tripwire", "rail", "powered_rail", "detector_rail",
    "activator_rail", "hopper", "chest", "trapped_chest", "ice", "slime_block",
    "honey_block", "piston", "sticky_piston", "piston_head", "glowstone", "sea_lantern",
    "scaffolding", "cobweb", "snow", "carpet", "sign", "ladder", "vine", "chain",
    "iron_bars", "end_rod", "lightning_rod", "flower_pot", "candle", "lantern",
    "soul_lantern", "torch", "soul_torch", "wall_torch", "soul_wall_torch",
})


def _add(c: Coord, d: Coord) -> Coord:
    return (c[0] + d[0], c[1] + d[1], c[2] + d[2])


def _is_shulker_box(name: str) -> bool:
    return name == "shulker_box" or name.endswith("_shulker_box")


def _container_slots(name: str) -> int | None:
    if name in CONTAINER_SLOTS:
        return CONTAINER_SLOTS[name]
    if _is_shulker_box(name):
        return 27
    return None


def _item_max_stack(item_id: str) -> int:
    short = item_id.removeprefix("minecraft:")
    if short in STACK_1_EXACT or short.endswith(STACK_1_SUFFIXES):
        return 1
    if short in STACK_16_ITEMS or short.endswith(STACK_16_SUFFIXES):
        return 16
    return 64


def compute_comparator_signal(block: BlockState, be: dict[str, Any] | None) -> int | None:
    """Compute exact vanilla comparator output signal strength (0..15) if block is readable."""
    name = block.name
    if name == "composter":
        return int(block.prop("level", "0") or 0)
    if name == "water_cauldron" or name == "powder_snow_cauldron":
        return int(block.prop("level", "0") or 0)
    if name == "lava_cauldron":
        return 3
    if name == "cake":
        bites = int(block.prop("bites", "0") or 0)
        return (7 - bites) * 2
    if name == "lectern":
        if block.prop("has_book") != "true":
            return 0
        if not be:
            return 1
        page = int(be.get("Page", 0))
        # Vanilla formula needs total book pages; fall back cleanly if Book pages aren't in NBT
        book = be.get("Book") or {}
        comps = book.get("components") or {}
        wb = comps.get("minecraft:written_book_content") or comps.get("minecraft:writable_book_content") or {}
        pages = wb.get("pages") or (book.get("tag") or {}).get("pages") or []
        total_pages = max(1, len(pages))
        if total_pages == 1:
            return 15
        return int(math.floor(14.0 * page / (total_pages - 1))) + 1

    slots = _container_slots(name)
    if slots is None:
        return None
    if not be:
        return 0
    items = be.get("Items") or []
    if not items:
        return 0
    fill_sum = 0.0
    for it in items:
        cnt = int(it.get("count", it.get("Count", 0)))
        if cnt <= 0:
            continue
        item_id = str(it.get("id", ""))
        fill_sum += cnt / _item_max_stack(item_id)
    if fill_sum <= 0.0:
        return 0
    return min(15, 1 + int(math.floor(14.0 * fill_sum / slots)))


def _is_solid_conductor(block: BlockState | None) -> bool:
    if block is None:
        return False
    n = block.name
    if n in NON_SOLID_NAMES:
        return False
    if _is_shulker_box(n):
        return False
    if n.endswith((
        "_slab", "_stairs", "_glass", "_glass_pane", "_fence", "_fence_gate",
        "_wall", "_door", "_trapdoor", "_button", "_pressure_plate", "_carpet",
        "_sign", "_hanging_sign", "_banner", "_leaves", "_bed", "_candle",
        "_lantern", "_torch", "_rail", "_pane",
    )):
        return False
    return True


def _classify_node(block: BlockState) -> str | None:
    n = block.name
    if _container_slots(n) is not None or n in ("composter", "water_cauldron", "lava_cauldron", "powder_snow_cauldron", "cake", "jukebox"):
        return "container"
    if n in LOGIC_BLOCKS or n.endswith(("_button", "_pressure_plate")):
        return "logic"
    if n in ACTUATOR_BLOCKS or n.endswith(("_trapdoor", "_fence_gate", "_door")):
        return "actuator"
    if n in TRANSPORT_BLOCKS:
        return "transport"
    return None


@dataclass
class CircuitGraph:
    """Formal typed state-machine graph extracted from a Minecraft Volume."""

    name: str
    origin: Coord
    size: Coord
    mc_data_version: int | None
    nodes: dict[Coord, dict[str, Any]] = field(default_factory=dict)
    edges: list[dict[str, Any]] = field(default_factory=list)
    motifs: dict[str, Any] = field(default_factory=dict)
    drc: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_geometry: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "origin": list(self.origin),
            "size": list(self.size),
            "mc_data_version": self.mc_data_version,
            "summary": self.summary,
            "motifs": self.motifs,
            "drc": self.drc,
        }
        if include_geometry:
            out["nodes"] = [{"pos": list(c), **data} for c, data in self.nodes.items()]
            out["edges"] = self.edges
        return out


def extract_circuit_graph(volume: Volume) -> CircuitGraph:
    """Build the typed state-machine graph, motif catalog, and static DRC for a Volume."""
    blocks = volume.blocks
    bes = volume.block_entities
    g = CircuitGraph(
        name=volume.name,
        origin=volume.origin,
        size=volume.size,
        mc_data_version=volume.mc_data_version,
    )

    # 1. Index functional nodes (containers, logic, actuators, transport)
    role_counts: Counter[str] = Counter()
    block_counts: Counter[str] = Counter()
    for coord, bs in blocks.items():
        role = _classify_node(bs)
        if role is None:
            continue
        role_counts[role] += 1
        block_counts[bs.name] += 1
        node: dict[str, Any] = {"role": role, "block": bs.name}
        props = bs.props_dict()
        if props:
            node["props"] = props
        be = bes.get(coord)
        sig = compute_comparator_signal(bs, be)
        if sig is not None:
            node["signal_out"] = sig
        if be and "Items" in be:
            items = be.get("Items") or []
            node["item_stacks"] = len(items)
            node["item_total"] = sum(int(i.get("count", i.get("Count", 0))) for i in items)
            # Capture distinct item types (super helpful for identifying filter hoppers!)
            types = sorted({str(i.get("id", "")).removeprefix("minecraft:") for i in items if i.get("id")})
            if types:
                node["item_types"] = types[:6]
        g.nodes[coord] = node

    # Track directed logic adjacency for cycle/clock detection and hopper lock detection
    logic_adj: dict[Coord, list[tuple[Coord, int]]] = defaultdict(list)
    hopper_lock_sources: dict[Coord, list[Coord]] = defaultdict(list)
    open_item_outputs: list[dict[str, Any]] = []
    open_item_inputs: list[Coord] = []
    qc_sites: list[dict[str, Any]] = []
    chunk_crossings: Counter[str] = Counter()

    def add_edge(src: Coord, dst: Coord, etype: str, **extra: Any) -> None:
        edge: dict[str, Any] = {"src": list(src), "dst": list(dst), "type": etype, **extra}
        g.edges.append(edge)
        if (src[0] >> 4) != (dst[0] >> 4) or (src[2] >> 4) != (dst[2] >> 4):
            chunk_crossings[etype] += 1

    # 2. Extract vanilla-accurate item-flow, signal-read, signal-propagation, and QC edges
    for coord, node in g.nodes.items():
        bs = blocks[coord]
        name = bs.name

        # --- Hoppers: push into facing target + pull from y+1 container ---
        if name == "hopper":
            facing = bs.prop("facing", "down") or "down"
            dst = _add(coord, DIRS[facing])
            if dst in g.nodes and g.nodes[dst]["role"] == "container":
                add_edge(coord, dst, "ITEM_PUSH", rate_gt=8, facing=facing)
            elif dst not in blocks:
                open_item_outputs.append({"pos": list(coord), "block": "hopper", "facing": facing})

            above = _add(coord, DIRS["up"])
            if above in g.nodes and g.nodes[above]["role"] == "container":
                add_edge(above, coord, "ITEM_PULL", rate_gt=8)
            elif above not in blocks or (above in g.nodes and g.nodes[above]["role"] == "transport"):
                open_item_inputs.append(coord)

        # --- Droppers / Dispensers / Crafters: push/eject into facing block ---
        elif name in ("dropper", "dispenser", "crafter"):
            facing = bs.prop("facing", "north") or "north"
            dst = _add(coord, DIRS[facing])
            if dst in g.nodes and g.nodes[dst]["role"] in ("container", "transport"):
                add_edge(coord, dst, "ITEM_PUSH", triggered=True, facing=facing)
            elif dst not in blocks:
                open_item_outputs.append({"pos": list(coord), "block": name, "facing": facing})

        # --- Comparators: facing points TOWARD back input; output is OPPOSITE facing ---
        elif name == "comparator":
            back_dir = bs.prop("facing", "north") or "north"
            front_dir = OPPOSITE[back_dir]
            mode = bs.prop("mode", "compare") or "compare"
            back_pos = _add(coord, DIRS[back_dir])
            front_pos = _add(coord, DIRS[front_dir])

            # Direct read behind comparator, or through a solid opaque block 2 blocks behind
            if back_pos in g.nodes and (
                "signal_out" in g.nodes[back_pos] or g.nodes[back_pos]["role"] == "logic"
            ):
                add_edge(back_pos, coord, "SIGNAL_READ", through_block=False)
                logic_adj[back_pos].append((coord, 2))
            elif _is_solid_conductor(blocks.get(back_pos)):
                far_back = _add(back_pos, DIRS[back_dir])
                if far_back in g.nodes and "signal_out" in g.nodes[far_back]:
                    add_edge(far_back, coord, "SIGNAL_READ", through_block=True)
                    logic_adj[far_back].append((coord, 2))

            # Side inputs (compare / subtract): repeaters/comparators only feed side if pointing INTO coord (s_facing == sdir)
            for sdir in PERPENDICULAR.get(back_dir, ()):
                spos = _add(coord, DIRS[sdir])
                if spos not in g.nodes:
                    continue
                sblk = g.nodes[spos]["block"]
                if sblk in ("redstone_wire", "redstone_block"):
                    add_edge(spos, coord, "SIGNAL_SIDE", mode=mode)
                    logic_adj[spos].append((coord, 2))
                elif sblk in ("repeater", "comparator"):
                    sf = blocks[spos].prop("facing", "north") or "north"
                    if sf == sdir:
                        add_edge(spos, coord, "SIGNAL_SIDE", mode=mode)
                        logic_adj[spos].append((coord, 2))

            # Output to front node (or through solid block into adjacent nodes)
            if front_pos in g.nodes:
                add_edge(coord, front_pos, "SIGNAL_PROP", delay_gt=2, mode=mode)
                logic_adj[coord].append((front_pos, 2))
                if g.nodes[front_pos]["block"] == "hopper":
                    hopper_lock_sources[front_pos].append(coord)
            elif _is_solid_conductor(blocks.get(front_pos)):
                for dvec in DIRS.values():
                    adj = _add(front_pos, dvec)
                    if adj != coord and adj in g.nodes:
                        add_edge(coord, adj, "SIGNAL_PROP", delay_gt=2, via_solid=True, mode=mode)
                        logic_adj[coord].append((adj, 2))
                        if g.nodes[adj]["block"] == "hopper":
                            hopper_lock_sources[adj].append(coord)

        # --- Repeaters: facing points TOWARD input; output is OPPOSITE facing ---
        elif name == "repeater":
            in_dir = bs.prop("facing", "north") or "north"
            out_dir = OPPOSITE[in_dir]
            delay_gt = int(bs.prop("delay", "1") or 1) * 2
            in_pos = _add(coord, DIRS[in_dir])
            out_pos = _add(coord, DIRS[out_dir])

            if in_pos in g.nodes:
                add_edge(in_pos, coord, "SIGNAL_PROP", delay_gt=0)
                logic_adj[in_pos].append((coord, 0))
            if out_pos in g.nodes:
                add_edge(coord, out_pos, "SIGNAL_PROP", delay_gt=delay_gt)
                logic_adj[coord].append((out_pos, delay_gt))
                if g.nodes[out_pos]["block"] == "hopper":
                    hopper_lock_sources[out_pos].append(coord)
            elif _is_solid_conductor(blocks.get(out_pos)):
                for dvec in DIRS.values():
                    adj = _add(out_pos, dvec)
                    if adj != coord and adj in g.nodes:
                        add_edge(coord, adj, "SIGNAL_PROP", delay_gt=delay_gt, via_solid=True)
                        logic_adj[coord].append((adj, delay_gt))
                        if g.nodes[adj]["block"] == "hopper":
                            hopper_lock_sources[adj].append(coord)

            # Side repeater locking: only when side repeater/comparator actually outputs INTO coord (s_facing == sdir)
            for sdir in PERPENDICULAR.get(in_dir, ()):
                spos = _add(coord, DIRS[sdir])
                if spos in g.nodes and g.nodes[spos]["block"] in ("repeater", "comparator"):
                    sf = blocks[spos].prop("facing", "north") or "north"
                    if sf == sdir:
                        add_edge(spos, coord, "REPEATER_LOCK")

        # --- Observers: facing watches observed block; output is OPPOSITE facing ---
        elif name == "observer":
            watch_dir = bs.prop("facing", "north") or "north"
            out_dir = OPPOSITE[watch_dir]
            watched = _add(coord, DIRS[watch_dir])
            out_pos = _add(coord, DIRS[out_dir])
            if watched in g.nodes:
                add_edge(watched, coord, "OBSERVE", delay_gt=2)
                logic_adj[watched].append((coord, 2))
            if out_pos in g.nodes:
                add_edge(coord, out_pos, "SIGNAL_PROP", delay_gt=2, pulse_gt=2)
                logic_adj[coord].append((out_pos, 2))
                if g.nodes[out_pos]["block"] == "hopper":
                    hopper_lock_sources[out_pos].append(coord)
            elif _is_solid_conductor(blocks.get(out_pos)):
                for dvec in DIRS.values():
                    adj = _add(out_pos, dvec)
                    if adj != coord and adj in g.nodes:
                        add_edge(coord, adj, "SIGNAL_PROP", delay_gt=2, via_solid=True, pulse_gt=2)
                        logic_adj[coord].append((adj, 2))
                        if g.nodes[adj]["block"] == "hopper":
                            hopper_lock_sources[adj].append(coord)

        # --- Redstone torches: inverted output to all 5 non-attached neighbors + block above ---
        elif name in ("redstone_torch", "redstone_wall_torch"):
            attach_dir = OPPOSITE[bs.prop("facing", "north") or "north"] if name == "redstone_wall_torch" else "down"
            attach_pos = _add(coord, DIRS[attach_dir])
            for dname, dvec in DIRS.items():
                if dname == attach_dir:
                    continue
                nbr = _add(coord, dvec)
                if nbr in g.nodes:
                    add_edge(coord, nbr, "SIGNAL_PROP", delay_gt=2, inverted=True)
                    logic_adj[coord].append((nbr, 2))
                    if g.nodes[nbr]["block"] == "hopper":
                        hopper_lock_sources[nbr].append(coord)
                elif dname == "up" and _is_solid_conductor(blocks.get(nbr)):
                    for d2 in DIRS.values():
                        adj = _add(nbr, d2)
                        if adj != coord and adj in g.nodes:
                            add_edge(coord, adj, "SIGNAL_PROP", delay_gt=2, inverted=True, via_solid=True)
                            logic_adj[coord].append((adj, 2))
                            if g.nodes[adj]["block"] == "hopper":
                                hopper_lock_sources[adj].append(coord)
            # Check signals powering the torch's attached block
            if _is_solid_conductor(blocks.get(attach_pos)):
                for dvec in DIRS.values():
                    src = _add(attach_pos, dvec)
                    if src != coord and src in g.nodes and g.nodes[src]["block"] in (
                        "redstone_wire", "repeater", "comparator", "observer", "redstone_torch", "redstone_wall_torch"
                    ):
                        logic_adj[src].append((coord, 2))

        # --- Redstone dust: connects to adjacent dust / components / hopper below ---
        elif name == "redstone_wire":
            for dname in ("north", "south", "east", "west"):
                conn = bs.prop(dname, "none")
                if conn == "none":
                    continue
                step = DIRS[dname]
                nbr = _add(coord, step)
                if conn == "up":
                    nbr = _add(nbr, DIRS["up"])
                if nbr in g.nodes:
                    # Avoid duplicating undirected wire-to-wire edges in both directions
                    if g.nodes[nbr]["block"] != "redstone_wire" or coord < nbr:
                        add_edge(coord, nbr, "WIRE_LINK", delay_gt=0)
                    logic_adj[coord].append((nbr, 0))
                    if g.nodes[nbr]["block"] == "hopper":
                        hopper_lock_sources[nbr].append(coord)
                else:
                    # Step down 1 block for dust climbing down
                    down_nbr = _add(nbr, DIRS["down"])
                    if down_nbr in g.nodes and g.nodes[down_nbr]["block"] == "redstone_wire":
                        if coord < down_nbr:
                            add_edge(coord, down_nbr, "WIRE_LINK", delay_gt=0)
                        logic_adj[coord].append((down_nbr, 0))
            # Dust powers the block directly beneath it (and locks hoppers directly beneath or adjacent to that block)
            below = _add(coord, DIRS["down"])
            if below in g.nodes and g.nodes[below]["block"] == "hopper":
                add_edge(coord, below, "SIGNAL_PROP", delay_gt=0)
                hopper_lock_sources[below].append(coord)
            elif _is_solid_conductor(blocks.get(below)):
                for dvec in DIRS.values():
                    adj = _add(below, dvec)
                    if adj != coord and adj in g.nodes and g.nodes[adj]["block"] == "hopper":
                        hopper_lock_sources[adj].append(coord)

        # --- Redstone blocks & levers directly lock adjacent hoppers ---
        elif name in ("redstone_block", "lever"):
            for dvec in DIRS.values():
                nbr = _add(coord, dvec)
                if nbr in g.nodes and g.nodes[nbr]["block"] == "hopper":
                    add_edge(coord, nbr, "SIGNAL_PROP", delay_gt=0)
                    hopper_lock_sources[nbr].append(coord)

        # --- Quasi-Connectivity (QC) check for pistons, droppers, dispensers ---
        if name in QC_CAPABLE_BLOCKS:
            above = _add(coord, DIRS["up"])
            above2 = _add(above, DIRS["up"])
            qc_triggers: list[Coord] = []
            for cand in (above2,) + tuple(_add(above, DIRS[d]) for d in ("north", "south", "east", "west")):
                if cand in g.nodes and g.nodes[cand]["role"] == "logic":
                    qc_triggers.append(cand)
            if qc_triggers:
                qc_sites.append({"pos": list(coord), "block": name, "triggers": [list(t) for t in qc_triggers[:4]]})
                for t in qc_triggers:
                    add_edge(t, coord, "QC_LINK", delay_gt=0)

    # 3. Motif detection: SS2/SS3 item filters, hopper-locking coverage, feedback clocks
    item_filters: list[dict[str, Any]] = []
    comparator_reads_of: dict[Coord, list[Coord]] = defaultdict(list)
    for e in g.edges:
        if e["type"] == "SIGNAL_READ":
            comparator_reads_of[tuple(e["src"])].append(tuple(e["dst"]))

    total_hoppers = 0
    locked_hoppers = 0
    unlocked_hoppers: list[Coord] = []
    for coord, node in g.nodes.items():
        if node["block"] != "hopper":
            continue
        total_hoppers += 1
        has_lock = len(hopper_lock_sources[coord]) > 0 or node.get("props", {}).get("enabled") == "false"
        if has_lock:
            locked_hoppers += 1
        else:
            unlocked_hoppers.append(coord)

        # Classic storage-tech item filter: hopper read by a comparator AND holding filter items (SS 1..4)
        sig = node.get("signal_out", 0)
        if comparator_reads_of.get(coord) and 1 <= sig <= 4 and node.get("item_stacks", 0) >= 4:
            item_filters.append({
                "pos": list(coord),
                "signal_out": sig,
                "item_total": node.get("item_total", 0),
                "item_types": node.get("item_types", []),
            })

    # Tarjan SCC on logic_adj to detect feedback clocks / latches / memory loops
    scc_index = 0
    stack: list[Coord] = []
    on_stack: set[Coord] = set()
    indices: dict[Coord, int] = {}
    lowlink: dict[Coord, int] = {}
    sccs: list[list[Coord]] = []

    def strongconnect(v: Coord) -> None:
        nonlocal scc_index
        # Iterative Tarjan avoids Python recursion limits on 14,000-node mega halls
        call_stack: list[tuple[Coord, int]] = [(v, 0)]
        indices[v] = lowlink[v] = scc_index
        scc_index += 1
        stack.append(v)
        on_stack.add(v)
        while call_stack:
            u, idx = call_stack[-1]
            nbrs = logic_adj.get(u, ())
            if idx < len(nbrs):
                call_stack[-1] = (u, idx + 1)
                w, _ = nbrs[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = scc_index
                    scc_index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[u] = min(lowlink[u], indices[w])
            else:
                call_stack.pop()
                if lowlink[u] == indices[u]:
                    comp: list[Coord] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    if len(comp) >= 2:
                        sccs.append(comp)
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[u])

    for v in list(logic_adj.keys()):
        if v not in indices:
            strongconnect(v)

    # Filter SCCs to genuine clocked/latched loops (ignore pure undirected redstone_wire chains)
    logic_loops = []
    for comp in sccs:
        comp_blocks = Counter(g.nodes[c]["block"] for c in comp if c in g.nodes)
        non_wire = sum(cnt for b, cnt in comp_blocks.items() if b != "redstone_wire")
        if non_wire >= 2:
            logic_loops.append({"size": len(comp), "components": dict(comp_blocks.most_common(5))})
    logic_loops.sort(key=lambda x: x["size"], reverse=True)

    edge_counts = Counter(e["type"] for e in g.edges)
    entity_counts = Counter(
        str(ent.get("id", "unknown")).removeprefix("minecraft:") for ent in volume.entities
    )

    g.summary = {
        "total_non_air_blocks": len(blocks),
        "functional_nodes": len(g.nodes),
        "total_edges": len(g.edges),
        "roles": dict(role_counts),
        "top_functional_blocks": dict(block_counts.most_common(12)),
        "edge_types": dict(edge_counts),
        "entities": dict(entity_counts.most_common(8)),
    }

    g.motifs = {
        "item_filter_slices": len(item_filters),
        "item_filter_samples": item_filters[:10],
        "feedback_logic_loops": len(logic_loops),
        "largest_logic_loops": logic_loops[:8],
        "open_item_inputs": len(open_item_inputs),
        "open_item_outputs": len(open_item_outputs),
        "open_output_samples": open_item_outputs[:8],
    }

    g.drc = {
        "total_hoppers": total_hoppers,
        "locked_or_lockable_hoppers": locked_hoppers,
        "unlocked_hoppers": len(unlocked_hoppers),
        "hopper_lock_ratio": round(locked_hoppers / total_hoppers, 3) if total_hoppers else 1.0,
        "qc_interaction_sites": len(qc_sites),
        "chunk_border_edge_crossings": dict(chunk_crossings),
        "total_chunk_border_crossings": sum(chunk_crossings.values()),
    }

    return g
