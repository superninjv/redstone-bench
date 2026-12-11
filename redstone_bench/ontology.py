"""Level-1 -> Level-2/3 functional ontology lifter for Minecraft storage & redstone circuits.

Lifts a low-level CircuitGraph (blocks + typed physical couplings) into recognizable TMC
engineering primitives (FilterSlice, ShulkerBoxLoader, ShulkerBoxUnloader, EncodedBinaryBus,
StorageBank, DropperElevator, WaterStreamBus, MinecartRailBus, AutoCrafterCell, ClockLoop,
ObserverRelay, PistonMechanism) plus inter-subsystem contracts and honest coverage metrics.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from .graph import CircuitGraph, extract_circuit_graph
from .volume import Coord, Volume

DIR_OFFSETS: dict[str, Coord] = {
    "north": (0, 0, -1),
    "south": (0, 0, 1),
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "up": (0, 1, 0),
    "down": (0, -1, 0),
}

CARDINAL_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
STORAGE_BLOCKS = frozenset({"chest", "trapped_chest", "barrel"})
WATER_TRANSPORT_BLOCKS = frozenset({"water", "packed_ice", "blue_ice", "ice", "soul_sand", "magma_block"})
RAIL_BLOCKS = frozenset({"rail", "powered_rail", "detector_rail", "activator_rail"})
PISTON_BLOCKS = frozenset({"piston", "sticky_piston"})
FARM_INDICATOR_BLOCKS = frozenset({
    "sugar_cane", "bamboo", "cactus", "kelp", "kelp_plant", "melon_stem", "pumpkin_stem",
    "attached_melon_stem", "attached_pumpkin_stem", "farmland", "sweet_berry_bush",
    "moss_block", "beehive", "bee_nest", "pointed_dripstone", "sculk_catalyst",
})


def _is_shulker(name: str) -> bool:
    return name == "shulker_box" or name.endswith("_shulker_box")


def _bbox(coords: set[Coord] | list[Coord]) -> list[int]:
    if not coords:
        return [0, 0, 0, 0, 0, 0]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    return [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]


def _facing_target(pos: Coord, props: dict[str, str]) -> Coord | None:
    f = props.get("facing")
    if f in DIR_OFFSETS:
        dx, dy, dz = DIR_OFFSETS[f]
        return (pos[0] + dx, pos[1] + dy, pos[2] + dz)
    return None


@dataclass
class OntologyCell:
    kind: str
    nodes: set[Coord] = field(default_factory=set)
    props: dict[str, Any] = field(default_factory=dict)


def _connected_components(nodes: set[Coord], adj: dict[Coord, set[Coord]]) -> list[set[Coord]]:
    seen: set[Coord] = set()
    comps: list[set[Coord]] = []
    for start in nodes:
        if start in seen:
            continue
        comp: set[Coord] = set()
        q: deque[Coord] = deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            comp.add(u)
            for v in adj.get(u, ()):
                if v in nodes and v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(comp)
    return comps


def lift_minecraft_ontology(vol: Volume, graph: CircuitGraph | None = None) -> dict[str, Any]:
    """Lift a Volume + CircuitGraph into the unified Level-2/Level-3 Game-EDA Ontology IR."""
    g = graph if graph is not None else extract_circuit_graph(vol)
    nodes = g.nodes
    edges = g.edges

    # Build fast adjacency indexes by edge type and undirected coupling
    out_by_type: dict[str, dict[Coord, list[Coord]]] = defaultdict(lambda: defaultdict(list))
    in_by_type: dict[str, dict[Coord, list[Coord]]] = defaultdict(lambda: defaultdict(list))
    undir_adj: dict[Coord, set[Coord]] = defaultdict(set)
    for e in edges:
        s = tuple(e["src"])
        d = tuple(e["dst"])
        et = e["type"]
        out_by_type[et][s].append(d)
        in_by_type[et][d].append(s)
        undir_adj[s].add(d)
        undir_adj[d].add(s)

    # Spatial 6-neighbor adjacency among functional nodes
    spatial_adj: dict[Coord, set[Coord]] = defaultdict(set)
    for pos in nodes:
        x, y, z = pos
        for dx, dy, dz in CARDINAL_6:
            nb = (x + dx, y + dy, z + dz)
            if nb in nodes:
                spatial_adj[pos].add(nb)

    cells: list[OntologyCell] = []
    claimed: set[Coord] = set()

    def register(kind: str, cnodes: set[Coord], props: dict[str, Any]) -> None:
        valid = {c for c in cnodes if c in nodes}
        if not valid:
            return
        cells.append(OntologyCell(kind=kind, nodes=valid, props=props))
        claimed.update(valid)

    # ------------------------------------------------------------------
    # 1. EncodedBinaryBus / RepeaterLockRegister (REPEATER_LOCK networks)
    # ------------------------------------------------------------------
    lock_nodes: set[Coord] = set()
    lock_adj: dict[Coord, set[Coord]] = defaultdict(set)
    for e in edges:
        if e["type"] == "REPEATER_LOCK":
            s, d = tuple(e["src"]), tuple(e["dst"])
            lock_nodes.add(s)
            lock_nodes.add(d)
            lock_adj[s].add(d)
            lock_adj[d].add(s)
    # Also bridge adjacent locked repeaters / wires / torches on the same bus
    if lock_nodes:
        # Expand 1 hop into directly driving wires/comparators/redstone_blocks
        bus_expanded = set(lock_nodes)
        for u in list(lock_nodes):
            for v in undir_adj.get(u, ()):
                if v in nodes and nodes[v]["block"] in ("repeater", "redstone_wire", "redstone_wall_torch", "redstone_torch", "observer", "redstone_block"):
                    bus_expanded.add(v)
                    lock_adj[u].add(v)
                    lock_adj[v].add(u)
        # Connect spatially adjacent bus nodes
        for u in bus_expanded:
            for nb in spatial_adj.get(u, ()):
                if nb in bus_expanded:
                    lock_adj[u].add(nb)
                    lock_adj[nb].add(u)

        for comp in _connected_components(bus_expanded, lock_adj):
            n_locks = sum(
                1 for e in edges
                if e["type"] == "REPEATER_LOCK" and tuple(e["src"]) in comp and tuple(e["dst"]) in comp
            )
            if n_locks == 0:
                continue
            bb = _bbox(comp)
            span_x, span_z = bb[3] - bb[0] + 1, bb[5] - bb[2] + 1
            axis = "X" if span_x >= span_z else "Z"
            y_layers = Counter(c[1] for c in comp if c in lock_nodes).most_common(6)
            # Distinguish a true multi-bit stacked binary bus (>= 4 distinct Y/bit planes with repeater-to-repeater locks)
            # from a single-plane comparator-locked repeater rail (common in MIS / tiled chest halls)
            r2r_locks = sum(
                1 for e in edges
                if e["type"] == "REPEATER_LOCK"
                and tuple(e["src"]) in comp and tuple(e["dst"]) in comp
                and nodes[tuple(e["src"])]["block"] == "repeater"
            )
            if len(y_layers) >= 4 and r2r_locks >= 32:
                kind = "EncodedBinaryBus"
            elif n_locks >= 8:
                kind = "RepeaterLockRail"
            else:
                kind = "RepeaterLockLatch"
            register(kind, comp, {
                "lock_edges": n_locks,
                "repeater_to_repeater_locks": r2r_locks,
                "axis": axis,
                "span_x": span_x,
                "span_z": span_z,
                "top_y_layers": [y for y, _ in y_layers],
            })

    # ------------------------------------------------------------------
    # 2. ShulkerBoxLoader & ShulkerBoxUnloader (dispenser + box slot + hopper/piston/comparator)
    # ------------------------------------------------------------------
    for pos, n in nodes.items():
        if n["block"] != "dispenser":
            continue
        slot_pos = _facing_target(pos, n.get("props", {}))
        if slot_pos is None:
            continue
        # Check what interacts with slot_pos: hoppers pushing in, hopper below pulling out, piston breaking, comparator reading
        feed_hoppers: list[Coord] = []
        pull_hoppers: list[Coord] = []
        break_pistons: list[Coord] = []
        read_comps: list[Coord] = []
        sx, sy, sz = slot_pos

        for dx, dy, dz in CARDINAL_6:
            nb = (sx + dx, sy + dy, sz + dz)
            if nb not in nodes:
                continue
            nb_n = nodes[nb]
            blk = nb_n["block"]
            if blk == "hopper":
                tgt = _facing_target(nb, nb_n.get("props", {}))
                if tgt == slot_pos:
                    feed_hoppers.append(nb)
                if nb == (sx, sy - 1, sz):
                    pull_hoppers.append(nb)
            elif blk in PISTON_BLOCKS:
                if _facing_target(nb, nb_n.get("props", {})) == slot_pos:
                    break_pistons.append(nb)
            elif blk == "comparator":
                # Comparator reads the block BEHIND its facing direction
                f = nb_n.get("props", {}).get("facing")
                if f in DIR_OFFSETS:
                    fx, fy, fz = DIR_OFFSETS[f]
                    if (nb[0] + fx, nb[1] + fy, nb[2] + fz) == slot_pos or (nb[0] - fx, nb[1] - fy, nb[2] - fz) == slot_pos:
                        read_comps.append(nb)

        has_shulker = slot_pos in nodes and _is_shulker(nodes[slot_pos]["block"])
        disp_items = n.get("item_types", [])
        disp_holds_shulker = any(_is_shulker(it) for it in disp_items)

        if not (has_shulker or disp_holds_shulker or (break_pistons and (feed_hoppers or pull_hoppers))):
            continue

        # Collect the cell's core nodes + 1-hop attached trigger logic
        cnodes = {pos, *feed_hoppers, *pull_hoppers, *break_pistons, *read_comps}
        if slot_pos in nodes:
            cnodes.add(slot_pos)
        for seed in list(cnodes):
            for nb in undir_adj.get(seed, ()):
                if nb in nodes and nodes[nb]["block"] in ("observer", "redstone_wire", "repeater", "redstone_wall_torch", "redstone_torch", "note_block"):
                    cnodes.add(nb)

        if pull_hoppers and not feed_hoppers:
            register("ShulkerBoxUnloader", cnodes, {
                "dispenser": list(pos),
                "box_slot": list(slot_pos),
                "speed": f"{len(pull_hoppers)}x",
            })
        elif feed_hoppers:
            register("ShulkerBoxLoader", cnodes, {
                "dispenser": list(pos),
                "box_slot": list(slot_pos),
                "speed": f"{len(feed_hoppers)}x",
                "has_piston_breaker": bool(break_pistons),
            })

    # ------------------------------------------------------------------
    # 3. FilterSlice (comparator reading hopper -> locking circuit -> downstream hopper/storage)
    # ------------------------------------------------------------------
    for hpos, comps in out_by_type["SIGNAL_READ"].items():
        if hpos not in nodes or nodes[hpos]["block"] != "hopper":
            continue
        cpos = comps[0]
        # BFS up to 4 hops along SIGNAL_PROP / HOPPER_LOCK from comparator to capture the slice circuit
        cnodes: set[Coord] = {hpos, cpos}
        q: deque[tuple[Coord, int]] = deque([(cpos, 0)])
        seen_f: set[Coord] = {hpos, cpos}
        locked_hoppers: list[Coord] = []
        wire_count = 0
        while q:
            u, depth = q.popleft()
            if depth >= 4:
                continue
            for et in ("SIGNAL_PROP", "HOPPER_LOCK"):
                for v in out_by_type[et].get(u, ()):
                    if v in seen_f or v not in nodes:
                        continue
                    vblk = nodes[v]["block"]
                    if et == "HOPPER_LOCK" and vblk == "hopper":
                        locked_hoppers.append(v)
                        cnodes.add(v)
                        seen_f.add(v)
                    elif vblk in ("redstone_wire", "repeater", "redstone_wall_torch", "redstone_torch", "target", "redstone_block"):
                        if vblk == "redstone_wire":
                            wire_count += 1
                        cnodes.add(v)
                        seen_f.add(v)
                        q.append((v, depth + 1))

        # Check downstream storage containers
        ds_containers = 0
        ds_seen: set[Coord] = {hpos}
        dq: deque[Coord] = deque([hpos])
        while dq:
            u = dq.popleft()
            for et in ("ITEM_PUSH", "ITEM_PULL"):
                for v in out_by_type[et].get(u, ()):
                    if v in ds_seen or v not in nodes:
                        continue
                    ds_seen.add(v)
                    blk = nodes[v]["block"]
                    if blk in STORAGE_BLOCKS or _is_shulker(blk):
                        ds_containers += 1
                    elif blk == "hopper":
                        cnodes.add(v)
                    dq.append(v)

        ss = int(nodes[hpos].get("signal_out", 0))
        items = nodes[hpos].get("item_types", [])
        variant = "SS3_OverflowProof" if ss == 2 else ("SS2_Compact" if ss == 1 else ("Active_Or_Full" if ss >= 3 else "Empty"))
        register("FilterSlice", cnodes, {
            "hopper": list(hpos),
            "comparator": list(cpos),
            "variant": variant,
            "idle_ss": ss,
            "items": items[:3],
            "downstream_containers": ds_containers,
            "locks_hopper": bool(locked_hoppers),
        })

    # ------------------------------------------------------------------
    # 4. AutoCrafterCell
    # ------------------------------------------------------------------
    for pos, n in nodes.items():
        if n["block"] != "crafter":
            continue
        cnodes = {pos}
        for nb in undir_adj.get(pos, ()):
            if nb in nodes:
                cnodes.add(nb)
        register("AutoCrafterCell", cnodes, {"crafter": list(pos)})

    # ------------------------------------------------------------------
    # 5. DropperElevator / DropperLine
    # ------------------------------------------------------------------
    dropper_nodes = {p for p, n in nodes.items() if n["block"] == "dropper"}
    if dropper_nodes:
        d_adj: dict[Coord, set[Coord]] = defaultdict(set)
        for u in dropper_nodes:
            for v in out_by_type["ITEM_PUSH"].get(u, ()):
                if v in dropper_nodes:
                    d_adj[u].add(v)
                    d_adj[v].add(u)
            for nb in spatial_adj.get(u, ()):
                if nb in dropper_nodes:
                    d_adj[u].add(nb)
                    d_adj[nb].add(u)
        for comp in _connected_components(dropper_nodes, d_adj):
            if len(comp) < 2:
                continue
            bb = _bbox(comp)
            dy = bb[4] - bb[1] + 1
            # Attach directly coupled clocking observers/comparators/wires/torches
            cnodes = set(comp)
            for u in list(comp):
                for nb in undir_adj.get(u, ()):
                    if nb in nodes and nodes[nb]["block"] in ("observer", "comparator", "repeater", "redstone_wire", "redstone_torch", "redstone_wall_torch", "note_block"):
                        cnodes.add(nb)
            kind = "DropperElevator" if dy >= 3 else "DropperLine"
            register(kind, cnodes, {"droppers": len(comp), "height": dy})

    # ------------------------------------------------------------------
    # 6. StorageBank (chests, barrels, shulkers + feeding/locking hoppers)
    # ------------------------------------------------------------------
    storage_nodes = {p for p, n in nodes.items() if n["block"] in STORAGE_BLOCKS or _is_shulker(n["block"])}
    if storage_nodes:
        # Include hoppers directly pushing into or pulling from storage containers
        bank_nodes = set(storage_nodes)
        s_adj: dict[Coord, set[Coord]] = defaultdict(set)
        for u in storage_nodes:
            for et in ("ITEM_PUSH", "ITEM_PULL"):
                for v in in_by_type[et].get(u, []) + out_by_type[et].get(u, []):
                    if v in nodes and (nodes[v]["block"] == "hopper" or v in storage_nodes):
                        bank_nodes.add(v)
                        s_adj[u].add(v)
                        s_adj[v].add(u)
        for u in bank_nodes:
            for nb in spatial_adj.get(u, ()):
                if nb in bank_nodes:
                    s_adj[u].add(nb)
                    s_adj[nb].add(u)
            # Also bridge 2-block-spaced parallel slices (1wABt halls separated by 1 air aisle)
            x, y, z = u
            for dx, dz in ((2, 0), (-2, 0), (0, 2), (0, -2)):
                nb2 = (x + dx, y, z + dz)
                if nb2 in bank_nodes:
                    s_adj[u].add(nb2)
                    s_adj[nb2].add(u)

        for comp in _connected_components(bank_nodes, s_adj):
            c_cnt = sum(1 for c in comp if nodes[c]["block"] in STORAGE_BLOCKS or _is_shulker(nodes[c]["block"]))
            h_cnt = sum(1 for c in comp if nodes[c]["block"] == "hopper")
            if c_cnt == 0:
                continue
            bb = _bbox(comp)
            span_x, span_y, span_z = bb[3] - bb[0] + 1, bb[4] - bb[1] + 1, bb[5] - bb[2] + 1
            register("StorageBank", comp, {
                "containers": c_cnt,
                "hoppers": h_cnt,
                "est_slots": c_cnt * 27,
                "span": [span_x, span_y, span_z],
            })

    # ------------------------------------------------------------------
    # 7. WaterStreamBus & MinecartRailBus
    # ------------------------------------------------------------------
    water_nodes = {p for p, n in nodes.items() if n["block"] in WATER_TRANSPORT_BLOCKS}
    if water_nodes:
        for comp in _connected_components(water_nodes, spatial_adj):
            if len(comp) >= 2:
                register("WaterStreamBus", comp, {"blocks": len(comp)})

    rail_nodes = {p for p, n in nodes.items() if n["block"] in RAIL_BLOCKS}
    if rail_nodes:
        for comp in _connected_components(rail_nodes, spatial_adj):
            if len(comp) >= 2:
                register("MinecartRailBus", comp, {"rails": len(comp)})

    # ------------------------------------------------------------------
    # 8. PistonMechanism (pistons + directly coupled observers/redstone_blocks/slime/honey)
    # ------------------------------------------------------------------
    piston_nodes = {p for p, n in nodes.items() if n["block"] in PISTON_BLOCKS}
    if piston_nodes:
        pm_nodes = set(piston_nodes)
        pm_adj: dict[Coord, set[Coord]] = defaultdict(set)
        for u in piston_nodes:
            for nb in undir_adj.get(u, set()) | spatial_adj.get(u, set()):
                if nb in nodes and nodes[nb]["block"] in ("piston", "sticky_piston", "observer", "redstone_block", "redstone_wire", "repeater", "note_block"):
                    pm_nodes.add(nb)
                    pm_adj[u].add(nb)
                    pm_adj[nb].add(u)
        for comp in _connected_components(pm_nodes, pm_adj):
            n_p = sum(1 for c in comp if nodes[c]["block"] in PISTON_BLOCKS)
            register("PistonMechanism", comp, {"pistons": n_p})

    # ------------------------------------------------------------------
    # 9. ObserverRelay / SignalDistribution (remaining observer/noteblock/repeater/comparator chains)
    # ------------------------------------------------------------------
    unclaimed_obs_logic = {
        p for p, n in nodes.items()
        if p not in claimed and n["block"] in ("observer", "note_block", "comparator", "repeater", "redstone_block")
    }
    if unclaimed_obs_logic:
        # Claim observer/noteblock/comparator/repeater chains of length >= 2 that connect directly
        ol_adj: dict[Coord, set[Coord]] = defaultdict(set)
        for u in unclaimed_obs_logic:
            for nb in undir_adj.get(u, set()) | spatial_adj.get(u, set()):
                if nb in unclaimed_obs_logic:
                    ol_adj[u].add(nb)
                    ol_adj[nb].add(u)
        for comp in _connected_components(unclaimed_obs_logic, ol_adj):
            if len(comp) >= 2:
                # Include directly coupled wires/torches bridging this chain
                ext = set(comp)
                for u in list(comp):
                    for nb in undir_adj.get(u, ()):
                        if nb not in claimed and nb in nodes and nodes[nb]["block"] in ("redstone_wire", "redstone_torch", "redstone_wall_torch"):
                            ext.add(nb)
                register("SignalLogicCluster", ext, {"size": len(ext)})

    # ------------------------------------------------------------------
    # 10. Inter-subsystem contracts (edges bridging two distinct subsystem kinds)
    # ------------------------------------------------------------------
    node_to_kind: dict[Coord, str] = {}
    for cell in cells:
        for p in cell.nodes:
            node_to_kind.setdefault(p, cell.kind)

    contract_counts: Counter[tuple[str, str, str]] = Counter()
    for e in edges:
        ks = node_to_kind.get(tuple(e["src"]))
        kd = node_to_kind.get(tuple(e["dst"]))
        if ks and kd and ks != kd:
            contract_counts[(ks, kd, e["type"])] += 1

    contracts = [
        {"src": ks, "dst": kd, "channel": et, "edge_count": cnt}
        for (ks, kd, et), cnt in contract_counts.most_common(25)
    ]

    # Group cells by kind into clean subsystem summaries
    by_kind: dict[str, list[OntologyCell]] = defaultdict(list)
    for cell in cells:
        by_kind[cell.kind].append(cell)

    subsystems: list[dict[str, Any]] = []
    for kind, clist in sorted(by_kind.items(), key=lambda kv: -sum(len(c.nodes) for c in kv[1])):
        all_n: set[Coord] = set()
        for c in clist:
            all_n.update(c.nodes)
        sub_entry: dict[str, Any] = {
            "kind": kind,
            "instance_count": len(clist),
            "node_count": len(all_n),
            "bbox": _bbox(all_n),
        }
        if kind in ("EncodedBinaryBus", "RepeaterLockRail"):
            sub_entry["total_lock_edges"] = sum(c.props.get("lock_edges", 0) for c in clist)
            sub_entry["axes"] = sorted({c.props.get("axis", "?") for c in clist})
        elif kind == "FilterSlice":
            sub_entry["variants"] = dict(Counter(c.props.get("variant", "?") for c in clist))
        elif kind in ("ShulkerBoxLoader", "ShulkerBoxUnloader"):
            sub_entry["speeds"] = dict(Counter(c.props.get("speed", "?") for c in clist))
        elif kind == "StorageBank":
            sub_entry["total_containers"] = sum(c.props.get("containers", 0) for c in clist)
            sub_entry["est_slots"] = sum(c.props.get("est_slots", 0) for c in clist)
        subsystems.append(sub_entry)

    # Honest coverage metrics
    unexplained = [p for p in nodes if p not in claimed]
    unexplained_hist = Counter(nodes[p]["block"] for p in unexplained)
    total_fn = len(nodes)
    explained_fn = len(claimed)
    cov_ratio = round(explained_fn / total_fn, 4) if total_fn else 1.0

    # Archetype prediction strictly from lifted Level-2 subsystems (zero filename peeking)
    n_enc_locks = sum(c.props.get("lock_edges", 0) for c in by_kind.get("EncodedBinaryBus", ()))
    n_filters = len(by_kind.get("FilterSlice", ()))
    n_loaders = len(by_kind.get("ShulkerBoxLoader", ()))
    n_unloaders = len(by_kind.get("ShulkerBoxUnloader", ()))
    n_crafters = len(by_kind.get("AutoCrafterCell", ()))
    n_droppers = sum(c.props.get("droppers", 0) for c in by_kind.get("DropperElevator", ()) + by_kind.get("DropperLine", ()))
    n_containers = sum(c.props.get("containers", 0) for c in by_kind.get("StorageBank", ()))
    n_water = sum(c.props.get("blocks", 0) for c in by_kind.get("WaterStreamBus", ()))
    n_rails = sum(c.props.get("rails", 0) for c in by_kind.get("MinecartRailBus", ()))
    n_pistons = sum(c.props.get("pistons", 0) for c in by_kind.get("PistonMechanism", ()))
    farm_blocks = sum(1 for bs in vol.blocks.values() if bs.name in FARM_INDICATOR_BLOCKS)

    if farm_blocks >= 8 and n_pistons >= 4 and n_filters <= 2:
        archetype = "crop_or_resource_farm"
    elif n_enc_locks >= 100 and n_containers >= 40:
        archetype = "encoded_storage_system"
    elif n_crafters >= 1:
        archetype = "autocrafting_system"
    elif n_containers >= 60 and (n_filters >= 4 or n_loaders >= 2):
        archetype = "bulk_or_chest_hall"
    elif n_loaders >= 1 and n_filters >= 1 and n_unloaders == 0:
        archetype = "filtered_box_loader"
    elif n_unloaders >= 1 and n_unloaders >= n_loaders:
        archetype = "box_unloader"
    elif n_loaders >= 1:
        archetype = "box_loader"
    elif n_filters >= 1:
        archetype = "item_sorter_or_mis"
    elif n_droppers >= 4 and n_containers < 12:
        archetype = "dropper_transport"
    elif n_water >= 8 and n_containers < 12:
        archetype = "water_transport"
    elif n_rails >= 6 and n_containers < 12:
        archetype = "cart_tech"
    elif g.motifs.get("feedback_logic_loops", 0) >= 1 or by_kind.get("RepeaterLockLatch"):
        archetype = "clock_or_logic_circuit"
    else:
        archetype = "general_redstone_module"

    return {
        "game": "minecraft",
        "name": vol.name,
        "mc_data_version": vol.mc_data_version,
        "size": list(vol.size),
        "archetype": archetype,
        "coverage": {
            "total_functional_nodes": total_fn,
            "explained_functional_nodes": explained_fn,
            "unexplained_functional_nodes": len(unexplained),
            "coverage_ratio": cov_ratio,
            "unexplained_top_blocks": dict(unexplained_hist.most_common(10)),
        },
        "subsystems": subsystems,
        "contracts": contracts,
        "drc": g.drc,
    }
