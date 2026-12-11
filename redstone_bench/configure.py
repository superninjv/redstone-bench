"""Out-of-game filter hopper & storage slice configurator for .litematic schematics.

Detects comparator-monitored filter hoppers and their downstream container columns,
computes exact overflow-proof vanilla item counts for 64-stack and 16-stack items
(rejecting non-stackables in standard filters), and writes configured TileEntities
directly back into a Litematica-valid .litematic file.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from .graph import _item_max_stack, extract_circuit_graph
from .litematic import load_litematic
from .nbt import TAG_BYTE, TAG_COMPOUND, TAG_END, TAG_INT, TAG_LIST, TAG_STRING
from .nbt_typed import Tag, read_typed_nbt, write_typed_nbt
from .volume import Coord

# DataVersion 3837 = MC 1.20.5 (switched ItemStack NBT from Count:byte/tag to count:int/components)
MC_1_20_5_DATA_VERSION = 3837
# DataVersion 4325 = MC 1.21.5 (minecraft:custom_name switched from JSON string to NBT text compound)
MC_1_21_5_DATA_VERSION = 4325


@dataclass
class FilterSlice:
    pos: Coord
    comparator_pos: Coord
    downstream_containers: int
    existing_items: list[str]
    existing_ss: int


def detect_filter_slices(path: str) -> tuple[list[FilterSlice], dict[str, Any]]:
    """Find all comparator-read hoppers in a .litematic and trace their downstream chests."""
    vol = load_litematic(path)
    g = extract_circuit_graph(vol)

    # Map container -> downstream containers along ITEM_PUSH / ITEM_PULL
    flow_adj: dict[Coord, list[Coord]] = defaultdict(list)
    hopper_comparators: dict[Coord, Coord] = {}
    for e in g.edges:
        src = tuple(e["src"])
        dst = tuple(e["dst"])
        if e["type"] in ("ITEM_PUSH", "ITEM_PULL"):
            flow_adj[src].append(dst)
        elif e["type"] == "SIGNAL_READ":
            if src in g.nodes and g.nodes[src]["block"] == "hopper":
                hopper_comparators[src] = dst

    slices: list[FilterSlice] = []
    for hpos, cpos in hopper_comparators.items():
        # BFS downstream from the filter hopper to count connected chests/barrels/shulkers
        seen: set[Coord] = {hpos}
        q: deque[Coord] = deque([hpos])
        storage_cnt = 0
        while q:
            u = q.popleft()
            for v in flow_adj.get(u, ()):
                if v in seen:
                    continue
                seen.add(v)
                if v in g.nodes and g.nodes[v]["block"] in ("chest", "trapped_chest", "barrel") or (
                    v in g.nodes and g.nodes[v]["block"].endswith("shulker_box")
                ):
                    storage_cnt += 1
                q.append(v)

        node = g.nodes[hpos]
        slices.append(
            FilterSlice(
                pos=hpos,
                comparator_pos=cpos,
                downstream_containers=storage_cnt,
                existing_items=node.get("item_types", []),
                existing_ss=int(node.get("signal_out", 0)),
            )
        )

    # Sort spatially along the hall's widest horizontal axis, then Y descending (top row first)
    if slices:
        xs = [s.pos[0] for s in slices]
        zs = [s.pos[2] for s in slices]
        span_x = max(xs) - min(xs)
        span_z = max(zs) - min(zs)
        if span_x >= span_z:
            slices.sort(key=lambda s: (s.pos[0], s.pos[2], -s.pos[1]))
        else:
            slices.sort(key=lambda s: (s.pos[2], s.pos[0], -s.pos[1]))

    return slices, {
        "name": vol.name,
        "mc_data_version": vol.mc_data_version,
        "size": list(vol.size),
    }


def _hopper_ss(slot0_count: int, max_stack: int, filler_total: int, filler_max_stack: int = 64) -> int:
    fill = (slot0_count / max_stack) + (filler_total / filler_max_stack)
    if fill <= 0.0:
        return 0
    return min(15, 1 + int(math.floor(14.0 * fill / 5.0)))


def compute_filter_plan(
    item_id: str,
    target_idle_ss: int = 2,
    filler_item: str = "minecraft:stick",
) -> dict[str, Any]:
    """Compute exact vanilla slot counts for a 5-slot ImpulseSV/SS2 or SS3 filter hopper.

    Validates overflow safety: verifies idle SS == target_idle_ss, idle+1 triggers target_idle_ss+1,
    and full slot 0 NEVER reaches target_idle_ss+2 (which would bleed power into adjacent slices).
    """
    norm_id = item_id if ":" in item_id else f"minecraft:{item_id}"
    max_stack = _item_max_stack(norm_id)
    if max_stack == 1:
        raise ValueError(
            f"Item '{norm_id}' is non-stackable (max stack 1) and cannot be sorted in a standard SS{target_idle_ss} hopper filter."
        )

    filler_norm = filler_item if ":" in filler_item else f"minecraft:{filler_item}"
    filler_max = _item_max_stack(filler_norm)
    if filler_max != 64:
        raise ValueError(f"Filler item '{filler_norm}' must stack to 64 (got {filler_max}).")

    # Support SS2-trigger (idle SS1: 18+4x1 / 4+4x1), ImpulseSV SS3-trigger (idle SS2: 41+4x1 / 10+4x1),
    # and higher-threshold SS4-trigger (idle SS3). Find the highest slot0 count keeping idle_ss == target_idle_ss
    # so that +1 item immediately crosses to target_idle_ss + 1.
    if target_idle_ss in (1, 2, 3):
        filler_counts = [1, 1, 1, 1]
    else:
        raise ValueError(f"Unsupported target_idle_ss={target_idle_ss} (use 1, 2, or 3)")

    filler_total = sum(filler_counts)
    best_slot0 = None
    for c in range(1, max_stack):
        ss_idle = _hopper_ss(c, max_stack, filler_total, filler_max)
        ss_trig = _hopper_ss(c + 1, max_stack, filler_total, filler_max)
        if ss_idle == target_idle_ss and ss_trig == target_idle_ss + 1:
            best_slot0 = c
            break

    # If 4x1 filler isn't enough for SS3 (or 16-stack SS3), raise filler_counts evenly
    if best_slot0 is None:
        for f_each in range(1, 65):
            ft = f_each * 4
            for c in range(1, max_stack):
                if (
                    _hopper_ss(c, max_stack, ft, filler_max) == target_idle_ss
                    and _hopper_ss(c + 1, max_stack, ft, filler_max) == target_idle_ss + 1
                ):
                    filler_counts = [f_each] * 4
                    filler_total = ft
                    best_slot0 = c
                    break
            if best_slot0 is not None:
                break

    if best_slot0 is None:
        raise ValueError(f"Could not solve valid SS{target_idle_ss} filter counts for {norm_id}")

    ss_idle = _hopper_ss(best_slot0, max_stack, filler_total, filler_max)
    ss_trig = _hopper_ss(best_slot0 + 1, max_stack, filler_total, filler_max)
    ss_full = _hopper_ss(max_stack, max_stack, filler_total, filler_max)
    overflow_proof = ss_full <= target_idle_ss + 1

    return {
        "item": norm_id,
        "max_stack": max_stack,
        "slot0_count": best_slot0,
        "filler_item": filler_norm,
        "filler_counts": filler_counts,
        "ss_idle": ss_idle,
        "ss_trigger": ss_trig,
        "ss_full": ss_full,
        "overflow_proof": overflow_proof,
    }


def _detect_item_schema(root: Tag, dv: int) -> str:
    """Detect whether existing TileEntities use 'legacy', 'components_json' (1.20.5-1.21.4), or 'components_nbt' (1.21.5+)."""
    regions_tag = root.value.get("Regions")
    if regions_tag and regions_tag.tag_type == TAG_COMPOUND:
        for reg_tag in regions_tag.value.values():
            te_list = reg_tag.value.get("TileEntities")
            if not te_list or te_list.tag_type != TAG_LIST:
                continue
            for te_tag in te_list.value:
                items_tag = te_tag.value.get("Items")
                if not items_tag or items_tag.tag_type != TAG_LIST:
                    continue
                for it_tag in items_tag.value:
                    if it_tag.tag_type != TAG_COMPOUND:
                        continue
                    fields = it_tag.value
                    if "components" in fields:
                        comp = fields["components"].value
                        cn = comp.get("minecraft:custom_name")
                        if cn is not None:
                            return "components_nbt" if cn.tag_type == TAG_COMPOUND else "components_json"
                        return "components_nbt" if dv >= MC_1_21_5_DATA_VERSION else "components_json"
                    if "count" in fields:
                        return "components_nbt" if dv >= MC_1_21_5_DATA_VERSION else "components_json"
                    if "Count" in fields:
                        return "legacy"
    if dv >= MC_1_21_5_DATA_VERSION:
        return "components_nbt"
    if dv >= MC_1_20_5_DATA_VERSION:
        return "components_json"
    return "legacy"


def _make_item_tag(
    slot: int, item_id: str, count: int, schema: str, custom_name: str | None = None
) -> Tag:
    fields: dict[str, Tag] = {
        "Slot": Tag(TAG_BYTE, slot),
        "id": Tag(TAG_STRING, item_id),
    }
    if schema in ("components_json", "components_nbt"):
        fields["count"] = Tag(TAG_INT, count)
        if custom_name:
            if schema == "components_nbt":
                name_tag = Tag(
                    TAG_COMPOUND,
                    {
                        "text": Tag(TAG_STRING, custom_name),
                        "italic": Tag(TAG_BYTE, 0),
                    },
                )
            else:
                name_tag = Tag(TAG_STRING, json.dumps(custom_name))
            fields["components"] = Tag(
                TAG_COMPOUND,
                {"minecraft:custom_name": name_tag},
            )
    else:
        fields["Count"] = Tag(TAG_BYTE, count)
        if custom_name:
            fields["tag"] = Tag(
                TAG_COMPOUND,
                {
                    "display": Tag(
                        TAG_COMPOUND,
                        {"Name": Tag(TAG_STRING, json.dumps({"text": custom_name}))},
                    )
                },
            )
    return Tag(TAG_COMPOUND, fields)


def load_item_list(path: str) -> list[str]:
    """Load an ordered list of Minecraft item IDs from a plain-text or JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return []
    if path.endswith(".json") or raw.startswith("[") or raw.startswith("{"):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = parsed.get("items", [])
        if not isinstance(parsed, list):
            raise ValueError("JSON item list must be a list of strings or {'items': [...]}")
        return [str(x).strip() for x in parsed if str(x).strip()]
    out: list[str] = []
    for line in raw.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def configure_litematic_filters(
    in_path: str,
    out_path: str,
    items: list[str],
    target_idle_ss: int = 2,
    filler_item: str = "minecraft:stick",
    filler_name: str = "rb_filter_filler",
) -> dict[str, Any]:
    """Apply an ordered list of item IDs to detected filter hoppers and write a new .litematic."""
    slices, meta = detect_filter_slices(in_path)
    if not slices:
        raise ValueError(f"No comparator-monitored filter hoppers found in {in_path}")

    root_name, root = read_typed_nbt(in_path)
    dv_tag = root.value.get("MinecraftDataVersion")
    dv = int(dv_tag.value) if dv_tag else 3953
    schema = _detect_item_schema(root, dv)

    # Validate & precompute plans for all requested items before mutating anything
    assignments: list[dict[str, Any]] = []
    pos_to_plan: dict[Coord, dict[str, Any]] = {}
    for idx, sl in enumerate(slices):
        if idx >= len(items):
            break
        plan = compute_filter_plan(items[idx], target_idle_ss=target_idle_ss, filler_item=filler_item)
        pos_to_plan[sl.pos] = plan
        assignments.append({
            "slice_index": idx,
            "pos": list(sl.pos),
            "downstream_containers": sl.downstream_containers,
            **plan,
        })

    # Update matching TileEntities in each region (respecting Litematica's min_x/min_y/min_z frame).
    # Also synthesize a hopper TileEntity if a detected filter hopper was empty and omitted from TileEntities.
    regions_tag = root.value.get("Regions")
    configured_coords: set[Coord] = set()
    created_tes = 0
    if regions_tag and regions_tag.tag_type == TAG_COMPOUND:
        for reg_tag in regions_tag.value.values():
            reg = reg_tag.value
            pos = reg["Position"].value
            sz = reg["Size"].value
            px, py, pz = int(pos["x"].value), int(pos["y"].value), int(pos["z"].value)
            sx, sy, sz_i = int(sz["x"].value), int(sz["y"].value), int(sz["z"].value)
            min_x = px + sx + 1 if sx < 0 else px
            min_y = py + sy + 1 if sy < 0 else py
            min_z = pz + sz_i + 1 if sz_i < 0 else pz
            max_x = min_x + abs(sx) - 1
            max_y = min_y + abs(sy) - 1
            max_z = min_z + abs(sz_i) - 1

            te_list_tag = reg.get("TileEntities")
            if te_list_tag is None or te_list_tag.tag_type != TAG_LIST:
                te_list_tag = Tag(TAG_LIST, [], elem_type=TAG_COMPOUND)
                reg["TileEntities"] = te_list_tag

            existing_by_pos: dict[Coord, Tag] = {}
            for te_tag in te_list_tag.value:
                te = te_tag.value
                wpos = (min_x + int(te["x"].value), min_y + int(te["y"].value), min_z + int(te["z"].value))
                existing_by_pos[wpos] = te_tag

            for wpos, plan in pos_to_plan.items():
                if wpos in configured_coords:
                    continue
                if not (min_x <= wpos[0] <= max_x and min_y <= wpos[1] <= max_y and min_z <= wpos[2] <= max_z):
                    continue
                item_tags = [
                    _make_item_tag(0, plan["item"], plan["slot0_count"], schema),
                    *[
                        _make_item_tag(slot_i, plan["filler_item"], cnt, schema, custom_name=filler_name)
                        for slot_i, cnt in enumerate(plan["filler_counts"], start=1)
                    ],
                ]
                items_list = Tag(TAG_LIST, item_tags, elem_type=TAG_COMPOUND)
                if wpos in existing_by_pos:
                    existing_by_pos[wpos].value["Items"] = items_list
                    configured_coords.add(wpos)
                else:
                    # Empty schematics sometimes omit TileEntities for empty hoppers; fix TAG_END elem_type if list was empty
                    if te_list_tag.elem_type == TAG_END:
                        te_list_tag.elem_type = TAG_COMPOUND
                    te_list_tag.value.append(
                        Tag(
                            TAG_COMPOUND,
                            {
                                "x": Tag(TAG_INT, wpos[0] - min_x),
                                "y": Tag(TAG_INT, wpos[1] - min_y),
                                "z": Tag(TAG_INT, wpos[2] - min_z),
                                "id": Tag(TAG_STRING, "minecraft:hopper"),
                                "TransferCooldown": Tag(TAG_INT, -1),
                                "Items": items_list,
                            },
                        )
                    )
                    configured_coords.add(wpos)
                    created_tes += 1

    write_typed_nbt(out_path, root_name, root, compress=True)
    return {
        "in_path": in_path,
        "out_path": out_path,
        "mc_data_version": dv,
        "item_schema": schema,
        "slices_detected": len(slices),
        "slices_configured": len(configured_coords),
        "tile_entities_created": created_tes,
        "overflow_warnings": [a for a in assignments if not a["overflow_proof"]],
        "assignments": assignments,
    }
