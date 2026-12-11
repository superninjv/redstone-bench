"""Lossless .litematic writer, surgical block-level patcher, and 3D spatial window viewer.

Enables RL agents and MCP tools to:
  1. Inspect a local 3D block neighborhood around any coordinate (seeing exact blocks,
     properties, repeater delays, comparator modes, torches, and container contents).
  2. Surgically edit blocks in an existing .litematic while preserving all untouched NBT.
  3. Export a brand-new Volume (e.g. a farm built from scratch in a bounding box) to a
     Litematica-valid .litematic file.
"""

from __future__ import annotations

import math
import time
from typing import Any

from .litematic import _unpack_litematica_states
from .nbt import (
    TAG_BYTE,
    TAG_COMPOUND,
    TAG_DOUBLE,
    TAG_END,
    TAG_INT,
    TAG_LIST,
    TAG_LONG,
    TAG_LONG_ARRAY,
    TAG_STRING,
)
from .nbt_typed import Tag, read_typed_nbt, write_typed_nbt
from .volume import BlockState, Coord, Volume

# MC 26.3 DataVersion (used when creating brand-new schematics from scratch)
DEFAULT_MC_DATA_VERSION = 4671
LITEMATICA_VERSION = 6
LITEMATICA_SUBVERSION = 1

_U64_MASK = (1 << 64) - 1
_I64_SIGN = 1 << 63


def _to_signed_i64(u: int) -> int:
    u &= _U64_MASK
    return u - (1 << 64) if (u & _I64_SIGN) else u


def _to_unsigned_u64(s: int) -> int:
    return s & _U64_MASK


def _pack_litematica_states(indices: list[int], bits_per_entry: int) -> list[int]:
    """Encode palette indices into Litematica's continuous cross-long 64-bit bitstream."""
    total_bits = len(indices) * bits_per_entry
    n_longs = (total_bits + 63) // 64
    longs = [0] * n_longs
    mask = (1 << bits_per_entry) - 1
    bit_cursor = 0
    for val in indices:
        v = val & mask
        long_idx = bit_cursor >> 6
        bit_off = bit_cursor & 63
        bit_cursor += bits_per_entry
        longs[long_idx] |= (v << bit_off) & _U64_MASK
        if bit_off + bits_per_entry > 64:
            spill_bits = 64 - bit_off
            longs[long_idx + 1] |= (v >> spill_bits) & _U64_MASK
    return [_to_signed_i64(u) for u in longs]


def _make_palette_tag(name: str, props: dict[str, str] | None = None) -> Tag:
    full_name = name if ":" in name else f"minecraft:{name}"
    fields: dict[str, Tag] = {"Name": Tag(TAG_STRING, full_name)}
    if props:
        fields["Properties"] = Tag(
            TAG_COMPOUND,
            {str(k): Tag(TAG_STRING, str(v)) for k, v in sorted(props.items())},
        )
    return Tag(TAG_COMPOUND, fields)


def _palette_tag_key(tag: Tag) -> tuple[str, tuple[tuple[str, str], ...]]:
    d = tag.value
    name = str(d["Name"].value)
    if ":" not in name:
        name = f"minecraft:{name}"
    props_tag = d.get("Properties")
    if props_tag and props_tag.tag_type == TAG_COMPOUND:
        props = tuple(sorted((str(k), str(v.value)) for k, v in props_tag.value.items()))
    else:
        props = ()
    return (name, props)


def _python_to_nbt_tag(val: Any) -> Tag:
    """Convert a plain Python dict/list/scalar (from Volume TileEntity) to a typed NBT Tag."""
    if isinstance(val, bool):
        return Tag(TAG_BYTE, 1 if val else 0)
    if isinstance(val, int):
        return Tag(TAG_INT, val)
    if isinstance(val, float):
        return Tag(TAG_DOUBLE, val)
    if isinstance(val, str):
        return Tag(TAG_STRING, val)
    if isinstance(val, dict):
        out: dict[str, Tag] = {}
        for k, v in val.items():
            if k == "Slot" and isinstance(v, int):
                out[k] = Tag(TAG_BYTE, v)
            elif k == "italic" and isinstance(v, (bool, int)):
                out[k] = Tag(TAG_BYTE, 1 if v else 0)
            else:
                out[k] = _python_to_nbt_tag(v)
        return Tag(TAG_COMPOUND, out)
    if isinstance(val, list):
        if not val:
            return Tag(TAG_LIST, [], elem_type=TAG_END)
        elems = [_python_to_nbt_tag(x) for x in val]
        return Tag(TAG_LIST, elems, elem_type=elems[0].tag_type)
    return Tag(TAG_STRING, str(val))


def write_volume_to_litematic(
    vol: Volume,
    out_path: str,
    mc_data_version: int | None = None,
) -> None:
    """Serialize any Volume to a clean, Litematica-valid v6 .litematic file."""
    dv = mc_data_version or vol.mc_data_version or DEFAULT_MC_DATA_VERSION
    if vol.blocks:
        xs = [c[0] for c in vol.blocks]
        ys = [c[1] for c in vol.blocks]
        zs = [c[2] for c in vol.blocks]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)
        sx = max(vol.size[0], max_x - min_x + 1)
        sy = max(vol.size[1], max_y - min_y + 1)
        sz = max(vol.size[2], max_z - min_z + 1)
    else:
        min_x = min_y = min_z = 0
        sx, sy, sz = max(1, vol.size[0]), max(1, vol.size[1]), max(1, vol.size[2])

    palette_map: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {("minecraft:air", ()): 0}
    palette_tags: list[Tag] = [_make_palette_tag("minecraft:air")]

    total = sx * sy * sz
    indices = [0] * total
    layer_stride = sx * sz

    for (x, y, z), bs in vol.blocks.items():
        lx, ly, lz = x - min_x, y - min_y, z - min_z
        if not (0 <= lx < sx and 0 <= ly < sy and 0 <= lz < sz):
            continue
        full_name = bs.name if ":" in bs.name else f"minecraft:{bs.name}"
        key = (full_name, bs.props)
        pidx = palette_map.get(key)
        if pidx is None:
            pidx = len(palette_tags)
            palette_map[key] = pidx
            palette_tags.append(_make_palette_tag(full_name, dict(bs.props)))
        indices[ly * layer_stride + lz * sx + lx] = pidx

    bits = max(2, math.ceil(math.log2(len(palette_tags)))) if len(palette_tags) > 1 else 2
    packed_longs = _pack_litematica_states(indices, bits)

    te_tags: list[Tag] = []
    for (x, y, z), te in vol.block_entities.items():
        lx, ly, lz = x - min_x, y - min_y, z - min_z
        if not (0 <= lx < sx and 0 <= ly < sy and 0 <= lz < sz):
            continue
        te_dict = dict(te)
        te_dict["x"] = lx
        te_dict["y"] = ly
        te_dict["z"] = lz
        te_tags.append(_python_to_nbt_tag(te_dict))

    now_ms = int(time.time() * 1000)
    region_tag = Tag(
        TAG_COMPOUND,
        {
            "Position": Tag(TAG_COMPOUND, {"x": Tag(TAG_INT, 0), "y": Tag(TAG_INT, 0), "z": Tag(TAG_INT, 0)}),
            "Size": Tag(TAG_COMPOUND, {"x": Tag(TAG_INT, sx), "y": Tag(TAG_INT, sy), "z": Tag(TAG_INT, sz)}),
            "BlockStatePalette": Tag(TAG_LIST, palette_tags, elem_type=TAG_COMPOUND),
            "BlockStates": Tag(TAG_LONG_ARRAY, packed_longs),
            "TileEntities": Tag(TAG_LIST, te_tags, elem_type=TAG_COMPOUND if te_tags else TAG_END),
            "Entities": Tag(TAG_LIST, [], elem_type=TAG_END),
            "PendingBlockTicks": Tag(TAG_LIST, [], elem_type=TAG_END),
            "PendingFluidTicks": Tag(TAG_LIST, [], elem_type=TAG_END),
        },
    )

    root = Tag(
        TAG_COMPOUND,
        {
            "MinecraftDataVersion": Tag(TAG_INT, dv),
            "Version": Tag(TAG_INT, LITEMATICA_VERSION),
            "SubVersion": Tag(TAG_INT, LITEMATICA_SUBVERSION),
            "Metadata": Tag(
                TAG_COMPOUND,
                {
                    "Name": Tag(TAG_STRING, vol.name or "redstone_bench"),
                    "Author": Tag(TAG_STRING, vol.author or "redstone-bench"),
                    "Description": Tag(TAG_STRING, str(vol.metadata.get("description", ""))),
                    "RegionCount": Tag(TAG_INT, 1),
                    "TotalVolume": Tag(TAG_INT, total),
                    "TotalBlocks": Tag(TAG_INT, len(vol.blocks)),
                    "TimeCreated": Tag(TAG_LONG, now_ms),
                    "TimeModified": Tag(TAG_LONG, now_ms),
                    "EnclosingSize": Tag(
                        TAG_COMPOUND,
                        {"x": Tag(TAG_INT, sx), "y": Tag(TAG_INT, sy), "z": Tag(TAG_INT, sz)},
                    ),
                },
            ),
            "Regions": Tag(TAG_COMPOUND, {"main": region_tag}),
        },
    )
    write_typed_nbt(out_path, "", root, compress=True)


def patch_litematic(
    in_path: str,
    out_path: str,
    set_blocks: list[dict[str, Any]] | None = None,
    remove_blocks: list[Coord] | None = None,
) -> dict[str, Any]:
    """Surgically set or remove blocks in an existing .litematic without disturbing untouched NBT.

    Each entry in set_blocks is:
      {"pos": [x, y, z], "block": "minecraft:redstone_wall_torch", "props": {"facing": "north", "lit": "true"}}
    Coordinates are in the same world-relative schematic frame returned by load_litematic().
    """
    edits_by_pos: dict[Coord, tuple[str, dict[str, str]]] = {}
    for pos in remove_blocks or []:
        edits_by_pos[(int(pos[0]), int(pos[1]), int(pos[2]))] = ("minecraft:air", {})
    for sb in set_blocks or []:
        p = sb["pos"]
        blk = str(sb["block"])
        if ":" not in blk:
            blk = f"minecraft:{blk}"
        props = {str(k): str(v) for k, v in (sb.get("props") or {}).items()}
        edits_by_pos[(int(p[0]), int(p[1]), int(p[2]))] = (blk, props)

    root_name, root = read_typed_nbt(in_path)
    regions_tag = root.value.get("Regions")
    applied = 0
    removed_tes = 0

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
            ax, ay, az = abs(sx), abs(sy), abs(sz_i)
            total = ax * ay * az
            if total == 0:
                continue

            # Filter edits falling inside this region
            local_edits = [
                (wpos[0] - min_x, wpos[1] - min_y, wpos[2] - min_z, blk, props)
                for wpos, (blk, props) in edits_by_pos.items()
                if min_x <= wpos[0] < min_x + ax
                and min_y <= wpos[1] < min_y + ay
                and min_z <= wpos[2] < min_z + az
            ]
            if not local_edits:
                continue

            pal_tag = reg["BlockStatePalette"]
            pal_list: list[Tag] = pal_tag.value
            old_bits = max(2, math.ceil(math.log2(len(pal_list)))) if len(pal_list) > 1 else 2
            raw_longs = [_to_unsigned_u64(v) for v in reg["BlockStates"].value]
            indices = _unpack_litematica_states(raw_longs, total, old_bits)

            pal_index = {_palette_tag_key(t): i for i, t in enumerate(pal_list)}
            layer_stride = ax * az
            edited_local_set: set[Coord] = set()

            for lx, ly, lz, blk, props in local_edits:
                key = (blk, tuple(sorted(props.items())))
                pidx = pal_index.get(key)
                if pidx is None:
                    pidx = len(pal_list)
                    pal_list.append(_make_palette_tag(blk, props))
                    pal_index[key] = pidx
                indices[ly * layer_stride + lz * ax + lx] = pidx
                edited_local_set.add((lx, ly, lz))
                applied += 1

            new_bits = max(2, math.ceil(math.log2(len(pal_list)))) if len(pal_list) > 1 else 2
            reg["BlockStates"] = Tag(TAG_LONG_ARRAY, _pack_litematica_states(indices, new_bits))

            # Drop TileEntities at coordinates overwritten with air or a different block type
            te_list_tag = reg.get("TileEntities")
            if te_list_tag and te_list_tag.tag_type == TAG_LIST:
                kept: list[Tag] = []
                for te_tag in te_list_tag.value:
                    te = te_tag.value
                    lpos = (int(te["x"].value), int(te["y"].value), int(te["z"].value))
                    if lpos in edited_local_set:
                        wpos = (min_x + lpos[0], min_y + lpos[1], min_z + lpos[2])
                        new_blk = edits_by_pos[wpos][0]
                        if new_blk == "minecraft:air":
                            removed_tes += 1
                            continue
                    kept.append(te_tag)
                te_list_tag.value = kept

    write_typed_nbt(out_path, root_name, root, compress=True)
    return {
        "in_path": in_path,
        "out_path": out_path,
        "edits_requested": len(edits_by_pos),
        "edits_applied": applied,
        "tile_entities_removed": removed_tes,
    }


# Short 2-char ASCII symbols for 3D Y-layer cross-section visualization
_ASCII_MAP = {
    "hopper": "HP",
    "chest": "CH",
    "trapped_chest": "TC",
    "barrel": "BR",
    "comparator": "CM",
    "repeater": "RP",
    "redstone_wire": "..",
    "redstone_torch": "RT",
    "redstone_wall_torch": "WT",
    "redstone_block": "RB",
    "piston": "PS",
    "sticky_piston": "SP",
    "observer": "OB",
    "dropper": "DR",
    "dispenser": "DS",
    "water": "~~",
    "mud": "MD",
    "sugar_cane": "SC",
    "bamboo": "BM",
    "packed_ice": "IC",
    "blue_ice": "BI",
    "glass": "GL",
}


def inspect_region_window(vol: Volume, center: Coord, radius: int = 3) -> dict[str, Any]:
    """Return a structured block list + Y-layer ASCII cross-sections around `center` so an LLM can see 3D geometry."""
    cx, cy, cz = center
    blocks_out: list[dict[str, Any]] = []
    ascii_layers: dict[int, list[str]] = {}

    for y in range(cy - radius, cy + radius + 1):
        rows: list[str] = []
        has_any = False
        for z in range(cz - radius, cz + radius + 1):
            cells: list[str] = []
            for x in range(cx - radius, cx + radius + 1):
                bs = vol.blocks.get((x, y, z))
                if bs is None:
                    cells.append("  ")
                    continue
                has_any = True
                sym = _ASCII_MAP.get(bs.name, bs.name[:2].upper())
                cells.append(sym)
                entry: dict[str, Any] = {"pos": [x, y, z], "block": bs.name}
                if bs.props:
                    entry["props"] = dict(bs.props)
                te = vol.block_entities.get((x, y, z))
                if te and te.get("Items"):
                    entry["items"] = [
                        {
                            "slot": int(it.get("Slot", 0)),
                            "id": str(it.get("id", "")).split(":")[-1],
                            "count": int(it.get("count", it.get("Count", 1))),
                        }
                        for it in te["Items"]
                        if isinstance(it, dict)
                    ]
                blocks_out.append(entry)
            rows.append(f"z={z:>4}|" + " ".join(cells) + "|")
        if has_any:
            hdr = "      " + " ".join(f"{x % 100:>2}" for x in range(cx - radius, cx + radius + 1))
            ascii_layers[y] = [hdr, *rows]

    return {
        "center": list(center),
        "radius": radius,
        "block_count": len(blocks_out),
        "legend": "HP=hopper CH=chest CM=comparator RP=repeater ..=wire RT/WT=torch RB=redstone_block PS/SP=piston OB=observer DR=dropper ~~=water",
        "ascii_by_y": {str(y): lines for y, lines in ascii_layers.items()},
        "blocks": blocks_out,
    }
