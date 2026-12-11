"""Anvil (.mca) world region bounding-box extractor into the unified Volume IR.

Reads live Minecraft world saves (MC 1.18 through 26.x section format) directly off disk
without running the game, preserving exact block states, block-entity inventories, and entities.
"""

from __future__ import annotations

import os
import struct
import zlib
from typing import Any

from .nbt import parse_nbt_bytes
from .volume import BlockState, Coord, Volume

AIR_BLOCKS = frozenset({"air", "cave_air", "void_air"})


def _read_chunk_nbt(mca_path: str, local_cx: int, local_cz: int) -> dict[str, Any] | None:
    if not os.path.exists(mca_path) or os.path.getsize(mca_path) < 8192:
        return None
    header_idx = (local_cz * 32 + local_cx) * 4
    with open(mca_path, "rb") as f:
        f.seek(header_idx)
        entry = struct.unpack(">I", f.read(4))[0]
        sector_off = entry >> 8
        sector_cnt = entry & 0xFF
        if sector_off == 0 or sector_cnt == 0:
            return None
        f.seek(sector_off * 4096)
        hdr = f.read(5)
        if len(hdr) < 5:
            return None
        length = struct.unpack(">I", hdr[:4])[0]
        comp_type = hdr[4]
        raw = f.read(length - 1)
    if comp_type == 2:
        raw = zlib.decompress(raw)
    elif comp_type not in (1, 3):
        return None
    return parse_nbt_bytes(raw)


def _unpack_anvil_section(longs: list[int], palette_len: int) -> list[int]:
    """Decode modern Anvil (1.16+) padded 64-bit long arrays (4096 blocks per section)."""
    bits = max(4, (palette_len - 1).bit_length())
    per_long = 64 // bits
    mask = (1 << bits) - 1
    out = [0] * 4096
    n_longs = len(longs)
    for i in range(4096):
        l_idx = i // per_long
        if l_idx >= n_longs:
            break
        bit_off = (i % per_long) * bits
        out[i] = (longs[l_idx] >> bit_off) & mask
    return out


def extract_world_box(
    world_dir: str,
    box_min: Coord,
    box_max: Coord,
    dimension: str = "overworld",
    name: str | None = None,
) -> Volume:
    """Extract an inclusive axis-aligned bounding box [box_min, box_max] from a world save."""
    x1, y1, z1 = min(box_min[0], box_max[0]), min(box_min[1], box_max[1]), min(box_min[2], box_max[2])
    x2, y2, z2 = max(box_min[0], box_max[0]), max(box_min[1], box_max[1]), max(box_min[2], box_max[2])

    # MC 26.x moved all dimensions under dimensions/minecraft/<dim>/; legacy 1.18-1.21 uses root / DIM-1 / DIM1
    modern_sub = {
        "overworld": os.path.join("dimensions", "minecraft", "overworld"),
        "nether": os.path.join("dimensions", "minecraft", "the_nether"),
        "end": os.path.join("dimensions", "minecraft", "the_end"),
    }.get(dimension)
    legacy_sub = {"overworld": "", "nether": "DIM-1", "end": "DIM1"}.get(dimension, dimension)

    if modern_sub and os.path.isdir(os.path.join(world_dir, modern_sub, "region")):
        base_dir = os.path.join(world_dir, modern_sub)
    else:
        base_dir = os.path.join(world_dir, legacy_sub) if legacy_sub else world_dir
    region_dir = os.path.join(base_dir, "region")
    entities_dir = os.path.join(base_dir, "entities")

    vol = Volume(
        name=name or f"world_{dimension}_{x1}_{y1}_{z1}_to_{x2}_{y2}_{z2}",
        origin=(x1, y1, z1),
        size=(x2 - x1 + 1, y2 - y1 + 1, z2 - z1 + 1),
        metadata={"world_dir": world_dir, "dimension": dimension, "box": [x1, y1, z1, x2, y2, z2]},
    )

    cx1, cx2 = x1 >> 4, x2 >> 4
    cz1, cz2 = z1 >> 4, z2 >> 4

    for cx in range(cx1, cx2 + 1):
        rx = cx >> 5
        lx_chunk = cx & 31
        for cz in range(cz1, cz2 + 1):
            rz = cz >> 5
            lz_chunk = cz & 31
            mca = os.path.join(region_dir, f"r.{rx}.{rz}.mca")
            chunk = _read_chunk_nbt(mca, lx_chunk, lz_chunk)
            if not chunk:
                continue

            if vol.mc_data_version is None and "DataVersion" in chunk:
                vol.mc_data_version = int(chunk["DataVersion"])

            base_wx, base_wz = cx * 16, cz * 16
            for sec in chunk.get("sections") or []:
                sy = int(sec.get("Y", 0))
                base_wy = sy * 16
                if base_wy + 15 < y1 or base_wy > y2:
                    continue
                bs_tag = sec.get("block_states") or {}
                raw_palette = bs_tag.get("palette") or []
                if not raw_palette:
                    continue
                palette = [BlockState.from_nbt(p) for p in raw_palette]
                air_ids = {i for i, b in enumerate(palette) if b.name in AIR_BLOCKS}

                if len(palette) == 1:
                    if 0 in air_ids:
                        continue
                    single = palette[0]
                    for ly in range(max(0, y1 - base_wy), min(16, y2 - base_wy + 1)):
                        wy = base_wy + ly
                        for lz in range(max(0, z1 - base_wz), min(16, z2 - base_wz + 1)):
                            wz = base_wz + lz
                            for lx in range(max(0, x1 - base_wx), min(16, x2 - base_wx + 1)):
                                vol.blocks[(base_wx + lx, wy, wz)] = single
                else:
                    longs = bs_tag.get("data") or []
                    if not longs:
                        continue
                    indices = _unpack_anvil_section(longs, len(palette))
                    for ly in range(max(0, y1 - base_wy), min(16, y2 - base_wy + 1)):
                        wy = base_wy + ly
                        y_off = ly << 8
                        for lz in range(max(0, z1 - base_wz), min(16, z2 - base_wz + 1)):
                            wz = base_wz + lz
                            yz_off = y_off | (lz << 4)
                            for lx in range(max(0, x1 - base_wx), min(16, x2 - base_wx + 1)):
                                pal_idx = indices[yz_off | lx]
                                if pal_idx in air_ids or pal_idx >= len(palette):
                                    continue
                                vol.blocks[(base_wx + lx, wy, wz)] = palette[pal_idx]

            for be in chunk.get("block_entities") or []:
                bx, by, bz = int(be.get("x", 0)), int(be.get("y", 0)), int(be.get("z", 0))
                if x1 <= bx <= x2 and y1 <= by <= y2 and z1 <= bz <= z2:
                    vol.block_entities[(bx, by, bz)] = be

            # Also pull entities inside the bounding box from entities/r.*.mca
            ent_mca = os.path.join(entities_dir, f"r.{rx}.{rz}.mca")
            ent_chunk = _read_chunk_nbt(ent_mca, lx_chunk, lz_chunk)
            if ent_chunk:
                for ent in ent_chunk.get("Entities") or []:
                    pos = ent.get("Pos")
                    if pos and len(pos) == 3:
                        ex, ey, ez = float(pos[0]), float(pos[1]), float(pos[2])
                        if x1 <= ex <= x2 + 1 and y1 <= ey <= y2 + 1 and z1 <= ez <= z2 + 1:
                            vol.entities.append(ent)

    return vol
