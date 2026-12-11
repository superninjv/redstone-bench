"""Litematica (.litematic) decoder into the unified Volume IR.

Handles multi-region schematics, negative region sizes (Litematica mirrors coordinates
relative to Position), 64-bit continuous cross-long bit-packing, TileEntities, and Entities.
"""

from __future__ import annotations

import math
import os
from typing import Any

from .nbt import load_nbt_file
from .volume import BlockState, Volume

AIR_BLOCKS = frozenset({"air", "cave_air", "void_air"})


def _unpack_litematica_states(
    longs: list[int], count: int, bits_per_entry: int
) -> list[int]:
    """Decode Litematica's continuous bitstream packed into 64-bit longs.

    Unlike post-1.16 Anvil chunks, Litematica entries CAN span across the 64-bit boundary
    between long[i] and long[i+1].
    """
    mask = (1 << bits_per_entry) - 1
    n_longs = len(longs)
    out = [0] * count
    bit_cursor = 0
    for i in range(count):
        long_idx = bit_cursor >> 6
        bit_off = bit_cursor & 63
        bit_cursor += bits_per_entry
        if long_idx >= n_longs:
            break
        val = (longs[long_idx] >> bit_off) & mask
        if bit_off + bits_per_entry > 64 and long_idx + 1 < n_longs:
            spill_bits = 64 - bit_off
            val |= (longs[long_idx + 1] << spill_bits) & mask
        out[i] = val
    return out


def load_litematic(path: str) -> Volume:
    """Decode a .litematic file into a single merged Volume (world-relative coordinates)."""
    root = load_nbt_file(path)
    meta = root.get("Metadata", {})
    enc = meta.get("EnclosingSize", {})
    size = (int(enc.get("x", 0)), int(enc.get("y", 0)), int(enc.get("z", 0)))

    vol = Volume(
        name=str(meta.get("Name") or os.path.basename(path)),
        author=str(meta.get("Author", "")),
        mc_data_version=root.get("MinecraftDataVersion"),
        origin=(0, 0, 0),
        size=size,
        metadata={
            "source_path": path,
            "litematic_version": root.get("Version"),
            "total_blocks_meta": meta.get("TotalBlocks"),
            "total_volume_meta": meta.get("TotalVolume"),
            "description": meta.get("Description", ""),
            "region_names": list((root.get("Regions") or {}).keys()),
        },
    )

    regions: dict[str, Any] = root.get("Regions") or {}
    for region in regions.values():
        pos = region.get("Position", {})
        sz = region.get("Size", {})
        px, py, pz = int(pos.get("x", 0)), int(pos.get("y", 0)), int(pos.get("z", 0))
        sx, sy, sz_i = int(sz.get("x", 0)), int(sz.get("y", 0)), int(sz.get("z", 0))

        # Litematica encodes negative region dimensions by extending downward from Position
        min_x = px + sx + 1 if sx < 0 else px
        min_y = py + sy + 1 if sy < 0 else py
        min_z = pz + sz_i + 1 if sz_i < 0 else pz
        ax, ay, az = abs(sx), abs(sy), abs(sz_i)
        total = ax * ay * az
        if total == 0:
            continue

        raw_palette = region.get("BlockStatePalette") or []
        palette = [BlockState.from_nbt(entry) for entry in raw_palette]
        if not palette:
            continue

        # Precompute air palette indices so we skip air blocks without dict insertions
        air_indices = {idx for idx, bs in enumerate(palette) if bs.name in AIR_BLOCKS}
        bits = max(2, math.ceil(math.log2(len(palette)))) if len(palette) > 1 else 2
        longs = region.get("BlockStates") or []

        if longs:
            indices = _unpack_litematica_states(longs, total, bits)
            layer_stride = ax * az
            for idx, pal_idx in enumerate(indices):
                if pal_idx in air_indices or pal_idx >= len(palette):
                    continue
                ly = idx // layer_stride
                rem = idx - ly * layer_stride
                lz = rem // ax
                lx = rem - lz * ax
                vol.blocks[(min_x + lx, min_y + ly, min_z + lz)] = palette[pal_idx]

        for te in region.get("TileEntities") or []:
            tx = min_x + int(te.get("x", 0))
            ty = min_y + int(te.get("y", 0))
            tz = min_z + int(te.get("z", 0))
            vol.block_entities[(tx, ty, tz)] = te

        for ent in region.get("Entities") or []:
            ent_copy = dict(ent)
            epos = ent_copy.get("Pos")
            if isinstance(epos, list) and len(epos) == 3:
                # Litematica stores entity Pos relative to the region's Position (px, py, pz)
                ent_copy["Pos"] = [float(epos[0]) + px, float(epos[1]) + py, float(epos[2]) + pz]
            vol.entities.append(ent_copy)

    return vol
