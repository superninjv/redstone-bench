"""Unified 3D Minecraft block + block-entity + entity volume representation.

Both .litematic schematics and .mca world slices decode into this single Volume IR so the
state-machine graph extractor and static DRC work identically on schematics and live worlds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Coord = tuple[int, int, int]


@dataclass(frozen=True)
class BlockState:
    """Normalized Minecraft block state (strip 'minecraft:' prefix for compact graphs)."""

    name: str
    props: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_nbt(cls, entry: Any) -> "BlockState":
        # MC 26.x uses lowercase 'id'/'properties', bare strings, or heterogeneous-list {'': 'minecraft:...'} wrappers
        if isinstance(entry, str):
            return cls(name=entry.removeprefix("minecraft:"), props=())
        raw_name = entry.get("Name") or entry.get("id") or entry.get("") or "minecraft:air"
        short_name = str(raw_name).removeprefix("minecraft:")
        raw_props = entry.get("Properties") or entry.get("properties") or {}
        props = tuple(sorted((str(k), str(v)) for k, v in raw_props.items()))
        return cls(name=short_name, props=props)

    def prop(self, key: str, default: str | None = None) -> str | None:
        for k, v in self.props:
            if k == key:
                return v
        return default

    def props_dict(self) -> dict[str, str]:
        return dict(self.props)


@dataclass
class Volume:
    """Sparse 3D volume of non-air blocks plus block entities and entities."""

    name: str
    author: str = ""
    mc_data_version: int | None = None
    origin: Coord = (0, 0, 0)
    size: Coord = (0, 0, 0)
    # Only non-air blocks are stored to keep memory tight on huge storage halls
    blocks: dict[Coord, BlockState] = field(default_factory=dict)
    # Block entity NBT keyed by (x, y, z) in the same coordinate frame as blocks
    block_entities: dict[Coord, dict[str, Any]] = field(default_factory=dict)
    # Raw entity NBT dicts (minecarts, item frames, armor stands, items, etc.)
    entities: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
