"""Zero-dependency Minecraft NBT reader (big-endian binary format).

Handles gzip-compressed .litematic files, zlib-compressed .mca chunks, and raw NBT payloads.
Returns plain Python dicts/lists/ints/floats/strings/bytes so downstream tools stay dependency-free.
"""

from __future__ import annotations

import gzip
import struct
import zlib
from typing import Any

# Standard Minecraft NBT tag IDs (Java Edition specification)
TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12


class NBTReader:
    """Cursor-based binary NBT decoder over an in-memory bytes buffer."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def _unpack(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += size
        return val

    def _read_string(self) -> str:
        length = self._unpack(">H")
        raw = self.data[self.pos : self.pos + length]
        self.pos += length
        return raw.decode("utf-8", errors="replace")

    def _read_payload(self, tag_type: int) -> Any:
        if tag_type == TAG_BYTE:
            return self._unpack(">b")
        if tag_type == TAG_SHORT:
            return self._unpack(">h")
        if tag_type == TAG_INT:
            return self._unpack(">i")
        if tag_type == TAG_LONG:
            return self._unpack(">q")
        if tag_type == TAG_FLOAT:
            return self._unpack(">f")
        if tag_type == TAG_DOUBLE:
            return self._unpack(">d")
        if tag_type == TAG_BYTE_ARRAY:
            length = self._unpack(">i")
            raw = self.data[self.pos : self.pos + length]
            self.pos += length
            return raw
        if tag_type == TAG_STRING:
            return self._read_string()
        if tag_type == TAG_LIST:
            elem_type = self._unpack(">b")
            length = self._unpack(">i")
            if length <= 0:
                return []
            # Fast-path primitive lists without per-element Python dispatch overhead
            if elem_type == TAG_INT:
                vals = list(struct.unpack_from(f">{length}i", self.data, self.pos))
                self.pos += length * 4
                return vals
            if elem_type == TAG_DOUBLE:
                vals = list(struct.unpack_from(f">{length}d", self.data, self.pos))
                self.pos += length * 8
                return vals
            if elem_type == TAG_FLOAT:
                vals = list(struct.unpack_from(f">{length}f", self.data, self.pos))
                self.pos += length * 4
                return vals
            return [self._read_payload(elem_type) for _ in range(length)]
        if tag_type == TAG_COMPOUND:
            out: dict[str, Any] = {}
            while True:
                child_type = self._unpack(">b")
                if child_type == TAG_END:
                    break
                name = self._read_string()
                out[name] = self._read_payload(child_type)
            return out
        if tag_type == TAG_INT_ARRAY:
            length = self._unpack(">i")
            vals = list(struct.unpack_from(f">{length}i", self.data, self.pos))
            self.pos += length * 4
            return vals
        if tag_type == TAG_LONG_ARRAY:
            length = self._unpack(">i")
            # Unsigned 64-bit longs match Java bit-packing shifts without sign-extension surprises
            vals = list(struct.unpack_from(f">{length}Q", self.data, self.pos))
            self.pos += length * 8
            return vals
        raise ValueError(f"Unknown NBT tag type {tag_type} at offset {self.pos}")

    def read_root(self) -> tuple[str, dict[str, Any]]:
        root_type = self._unpack(">b")
        if root_type != TAG_COMPOUND:
            raise ValueError(f"Expected root TAG_Compound (10), got {root_type}")
        root_name = self._read_string()
        return root_name, self._read_payload(TAG_COMPOUND)


def parse_nbt_bytes(raw: bytes) -> dict[str, Any]:
    """Parse raw, gzip-compressed, or zlib-compressed NBT bytes into a root dict."""
    if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
        raw = gzip.decompress(raw)
    elif len(raw) >= 2 and raw[0] == 0x78 and raw[1] in (0x01, 0x5E, 0x9C, 0xDA):
        raw = zlib.decompress(raw)
    _, root = NBTReader(raw).read_root()
    return root


def load_nbt_file(path: str) -> dict[str, Any]:
    with open(path, "rb") as f:
        return parse_nbt_bytes(f.read())
