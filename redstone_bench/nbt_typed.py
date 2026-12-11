"""Lossless typed NBT reader/writer for surgical .litematic editing.

Unlike nbt.py (which decodes to plain Python dicts for fast read-only analysis), this module
preserves exact NBT tag types (Byte vs Short vs Int vs Long, typed Lists, Byte/Int/Long arrays)
so modified .litematic files round-trip cleanly back into Litematica and Minecraft.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from typing import Any

from .nbt import (
    TAG_BYTE,
    TAG_BYTE_ARRAY,
    TAG_COMPOUND,
    TAG_DOUBLE,
    TAG_END,
    TAG_FLOAT,
    TAG_INT,
    TAG_INT_ARRAY,
    TAG_LIST,
    TAG_LONG,
    TAG_LONG_ARRAY,
    TAG_SHORT,
    TAG_STRING,
)


@dataclass
class Tag:
    """Typed NBT node preserving exact wire tag ID (and element type for TAG_List)."""

    tag_type: int
    value: Any
    elem_type: int = TAG_END  # used only when tag_type == TAG_LIST


def read_typed_nbt(path: str) -> tuple[str, Tag]:
    """Read a gzipped or raw NBT file into a lossless typed Tag tree."""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
        raw = gzip.decompress(raw)

    pos = 0

    def unpack(fmt: str) -> Any:
        nonlocal pos
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, raw, pos)[0]
        pos += sz
        return val

    def rstr() -> str:
        nonlocal pos
        ln = unpack(">H")
        s = raw[pos : pos + ln].decode("utf-8", errors="replace")
        pos += ln
        return s

    def rpayload(t: int) -> Tag:
        nonlocal pos
        if t == TAG_BYTE:
            return Tag(t, unpack(">b"))
        if t == TAG_SHORT:
            return Tag(t, unpack(">h"))
        if t == TAG_INT:
            return Tag(t, unpack(">i"))
        if t == TAG_LONG:
            return Tag(t, unpack(">q"))
        if t == TAG_FLOAT:
            return Tag(t, unpack(">f"))
        if t == TAG_DOUBLE:
            return Tag(t, unpack(">d"))
        if t == TAG_BYTE_ARRAY:
            ln = unpack(">i")
            b = raw[pos : pos + ln]
            pos += ln
            return Tag(t, b)
        if t == TAG_STRING:
            return Tag(t, rstr())
        if t == TAG_LIST:
            et = unpack(">b")
            ln = unpack(">i")
            items = [rpayload(et) for _ in range(max(0, ln))]
            return Tag(t, items, elem_type=et)
        if t == TAG_COMPOUND:
            d: dict[str, Tag] = {}
            while True:
                ct = unpack(">b")
                if ct == TAG_END:
                    break
                nm = rstr()
                d[nm] = rpayload(ct)
            return Tag(t, d)
        if t == TAG_INT_ARRAY:
            ln = unpack(">i")
            vals = list(struct.unpack_from(f">{ln}i", raw, pos))
            pos += ln * 4
            return Tag(t, vals)
        if t == TAG_LONG_ARRAY:
            ln = unpack(">i")
            vals = list(struct.unpack_from(f">{ln}q", raw, pos))
            pos += ln * 8
            return Tag(t, vals)
        raise ValueError(f"Unsupported NBT tag {t} at {pos}")

    rt = unpack(">b")
    if rt != TAG_COMPOUND:
        raise ValueError(f"Expected root compound, got {rt}")
    rname = rstr()
    return rname, rpayload(TAG_COMPOUND)


def write_typed_nbt(path: str, root_name: str, root: Tag, compress: bool = True) -> None:
    """Serialize a typed Tag tree back to a gzipped (or raw) binary NBT file."""
    buf = bytearray()

    def wstr(s: str) -> None:
        enc = s.encode("utf-8")
        buf.extend(struct.pack(">H", len(enc)))
        buf.extend(enc)

    def wpayload(tag: Tag) -> None:
        t = tag.tag_type
        v = tag.value
        if t == TAG_BYTE:
            buf.extend(struct.pack(">b", int(v)))
        elif t == TAG_SHORT:
            buf.extend(struct.pack(">h", int(v)))
        elif t == TAG_INT:
            buf.extend(struct.pack(">i", int(v)))
        elif t == TAG_LONG:
            buf.extend(struct.pack(">q", int(v)))
        elif t == TAG_FLOAT:
            buf.extend(struct.pack(">f", float(v)))
        elif t == TAG_DOUBLE:
            buf.extend(struct.pack(">d", float(v)))
        elif t == TAG_BYTE_ARRAY:
            buf.extend(struct.pack(">i", len(v)))
            buf.extend(v)
        elif t == TAG_STRING:
            wstr(str(v))
        elif t == TAG_LIST:
            buf.extend(struct.pack(">bi", tag.elem_type, len(v)))
            for item in v:
                wpayload(item)
        elif t == TAG_COMPOUND:
            for k, child in v.items():
                buf.extend(struct.pack(">b", child.tag_type))
                wstr(k)
                wpayload(child)
            buf.append(TAG_END)
        elif t == TAG_INT_ARRAY:
            buf.extend(struct.pack(f">i{len(v)}i", len(v), *v))
        elif t == TAG_LONG_ARRAY:
            buf.extend(struct.pack(f">i{len(v)}q", len(v), *v))
        else:
            raise ValueError(f"Cannot serialize NBT tag {t}")

    buf.append(TAG_COMPOUND)
    wstr(root_name)
    wpayload(root)

    out_bytes = gzip.compress(bytes(buf)) if compress else bytes(buf)
    with open(path, "wb") as f:
        f.write(out_bytes)
