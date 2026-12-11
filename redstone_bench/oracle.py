"""Headless Java Edition (MC 26.3 + Carpet) verification oracle driver.

Drives a real Fabric + Carpet server over Source RCON + Scarpet shared JSON manifests so
quasi-connectivity, hopper hashing, instant rails, block-event ordering, and water-stream
item physics execute under 100% authentic Vanilla Java Edition mechanics.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import time
from collections import Counter, defaultdict, deque
from typing import Any

from .configure import detect_filter_slices
from .graph import extract_circuit_graph
from .litematic import load_litematic
from .volume import BlockState, Coord, Volume

# Blocks that depend on supporting blocks or fluid/gravity attachment -> placed in Pass 2
PASS2_SUFFIXES = (
    "torch",
    "rail",
    "button",
    "pressure_plate",
    "sign",
    "carpet",
    "banner",
    "candle",
    "lantern",
    "door",
    "trapdoor",
    "bed",
)
PASS2_EXACT = frozenset({
    "redstone_wire",
    "repeater",
    "comparator",
    "lever",
    "water",
    "lava",
    "tripwire",
    "tripwire_hook",
    "ladder",
    "vine",
    "snow",
    "scaffolding",
    "sand",
    "red_sand",
    "gravel",
    "dragon_egg",
    "anvil",
    "chipped_anvil",
    "damaged_anvil",
    "string",
    "flower_pot",
    "item_frame",
    "glow_item_frame",
})

# Legacy block/item IDs renamed in newer MC versions (1.20.3+ / 1.21.9+ / 26.x)
LEGACY_BLOCK_RENAMES = {
    "grass": "short_grass",
    "chain": "iron_chain",
}
LEGACY_ITEM_RENAMES = {
    "minecraft:sign": "minecraft:oak_sign",
    "minecraft:grass": "minecraft:short_grass",
    "minecraft:chain": "minecraft:iron_chain",
}


class RconClient:
    """Minimal zero-dependency Source RCON TCP client."""

    def __init__(self, host: str, port: int, password: str, timeout: float = 30.0) -> None:
        self.host = host
        self.port = port
        self.password = password
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._req_id = 1

    def __enter__(self) -> RconClient:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> None:
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self._sock.settimeout(self.timeout)
        rid, _ptype, _body = self._exchange(3, self.password)
        if rid == -1:
            self.close()
            raise PermissionError("RCON authentication failed")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        chunks: list[bytes] = []
        got = 0
        while got < n:
            part = self._sock.recv(n - got)
            if not part:
                raise ConnectionError("RCON connection closed unexpectedly")
            chunks.append(part)
            got += len(part)
        return b"".join(chunks)

    def _exchange(self, ptype: int, body: str) -> tuple[int, int, str]:
        assert self._sock is not None
        rid = self._req_id
        self._req_id += 1
        payload = body.encode("utf-8") + b"\x00\x00"
        pkt = struct.pack("<iii", len(payload) + 8, rid, ptype) + payload
        self._sock.sendall(pkt)
        raw_len = struct.unpack("<i", self._recv_exact(4))[0]
        raw = self._recv_exact(raw_len)
        resp_id, resp_type = struct.unpack("<ii", raw[:8])
        resp_body = raw[8:-2].decode("utf-8", errors="replace")
        return resp_id, resp_type, resp_body

    def command(self, cmd: str) -> str:
        _, _, body = self._exchange(2, cmd)
        return body


def _snbt_escape(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _extract_custom_name(it: dict[str, Any]) -> str | None:
    """Pull a plain display name out of legacy (tag.display.Name) or modern (components) item NBT."""
    comps = it.get("components")
    if isinstance(comps, dict) and "minecraft:custom_name" in comps:
        cn = comps["minecraft:custom_name"]
        if isinstance(cn, dict):
            return str(cn.get("text", ""))
        if isinstance(cn, str):
            try:
                parsed = json.loads(cn)
                if isinstance(parsed, dict):
                    return str(parsed.get("text", cn))
                return str(parsed)
            except Exception:
                return cn
    tag = it.get("tag")
    if isinstance(tag, dict):
        disp = tag.get("display")
        if isinstance(disp, dict) and "Name" in disp:
            raw = str(disp["Name"])
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return str(parsed.get("text", raw))
                return str(parsed)
            except Exception:
                return raw
    return None


def _item_to_mc26_snbt(it: dict[str, Any]) -> str | None:
    item_id = it.get("id")
    if not item_id:
        return None
    norm_id = str(item_id) if ":" in str(item_id) else f"minecraft:{item_id}"
    norm_id = LEGACY_ITEM_RENAMES.get(norm_id, norm_id)
    count = int(it.get("count", it.get("Count", 1)))
    if count <= 0:
        return None
    slot = int(it.get("Slot", 0))
    parts = [f"Slot:{slot}b", f"id:{_snbt_escape(norm_id)}", f"count:{count}"]
    cname = _extract_custom_name(it)
    if cname:
        parts.append(f'components:{{"minecraft:custom_name":{{text:{_snbt_escape(cname)},italic:0b}}}}')
    return "{" + ",".join(parts) + "}"


def block_entity_to_snbt(te: dict[str, Any]) -> str | None:
    """Convert a schematic TileEntity dict into MC 26.3 SNBT suitable for Scarpet set(..., nbt)."""
    parts: list[str] = []
    raw_items = te.get("Items")
    if isinstance(raw_items, list):
        snbt_items = [s for s in (_item_to_mc26_snbt(it) for it in raw_items if isinstance(it, dict)) if s]
        parts.append("Items:[" + ",".join(snbt_items) + "]")
    if "OutputSignal" in te:
        parts.append(f"OutputSignal:{int(te['OutputSignal'])}")
    if "TransferCooldown" in te:
        parts.append(f"TransferCooldown:{int(te['TransferCooldown'])}")
    if not parts:
        return None
    return "{" + ",".join(parts) + "}"


def _blockstate_to_str(bs: BlockState) -> str:
    short = bs.name.split(":", 1)[1] if ":" in bs.name else bs.name
    short = LEGACY_BLOCK_RENAMES.get(short, short)
    base = f"minecraft:{short}"
    if not bs.props:
        return base
    props = ",".join(f"{k}={v}" for k, v in bs.props)
    return f"{base}[{props}]"


def _is_pass2(name: str) -> bool:
    if name in PASS2_EXACT:
        return True
    return any(name.endswith(suf) for suf in PASS2_SUFFIXES)


def volume_to_paste_manifest(vol: Volume, origin: Coord = (0, 64, 0)) -> dict[str, Any]:
    """Convert a Volume into the two-pass JSON manifest consumed by oracle.sc."""
    if not vol.blocks:
        raise ValueError("Volume contains no non-air blocks")
    xs = [c[0] for c in vol.blocks]
    ys = [c[1] for c in vol.blocks]
    zs = [c[2] for c in vol.blocks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    pass1: list[list[Any]] = []
    pass2: list[list[Any]] = []
    for (x, y, z), bs in vol.blocks.items():
        lx, ly, lz = x - min_x, y - min_y, z - min_z
        te = vol.block_entities.get((x, y, z))
        nbt_str = block_entity_to_snbt(te) if te else None
        entry = [lx, ly, lz, _blockstate_to_str(bs), nbt_str]
        if _is_pass2(bs.name):
            pass2.append(entry)
        else:
            pass1.append(entry)

    # Sort pass2 by Y ascending so lower attached blocks (e.g. torches under blocks) land cleanly
    pass2.sort(key=lambda e: (e[1], e[0], e[2]))

    entities: list[dict[str, Any]] = []
    for ent in vol.entities:
        eid = str(ent.get("id", ""))
        pos = ent.get("Pos")
        if not eid or not isinstance(pos, list) or len(pos) != 3:
            continue
        short_id = eid.split(":", 1)[1] if ":" in eid else eid
        if short_id in ("minecart", "hopper_minecart", "chest_minecart", "furnace_minecart", "tnt_minecart"):
            nbt_parts: list[str] = []
            mot = ent.get("Motion")
            if isinstance(mot, list) and len(mot) == 3:
                nbt_parts.append(f"Motion:[{float(mot[0])}d,{float(mot[1])}d,{float(mot[2])}d]")
            entities.append({
                "id": short_id,
                "pos": [float(pos[0]) - min_x, float(pos[1]) - min_y, float(pos[2]) - min_z],
                "nbt": "{" + ",".join(nbt_parts) + "}" if nbt_parts else None,
            })

    return {
        "origin": list(origin),
        "volume_min": [min_x, min_y, min_z],
        "size": [max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1],
        "pass1": pass1,
        "pass2": pass2,
        "entities": entities,
    }


def resolve_oracle_config(
    host: str | None = None,
    port: int | None = None,
    password: str | None = None,
    password_file: str | None = None,
    shared_dir: str | None = None,
) -> dict[str, Any]:
    """Resolve oracle connection settings from explicit args or REDSTONE_ORACLE_* environment variables."""
    resolved_host = host or os.environ.get("REDSTONE_ORACLE_HOST", "127.0.0.1")
    resolved_port = int(port or os.environ.get("REDSTONE_ORACLE_PORT", "25576"))
    resolved_pw = password or os.environ.get("REDSTONE_ORACLE_PASSWORD")
    pw_file = password_file or os.environ.get("REDSTONE_ORACLE_PASSWORD_FILE")
    if not resolved_pw and pw_file:
        with open(pw_file, "r", encoding="utf-8") as f:
            resolved_pw = f.read().strip()
    if not resolved_pw:
        raise ValueError("Oracle RCON password required (pass --password / --password-file or set REDSTONE_ORACLE_PASSWORD[_FILE])")
    resolved_shared = shared_dir or os.environ.get("REDSTONE_ORACLE_SHARED_DIR")
    if not resolved_shared:
        raise ValueError("Oracle Scarpet shared dir required (pass --shared-dir or set REDSTONE_ORACLE_SHARED_DIR)")
    return {
        "host": resolved_host,
        "port": resolved_port,
        "password": resolved_pw,
        "shared_dir": resolved_shared,
    }


class OracleRunner:
    """High-level controller for running deterministic simulations on the headless MC 26.3 oracle."""

    def __init__(self, host: str, port: int, password: str, shared_dir: str) -> None:
        self.host = host
        self.port = port
        self.password = password
        self.shared_dir = shared_dir

    def _write_shared(self, name: str, payload: dict[str, Any]) -> str:
        path = os.path.join(self.shared_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    def _read_shared(self, name: str) -> dict[str, Any]:
        path = os.path.join(self.shared_dir, f"{name}.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _rm_shared(self, *names: str) -> None:
        for name in names:
            p = os.path.join(self.shared_dir, f"{name}.json")
            if os.path.exists(p):
                os.remove(p)

    def ensure_ready(self, rc: RconClient) -> None:
        resp = rc.command("oracle")
        if "oracle ready" not in resp:
            rc.command("carpet commandScript true")
            load_resp = rc.command("script load oracle")
            if "Failed" in load_resp:
                raise RuntimeError(f"Failed to load oracle.sc: {load_resp}")
        rc.command("tick freeze")

    def clear_box(self, rc: RconClient, box: tuple[int, int, int, int, int, int]) -> str:
        self._write_shared("oracle_clear", {"box": list(box)})
        try:
            return rc.command("oracle clear")
        finally:
            self._rm_shared("oracle_clear")

    def paste_manifest(self, rc: RconClient, manifest: dict[str, Any]) -> str:
        self._write_shared("oracle_paste", manifest)
        try:
            resp = rc.command("oracle paste")
            if "Error" in resp or "ERR:" in resp or "Unhandled" in resp:
                raise RuntimeError(f"Oracle paste failed: {resp}")
            return resp
        finally:
            self._rm_shared("oracle_paste")

    def inject(
        self,
        rc: RconClient,
        containers: list[dict[str, Any]] | None = None,
        item_entities: list[dict[str, Any]] | None = None,
    ) -> str:
        self._write_shared(
            "oracle_inject",
            {"containers": containers or [], "item_entities": item_entities or []},
        )
        try:
            return rc.command("oracle inject")
        finally:
            self._rm_shared("oracle_inject")

    def snapshot(self, rc: RconClient, box: tuple[int, int, int, int, int, int], out_name: str = "oracle_snap_out") -> dict[str, Any]:
        self._write_shared("oracle_snap_req", {"box": list(box), "out": out_name})
        try:
            rc.command("oracle snapshot")
            return self._read_shared(out_name)
        finally:
            self._rm_shared("oracle_snap_req", out_name)

    def sprint(self, rc: RconClient, ticks: int, timeout: float = 120.0) -> dict[str, Any]:
        self._write_shared("oracle_sprint_req", {"ticks": int(ticks)})
        t0 = time.monotonic()
        try:
            resp = rc.command("oracle sprint")
            if "ERR:" in resp:
                raise RuntimeError(resp)
            deadline = t0 + timeout
            done_path = os.path.join(self.shared_dir, "oracle_sprint_done.json")
            while time.monotonic() < deadline:
                if os.path.exists(done_path):
                    try:
                        with open(done_path, "r", encoding="utf-8") as f:
                            state = json.load(f)
                        if state.get("done") is True:
                            dt = time.monotonic() - t0
                            return {
                                "ticks": ticks,
                                "wall_seconds": round(dt, 4),
                                "effective_tps": round(ticks / dt, 1) if dt > 0 else 0.0,
                                "effective_mspt": round((dt * 1000.0) / ticks, 3) if ticks > 0 else 0.0,
                                "end_tick": state.get("tick"),
                            }
                    except (json.JSONDecodeError, OSError):
                        pass
                time.sleep(0.025)
            raise TimeoutError(f"Oracle sprint of {ticks} ticks timed out after {timeout}s")
        finally:
            self._rm_shared("oracle_sprint_req", "oracle_sprint_done")


def _norm_item(item_id: str) -> str:
    return item_id.split(":", 1)[1] if ":" in item_id else item_id


def _container_totals(snap: dict[str, Any]) -> tuple[dict[Coord, Counter[str]], Counter[str], Counter[str]]:
    by_pos: dict[Coord, Counter[str]] = {}
    grand: Counter[str] = Counter()
    for c in snap.get("containers", []):
        p = tuple(c["pos"])
        cnt: Counter[str] = Counter()
        for it in c.get("items", []):
            short = _norm_item(str(it["id"]))
            n = int(it["count"])
            cnt[short] += n
            grand[short] += n
        by_pos[p] = cnt
    loose: Counter[str] = Counter()
    for le in snap.get("loose_items", []):
        short = _norm_item(str(le["id"]))
        loose[short] += int(le["count"])
    return by_pos, grand, loose


def verify_storage_sort(
    schematic_path: str,
    runner: OracleRunner,
    inject_items: dict[str, int],
    origin: Coord = (0, 64, 0),
    input_pos_local: Coord | None = None,
    input_mode: str = "container",
    ticks: int = 1200,
    keep_pasted: bool = False,
) -> dict[str, Any]:
    """Paste a storage schematic into real MC 26.3, inject a test item manifest, sprint, and grade.

    Verifies exact item conservation, zero filter breakage/drain, zero foreign bleed into filters,
    and routing of configured items into their downstream slice containers.
    """
    vol = load_litematic(schematic_path)
    g = extract_circuit_graph(vol)
    slices, _meta = detect_filter_slices(schematic_path)
    manifest = volume_to_paste_manifest(vol, origin=origin)
    vmin = tuple(manifest["volume_min"])
    size = tuple(manifest["size"])

    def to_world(vol_coord: Coord) -> Coord:
        return (
            origin[0] + (vol_coord[0] - vmin[0]),
            origin[1] + (vol_coord[1] - vmin[1]),
            origin[2] + (vol_coord[2] - vmin[2]),
        )

    # Map each filter hopper (in world coords) -> its downstream storage containers (in world coords)
    flow_adj: dict[Coord, list[Coord]] = defaultdict(list)
    for e in g.edges:
        if e["type"] in ("ITEM_PUSH", "ITEM_PULL"):
            flow_adj[tuple(e["src"])].append(tuple(e["dst"]))

    slice_map: list[dict[str, Any]] = []
    filter_world_set: set[Coord] = set()
    all_filter_local = {sl.pos for sl in slices}
    item_to_target_storage: dict[str, set[Coord]] = defaultdict(set)
    item_to_target_hoppers: dict[str, set[Coord]] = defaultdict(set)
    for idx, sl in enumerate(slices):
        w_hopper = to_world(sl.pos)
        filter_world_set.add(w_hopper)
        # Identify the primary filter item (slot 0 of the filter hopper TileEntity)
        te = vol.block_entities.get(sl.pos) or {}
        slot0_item = None
        for it in te.get("Items", []) or []:
            if int(it.get("Slot", -1)) == 0 and it.get("id"):
                slot0_item = _norm_item(str(it["id"]))
                break

        seen: set[Coord] = {sl.pos}
        q: deque[Coord] = deque([sl.pos])
        downstream_storage: list[Coord] = []
        downstream_hoppers: list[Coord] = []
        while q:
            u = q.popleft()
            for v in flow_adj.get(u, ()):
                if v in seen or v in all_filter_local:
                    continue
                seen.add(v)
                node = g.nodes.get(v)
                if node:
                    blk = node["block"]
                    if blk in ("chest", "trapped_chest", "barrel") or blk.endswith("shulker_box"):
                        downstream_storage.append(to_world(v))
                    elif blk == "hopper":
                        downstream_hoppers.append(to_world(v))
                q.append(v)

        if slot0_item:
            item_to_target_storage[slot0_item].update(downstream_storage)
            item_to_target_hoppers[slot0_item].update(downstream_hoppers)
        slice_map.append({
            "index": idx,
            "filter_pos": w_hopper,
            "slot0_item": slot0_item,
            "downstream_containers": downstream_storage,
            "downstream_hoppers": downstream_hoppers,
        })

    # Choose injection point: explicit local coordinate, or auto-detect first open item input container
    if input_pos_local is not None:
        inject_world = (origin[0] + input_pos_local[0], origin[1] + input_pos_local[1], origin[2] + input_pos_local[2])
    else:
        open_inputs = [
            tuple(c) for c in g.motifs.get("open_item_input_coords", [])
            if tuple(c) in g.nodes and g.nodes[tuple(c)]["role"] == "container"
        ]
        if not open_inputs:
            # Fallback: any container with out-degree > 0 and in-degree == 0 in item flow
            in_deg: Counter[Coord] = Counter()
            out_deg: Counter[Coord] = Counter()
            for e in g.edges:
                if e["type"] in ("ITEM_PUSH", "ITEM_PULL"):
                    out_deg[tuple(e["src"])] += 1
                    in_deg[tuple(e["dst"])] += 1
            open_inputs = [
                c for c, n in g.nodes.items()
                if n["role"] == "container" and out_deg[c] > 0 and in_deg[c] == 0 and c not in {s.pos for s in slices}
            ]
        if not open_inputs:
            raise ValueError("Could not auto-detect an open item input container; pass --input x,y,z explicitly")
        inject_world = to_world(open_inputs[0])

    box = (
        origin[0],
        origin[1],
        origin[2],
        origin[0] + size[0] - 1,
        origin[1] + size[1] - 1,
        origin[2] + size[2] - 1,
    )

    # Expand normalized injection items into stack chunks (respecting 64 / 16 stack limits)
    norm_inject: dict[str, int] = {_norm_item(k): int(v) for k, v in inject_items.items() if int(v) > 0}
    total_injected = sum(norm_inject.values())

    with RconClient(runner.host, runner.port, runner.password) as rc:
        runner.ensure_ready(rc)
        paste_resp = runner.paste_manifest(rc, manifest)
        snap_before = runner.snapshot(rc, box, out_name="oracle_snap_before")

        if input_mode == "entity":
            ents = []
            for item_short, qty in norm_inject.items():
                rem = qty
                while rem > 0:
                    chunk = min(16, rem)
                    ents.append({
                        "pos": [inject_world[0] + 0.5, inject_world[1] + 0.5, inject_world[2] + 0.5],
                        "id": f"minecraft:{item_short}",
                        "count": chunk,
                    })
                    rem -= chunk
            inject_resp = runner.inject(rc, item_entities=ents)
        else:
            slot_entries = []
            slot_i = 0
            for item_short, qty in norm_inject.items():
                rem = qty
                while rem > 0:
                    chunk = min(16, rem)
                    slot_entries.append({"slot": slot_i, "id": f"minecraft:{item_short}", "count": chunk})
                    slot_i += 1
                    rem -= chunk
            inject_resp = runner.inject(rc, containers=[{"pos": list(inject_world), "items": slot_entries}])

        sprint_stats = runner.sprint(rc, ticks=ticks)
        snap_after = runner.snapshot(rc, box, out_name="oracle_snap_after")
        if not keep_pasted:
            runner.clear_box(rc, box)

    before_pos, before_grand, before_loose = _container_totals(snap_before)
    after_pos, after_grand, after_loose = _container_totals(snap_after)

    # 1. Item conservation check
    conservation_diffs: dict[str, int] = {}
    all_types = set(before_grand) | set(after_grand) | set(after_loose) | set(norm_inject)
    for it in sorted(all_types):
        expected = before_grand[it] + before_loose[it] + norm_inject.get(it, 0)
        actual = after_grand[it] + after_loose[it]
        if actual != expected:
            conservation_diffs[it] = actual - expected

    # 2. Filter hopper integrity check (every filter hopper should keep its exact idle item counts)
    broken_filters: list[dict[str, Any]] = []
    for sm in slice_map:
        fpos = sm["filter_pos"]
        b_cnt = before_pos.get(fpos, Counter())
        a_cnt = after_pos.get(fpos, Counter())
        if b_cnt != a_cnt:
            broken_filters.append({
                "slice_index": sm["index"],
                "pos": list(fpos),
                "slot0_item": sm["slot0_item"],
                "before": dict(b_cnt),
                "after": dict(a_cnt),
            })

    # 3. Routing accuracy for every injected item type
    routing: dict[str, dict[str, Any]] = {}
    misrouted_total = 0
    for it, qty in norm_inject.items():
        storage_targets = item_to_target_storage.get(it, set())
        hopper_targets = item_to_target_hoppers.get(it, set())
        if storage_targets or hopper_targets:
            in_storage = sum(
                max(0, after_pos.get(p, Counter())[it] - before_pos.get(p, Counter())[it])
                for p in storage_targets
            )
            in_buffer = sum(
                max(0, after_pos.get(p, Counter())[it] - before_pos.get(p, Counter())[it])
                for p in hopper_targets
            )
            # Locked delivery hoppers legitimately hold at most 1 buffered item each when storage chests exist;
            # anything above that means items stalled inside a misoriented or permanently locked hopper.
            allowed_buf = min(in_buffer, len(hopper_targets)) if storage_targets else in_buffer
            stalled_in_hopper = in_buffer - allowed_buf
            routed_ok = in_storage + allowed_buf
            still_in_input = max(0, after_pos.get(inject_world, Counter())[it] - before_pos.get(inject_world, Counter())[it])
            other = qty - routed_ok - stalled_in_hopper - still_in_input - after_loose[it]
            if routed_ok < qty or stalled_in_hopper > 0:
                misrouted_total += max(qty - routed_ok, stalled_in_hopper)
            routing[it] = {
                "injected": qty,
                "configured_slice": True,
                "routed_to_target": routed_ok,
                "in_storage": in_storage,
                "in_slice_hopper_buffer": allowed_buf,
                "stalled_in_hopper": stalled_in_hopper,
                "still_in_input": still_in_input,
                "loose_entities": after_loose[it],
                "other_or_overflow": max(0, other),
            }
        else:
            # Unconfigured item: verify it did NOT contaminate any configured slice's storage or hoppers
            contaminated = 0
            for tset in list(item_to_target_storage.values()) + list(item_to_target_hoppers.values()):
                for tpos in tset:
                    contaminated += max(0, after_pos.get(tpos, Counter())[it] - before_pos.get(tpos, Counter())[it])
            if contaminated > 0:
                misrouted_total += contaminated
            routing[it] = {
                "injected": qty,
                "configured_slice": False,
                "contaminated_configured_slices": contaminated,
                "loose_entities": after_loose[it],
            }

    passed = (
        len(conservation_diffs) == 0
        and len(broken_filters) == 0
        and misrouted_total == 0
        and sum(after_loose.values()) == 0
    )

    return {
        "passed": passed,
        "schematic": schematic_path,
        "origin": list(origin),
        "box": list(box),
        "input_pos_world": list(inject_world),
        "input_mode": input_mode,
        "paste_summary": paste_resp.strip(),
        "inject_summary": inject_resp.strip(),
        "sprint": sprint_stats,
        "total_injected": total_injected,
        "conservation_diffs": conservation_diffs,
        "loose_items": dict(after_loose),
        "broken_filters": broken_filters,
        "routing": routing,
    }


def locationality_sweep(
    schematic_path: str,
    runner: OracleRunner,
    inject_items: dict[str, int],
    base_origin: Coord = (0, 64, 0),
    offsets: list[tuple[int, int]] | None = None,
    input_pos_local: Coord | None = None,
    input_mode: str = "container",
    ticks: int = 800,
) -> dict[str, Any]:
    """Run verify_storage_sort across multiple chunk-relative (dx, dz) offsets to catch hopper-hashing / locational bugs."""
    if offsets is None:
        offsets = [(0, 0), (1, 0), (0, 1), (1, 1)]
    runs: list[dict[str, Any]] = []
    for dx, dz in offsets:
        orig = (base_origin[0] + dx, base_origin[1], base_origin[2] + dz)
        res = verify_storage_sort(
            schematic_path=schematic_path,
            runner=runner,
            inject_items=inject_items,
            origin=orig,
            input_pos_local=input_pos_local,
            input_mode=input_mode,
            ticks=ticks,
            keep_pasted=False,
        )
        runs.append({
            "offset": [dx, dz],
            "origin": list(orig),
            "passed": res["passed"],
            "broken_filters": len(res["broken_filters"]),
            "conservation_diffs": res["conservation_diffs"],
            "loose_items": res["loose_items"],
            "effective_mspt": res["sprint"]["effective_mspt"],
        })
    passed_count = sum(1 for r in runs if r["passed"])
    return {
        "schematic": schematic_path,
        "all_passed": passed_count == len(runs),
        "locational_failure": 0 < passed_count < len(runs),
        "passed_count": passed_count,
        "total_offsets": len(runs),
        "runs": runs,
    }


def verify_farm(
    schematic_path: str,
    runner: OracleRunner,
    origin: Coord = (0, 64, 0),
    afk_local: Coord | None = None,
    ticks: int = 6000,
    warmup_ticks: int = 200,
    random_tick_speed: int = 3,
    spawn_mobs: bool = True,
    bot_name: str = "rb_afk",
    keep_pasted: bool = False,
) -> dict[str, Any]:
    """Paste a farm into real MC 26.3, spawn a Carpet AFK bot, sprint N ticks, and measure items/hr + MSPT.

    Provides a deterministic scalar reward for farm design & optimization RL tasks:
      items_per_hour, effective_mspt, volume_blocks, density_items_per_hr_per_block.
    """
    vol = load_litematic(schematic_path)
    manifest = volume_to_paste_manifest(vol, origin=origin)
    size = tuple(manifest["size"])
    volume_blocks = size[0] * size[1] * size[2]

    if afk_local is not None:
        afk_world = (origin[0] + afk_local[0], origin[1] + afk_local[1], origin[2] + afk_local[2])
    else:
        afk_world = (origin[0] + size[0] // 2, origin[1] + size[1] + 4, origin[2] + size[2] // 2)

    box = (
        origin[0],
        origin[1],
        origin[2],
        origin[0] + size[0] - 1,
        origin[1] + size[1] - 1,
        origin[2] + size[2] - 1,
    )

    with RconClient(runner.host, runner.port, runner.password) as rc:
        runner.ensure_ready(rc)
        rc.command("carpet commandPlayer true")
        rc.command(f"gamerule minecraft:random_tick_speed {int(random_tick_speed)}")
        rc.command(f"gamerule minecraft:spawn_mobs {'true' if spawn_mobs else 'false'}")
        rc.command("gamerule minecraft:advance_time false")
        rc.command("gamerule minecraft:advance_weather false")

        paste_resp = runner.paste_manifest(rc, manifest)

        # Spawn Carpet bot (kill stale bot if present, unfreeze briefly so spawn registers, then warmup)
        rc.command(f"player {bot_name} kill")
        rc.command("tick unfreeze")
        rc.command(
            f"player {bot_name} spawn at {afk_world[0]} {afk_world[1]} {afk_world[2]} "
            "facing 0 0 in minecraft:overworld in creative"
        )
        time.sleep(0.1)
        rc.command("tick freeze")

        try:
            if warmup_ticks > 0:
                runner.sprint(rc, ticks=warmup_ticks)
            snap_before = runner.snapshot(rc, box, out_name="oracle_farm_before")
            sprint_stats = runner.sprint(rc, ticks=ticks)
            snap_after = runner.snapshot(rc, box, out_name="oracle_farm_after")
        finally:
            rc.command("tick unfreeze")
            rc.command(f"player {bot_name} kill")
            time.sleep(0.05)
            rc.command("tick freeze")
            if not keep_pasted:
                runner.clear_box(rc, box)

    _, before_grand, before_loose = _container_totals(snap_before)
    _, after_grand, after_loose = _container_totals(snap_after)

    collected_delta: dict[str, int] = {}
    for it in sorted(set(before_grand) | set(after_grand)):
        d = after_grand[it] - before_grand[it]
        if d > 0:
            collected_delta[it] = d

    loose_delta: dict[str, int] = {}
    for it in sorted(set(before_loose) | set(after_loose)):
        d = after_loose[it] - before_loose[it]
        if d > 0:
            loose_delta[it] = d

    scale_to_hour = 72000.0 / ticks if ticks > 0 else 0.0
    total_collected = sum(collected_delta.values())
    items_per_hour = round(total_collected * scale_to_hour, 2)
    per_item_per_hour = {k: round(v * scale_to_hour, 2) for k, v in collected_delta.items()}
    mspt = sprint_stats["effective_mspt"]

    return {
        "schematic": schematic_path,
        "origin": list(origin),
        "box": list(box),
        "afk_world": list(afk_world),
        "size": list(size),
        "volume_blocks": volume_blocks,
        "non_air_blocks": len(vol.blocks),
        "paste_summary": paste_resp.strip(),
        "warmup_ticks": warmup_ticks,
        "sprint": sprint_stats,
        "collected_items": collected_delta,
        "loose_items_delta": loose_delta,
        "total_collected": total_collected,
        "items_per_hour": items_per_hour,
        "per_item_per_hour": per_item_per_hour,
        "items_per_hour_per_mspt": round(items_per_hour / max(mspt, 0.05), 2),
        "items_per_hour_per_block": round(items_per_hour / max(volume_blocks, 1), 4),
    }
