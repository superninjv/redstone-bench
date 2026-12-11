"""Command-line entry point for redstone-bench.

Commands:
  inspect <file.litematic>                 Extract and print formal state-machine graph & DRC
  batch <dir> --out <path.jsonl>           Extract graph summaries across a schematic corpus
  extract-world <world_dir> --box ...      Extract a live .mca bounding box into the same graph IR
  slices <file.litematic>                  List detected comparator-monitored filter hopper slices
  configure <in.litematic> --items ...     Configure filter hoppers from an out-of-game item list
  verify-sort <file.litematic> ...         Run a real Java MC 26.3 + Carpet simulated sort & bug check
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter

from .configure import configure_litematic_filters, detect_filter_slices, load_item_list
from .graph import extract_circuit_graph
from .litematic import load_litematic
from .mca import extract_world_box
from .ontology import lift_minecraft_ontology
from .oracle import OracleRunner, locationality_sweep, resolve_oracle_config, verify_farm, verify_storage_sort


def _print_report(data: dict) -> None:
    s = data["summary"]
    m = data["motifs"]
    d = data["drc"]
    sz = data["size"]
    print(f"=== {data['name']} ({sz[0]}x{sz[1]}x{sz[2]}, dv={data['mc_data_version']}) ===")
    print(f"Blocks: {s['total_non_air_blocks']:,} non-air | {s['functional_nodes']:,} functional nodes | {s['total_edges']:,} typed edges")
    print(f"Roles:  {s['roles']}")
    print(f"Top blocks: {s['top_functional_blocks']}")
    print(f"Edges:  {s['edge_types']}")
    if s["entities"]:
        print(f"Entities: {s['entities']}")
    print(
        f"Motifs: {m['item_filter_slices']} filter slices | {m['feedback_logic_loops']} logic loops/clocks | "
        f"ports(in={m['open_item_inputs']}, out={m['open_item_outputs']})"
    )
    print(
        f"DRC:    hoppers={d['total_hoppers']} (lockable={d['locked_or_lockable_hoppers']}, "
        f"unlocked={d['unlocked_hoppers']}, ratio={d['hopper_lock_ratio']:.1%}) | "
        f"QC sites={d['qc_interaction_sites']} | chunk-border crossings={d['total_chunk_border_crossings']} {d['chunk_border_edge_crossings']}"
    )


def cmd_inspect(args: argparse.Namespace) -> int:
    vol = load_litematic(args.path)
    g = extract_circuit_graph(vol)
    data = g.to_dict(include_geometry=args.full_graph)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        _print_report(data)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    root = args.dir or os.environ.get("REDSTONE_CORPUS_DIR")
    if not root:
        print("Error: provide a directory or set REDSTONE_CORPUS_DIR", file=sys.stderr)
        return 2
    files = sorted(glob.glob(os.path.join(root, "**", "*.litematic"), recursive=True))
    t0 = time.time()
    ok = errs = 0
    tot_nodes = tot_edges = tot_filters = tot_qc = tot_hoppers = tot_locked = 0
    edge_totals: Counter[str] = Counter()

    out_f = open(args.out, "w") if args.out else None
    try:
        for fp in files:
            try:
                vol = load_litematic(fp)
                g = extract_circuit_graph(vol)
                rec = g.to_dict(include_geometry=False)
                rec["rel_path"] = os.path.relpath(fp, root)
                if out_f:
                    out_f.write(json.dumps(rec) + "\n")
                ok += 1
                tot_nodes += rec["summary"]["functional_nodes"]
                tot_edges += rec["summary"]["total_edges"]
                tot_filters += rec["motifs"]["item_filter_slices"]
                tot_qc += rec["drc"]["qc_interaction_sites"]
                tot_hoppers += rec["drc"]["total_hoppers"]
                tot_locked += rec["drc"]["locked_or_lockable_hoppers"]
                edge_totals.update(rec["summary"]["edge_types"])
            except Exception as e:
                errs += 1
                if errs <= 5:
                    print(f"WARN {os.path.relpath(fp, root)}: {e}", file=sys.stderr)
    finally:
        if out_f:
            out_f.close()

    dt = time.time() - t0
    print(f"Batch graph extraction complete in {dt:.1f}s: {ok}/{len(files)} succeeded ({errs} errors)")
    print(f"Corpus totals: {tot_nodes:,} functional nodes | {tot_edges:,} typed edges | {tot_filters:,} filter slices | {tot_qc:,} QC sites")
    print(f"Hopper locking across corpus: {tot_locked:,}/{tot_hoppers:,} ({(tot_locked/tot_hoppers if tot_hoppers else 0):.1%})")
    print(f"Edge distribution: {dict(edge_totals.most_common())}")
    return 0


def cmd_extract_world(args: argparse.Namespace) -> int:
    world_dir = args.world_dir or os.environ.get("REDSTONE_WORLD_DIR")
    if not world_dir:
        print("Error: provide world_dir or set REDSTONE_WORLD_DIR", file=sys.stderr)
        return 2
    parts = [int(x.strip()) for x in args.box.split(",")]
    if len(parts) != 6:
        print("Error: --box must be x1,y1,z1,x2,y2,z2", file=sys.stderr)
        return 2
    t0 = time.time()
    vol = extract_world_box(
        world_dir,
        (parts[0], parts[1], parts[2]),
        (parts[3], parts[4], parts[5]),
        dimension=args.dimension,
        name=args.name,
    )
    g = extract_circuit_graph(vol)
    data = g.to_dict(include_geometry=args.full_graph)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(data, f, indent=2)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        _print_report(data)
        print(f"Extracted in {time.time() - t0:.2f}s")
    return 0


def cmd_slices(args: argparse.Namespace) -> int:
    slices, meta = detect_filter_slices(args.path)
    out = {
        **meta,
        "slice_count": len(slices),
        "slices": [
            {
                "index": i,
                "pos": list(s.pos),
                "comparator_pos": list(s.comparator_pos),
                "downstream_containers": s.downstream_containers,
                "existing_items": s.existing_items,
                "existing_ss": s.existing_ss,
            }
            for i, s in enumerate(slices)
        ],
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        sz = meta["size"]
        print(f"=== {meta['name']} ({sz[0]}x{sz[1]}x{sz[2]}, dv={meta['mc_data_version']}) ===")
        print(f"Detected {len(slices)} comparator-monitored filter hoppers:")
        for row in out["slices"]:
            print(
                f"  [{row['index']:>3}] hopper={tuple(row['pos'])} comp={tuple(row['comparator_pos'])} "
                f"containers={row['downstream_containers']} ss={row['existing_ss']} items={row['existing_items']}"
            )
    return 0


def cmd_configure(args: argparse.Namespace) -> int:
    items = load_item_list(args.items)
    if not items:
        print(f"Error: no items found in {args.items}", file=sys.stderr)
        return 2
    res = configure_litematic_filters(
        in_path=args.path,
        out_path=args.out,
        items=items,
        target_idle_ss=args.idle_ss,
        filler_item=args.filler,
        filler_name=args.filler_name,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Configured {res['slices_configured']}/{res['slices_detected']} filter slices -> {res['out_path']} "
            f"(dv={res['mc_data_version']}, schema={res['item_schema']}, created_tes={res['tile_entities_created']})"
        )
        for a in res["assignments"]:
            flag = "OK" if a["overflow_proof"] else "OVERFLOW-RISK"
            print(
                f"  [{a['slice_index']:>3}] {tuple(a['pos'])} -> {a['item']} "
                f"({a['slot0_count']} + {a['filler_counts']}, SS {a['ss_idle']}->{a['ss_trigger']}, max={a['ss_full']}, {flag})"
            )
        if res["overflow_warnings"]:
            print(
                f"WARNING: {len(res['overflow_warnings'])} slice(s) are NOT overflow-proof at idle SS {args.idle_ss}!",
                file=sys.stderr,
            )
    return 0


def _parse_xyz(s: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected x,y,z coordinate triple, got '{s}'")
    return (parts[0], parts[1], parts[2])


def _parse_inject_spec(spec: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Expected item=count entry, got '{tok}'")
        k, v = tok.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def cmd_verify_sort(args: argparse.Namespace) -> int:
    cfg = resolve_oracle_config(
        host=args.host,
        port=args.port,
        password=args.password,
        password_file=args.password_file,
        shared_dir=args.shared_dir,
    )
    runner = OracleRunner(**cfg)
    inject_map = _parse_inject_spec(args.inject)
    origin = _parse_xyz(args.origin)
    inp = _parse_xyz(args.input) if args.input else None

    res = verify_storage_sort(
        schematic_path=args.path,
        runner=runner,
        inject_items=inject_map,
        origin=origin,
        input_pos_local=inp,
        input_mode=args.input_mode,
        ticks=args.ticks,
        keep_pasted=args.keep_pasted,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "PASS" if res["passed"] else "FAIL"
        sp = res["sprint"]
        print(
            f"=== VERIFY-SORT [{status}] {os.path.basename(res['schematic'])} ===\n"
            f"Paste:  {res['paste_summary']} | Input: {tuple(res['input_pos_world'])} ({res['input_mode']})\n"
            f"Sprint: {sp['ticks']} ticks in {sp['wall_seconds']:.3f}s ({sp['effective_tps']:.0f} TPS, {sp['effective_mspt']:.3f} mspt)\n"
            f"Checks: conservation_diffs={res['conservation_diffs']} | loose_items={res['loose_items']} | "
            f"broken_filters={len(res['broken_filters'])}"
        )
        for it, r in res["routing"].items():
            if r["configured_slice"]:
                print(
                    f"  [SORT] {it}: {r['routed_to_target']}/{r['injected']} routed "
                    f"(storage={r['in_storage']}, slice_hopper_buf={r['in_slice_hopper_buffer']}, "
                    f"in_input={r['still_in_input']}, loose={r['loose_entities']}, other={r['other_or_overflow']})"
                )
            else:
                print(
                    f"  [JUNK] {it}: injected={r['injected']} "
                    f"(contaminated_slices={r['contaminated_configured_slices']}, loose={r['loose_entities']})"
                )
        for bf in res["broken_filters"]:
            print(
                f"  [BROKEN FILTER #{bf['slice_index']}] pos={tuple(bf['pos'])} item={bf['slot0_item']} "
                f"before={bf['before']} -> after={bf['after']}"
            )
    return 0 if res["passed"] else 1


def cmd_verify_farm(args: argparse.Namespace) -> int:
    cfg = resolve_oracle_config(
        host=args.host,
        port=args.port,
        password=args.password,
        password_file=args.password_file,
        shared_dir=args.shared_dir,
    )
    runner = OracleRunner(**cfg)
    origin = _parse_xyz(args.origin)
    afk = _parse_xyz(args.afk) if args.afk else None

    res = verify_farm(
        schematic_path=args.path,
        runner=runner,
        origin=origin,
        afk_local=afk,
        ticks=args.ticks,
        warmup_ticks=args.warmup,
        random_tick_speed=args.random_tick_speed,
        spawn_mobs=not args.no_mobs,
        keep_pasted=args.keep_pasted,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        sp = res["sprint"]
        sz = res["size"]
        print(
            f"=== VERIFY-FARM {os.path.basename(res['schematic'])} ({sz[0]}x{sz[1]}x{sz[2]} = {res['volume_blocks']:,} blocks) ===\n"
            f"Paste:  {res['paste_summary']} | AFK: {tuple(res['afk_world'])}\n"
            f"Sprint: {sp['ticks']} ticks (+{res['warmup_ticks']} warmup) in {sp['wall_seconds']:.3f}s "
            f"({sp['effective_tps']:.0f} TPS, {sp['effective_mspt']:.3f} mspt)\n"
            f"Yield:  {res['total_collected']:,} items -> {res['items_per_hour']:,.1f} items/hr "
            f"({res['items_per_hour_per_mspt']:,.1f} items/hr/mspt | {res['items_per_hour_per_block']:.3f} items/hr/block)\n"
            f"Items:  {res['per_item_per_hour']} | Loose delta: {res['loose_items_delta']}"
        )
    return 0


def _print_ontology(ont: dict) -> None:
    cov = ont["coverage"]
    sz = ont["size"]
    print(f"=== ONTOLOGY: {ont['name']} ({sz[0]}x{sz[1]}x{sz[2]}) -> [{ont['archetype']}] ===")
    print(
        f"Coverage: {cov['explained_functional_nodes']:,}/{cov['total_functional_nodes']:,} "
        f"({cov['coverage_ratio']:.1%}) | unexplained={cov['unexplained_top_blocks']}"
    )
    print("Subsystems:")
    for s in ont["subsystems"]:
        extras = {k: v for k, v in s.items() if k not in ("kind", "instance_count", "node_count", "bbox")}
        print(f"  - {s['kind']} (x{s['instance_count']}, {s['node_count']:,} nodes, bbox={s['bbox']}) {extras or ''}")
    if ont["contracts"]:
        print("Top Contracts:")
        for c in ont["contracts"][:8]:
            print(f"  - {c['src']} --[{c['channel']} x{c['edge_count']}]--> {c['dst']}")


def cmd_lift(args: argparse.Namespace) -> int:
    if args.box:
        parts = [int(x.strip()) for x in args.box.split(",")]
        vol = extract_world_box(
            args.path,
            (parts[0], parts[1], parts[2]),
            (parts[3], parts[4], parts[5]),
            dimension=args.dimension,
            name=args.name,
        )
    else:
        vol = load_litematic(args.path)
    ont = lift_minecraft_ontology(vol)
    if args.json:
        print(json.dumps(ont, indent=2))
    else:
        _print_ontology(ont)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(ont, f, indent=2)
    return 0


def _normalize_box_argv(argv: list[str]) -> list[str]:
    """Allow negative coordinate values after --box/--origin/--input/--afk without argparse treating `-` as a flag."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in ("--box", "--origin", "--input", "--afk") and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="redstone-bench", description="Minecraft storage & redstone state-machine graph extractor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a single .litematic schematic")
    p_ins.add_argument("path")
    p_ins.add_argument("--json", action="store_true")
    p_ins.add_argument("--full-graph", action="store_true", help="Include full nodes/edges lists in JSON")
    p_ins.add_argument("--out", help="Write JSON output to file")
    p_ins.set_defaults(func=cmd_inspect)

    p_bat = sub.add_parser("batch", help="Extract state-machine summaries across a directory of .litematic files")
    p_bat.add_argument("dir", nargs="?")
    p_bat.add_argument("--out", help="Output JSONL path")
    p_bat.set_defaults(func=cmd_batch)

    p_w = sub.add_parser("extract-world", help="Extract a bounding box from a live .mca Minecraft world")
    p_w.add_argument("world_dir", nargs="?")
    p_w.add_argument("--box", required=True, help="Inclusive x1,y1,z1,x2,y2,z2")
    p_w.add_argument("--dimension", default="overworld", choices=["overworld", "nether", "end"])
    p_w.add_argument("--name", help="Label for the extracted volume")
    p_w.add_argument("--json", action="store_true")
    p_w.add_argument("--full-graph", action="store_true")
    p_w.add_argument("--out", help="Write JSON output to file")
    p_w.set_defaults(func=cmd_extract_world)

    p_sl = sub.add_parser("slices", help="Detect comparator-monitored filter hoppers and downstream storage counts")
    p_sl.add_argument("path")
    p_sl.add_argument("--json", action="store_true")
    p_sl.set_defaults(func=cmd_slices)

    p_cfg = sub.add_parser("configure", help="Configure filter hoppers in a .litematic from an item list")
    p_cfg.add_argument("path", help="Input .litematic file")
    p_cfg.add_argument("--items", required=True, help="Text (one item ID per line) or JSON item list")
    p_cfg.add_argument("--out", required=True, help="Output .litematic file")
    p_cfg.add_argument("--idle-ss", type=int, default=2, choices=[1, 2, 3], help="Idle comparator signal strength (2 = ImpulseSV SS3 trigger, 1 = SS2 trigger)")
    p_cfg.add_argument("--filler", default="minecraft:stick", help="64-stackable filler item ID (default: minecraft:stick)")
    p_cfg.add_argument("--filler-name", default="rb_filter_filler", help="Custom display name for filler items")
    p_cfg.add_argument("--json", action="store_true")
    p_cfg.set_defaults(func=cmd_configure)

    p_vs = sub.add_parser("verify-sort", help="Run a real Java MC 26.3 + Carpet simulated sort & bug check")
    p_vs.add_argument("path", help="Input .litematic schematic")
    p_vs.add_argument("--inject", required=True, help="Comma-separated item=count manifest (e.g. stone=32,ender_pearl=8,dirt=16)")
    p_vs.add_argument("--origin", default="0,64,0", help="World paste origin x,y,z (shift to test locationality / hopper hashing)")
    p_vs.add_argument("--input", help="Schematic-local input coordinate x,y,z (auto-detected if omitted)")
    p_vs.add_argument("--input-mode", default="container", choices=["container", "entity"], help="Inject into container slots or spawn loose item entities")
    p_vs.add_argument("--ticks", type=int, default=1200, help="Exact game ticks to sprint (default: 1200 = 60s)")
    p_vs.add_argument("--keep-pasted", action="store_true", help="Leave schematic pasted after snapshot")
    p_vs.add_argument("--host", help="Oracle RCON host (or REDSTONE_ORACLE_HOST)")
    p_vs.add_argument("--port", type=int, help="Oracle RCON port (or REDSTONE_ORACLE_PORT)")
    p_vs.add_argument("--password", help="Oracle RCON password (or REDSTONE_ORACLE_PASSWORD)")
    p_vs.add_argument("--password-file", help="Path to RCON password file (or REDSTONE_ORACLE_PASSWORD_FILE)")
    p_vs.add_argument("--shared-dir", help="Oracle world/scripts/shared dir (or REDSTONE_ORACLE_SHARED_DIR)")
    p_vs.add_argument("--json", action="store_true")
    p_vs.set_defaults(func=cmd_verify_sort)

    p_vf = sub.add_parser("verify-farm", help="Run a real Java MC 26.3 + Carpet farm rate & MSPT benchmark")
    p_vf.add_argument("path", help="Input .litematic farm schematic")
    p_vf.add_argument("--origin", default="0,64,0", help="World paste origin x,y,z")
    p_vf.add_argument("--afk", help="Schematic-local Carpet bot AFK coordinate x,y,z (default: above center)")
    p_vf.add_argument("--ticks", type=int, default=6000, help="Measured game ticks to sprint (default: 6000 = 5m)")
    p_vf.add_argument("--warmup", type=int, default=200, help="Warmup ticks before snapshot (default: 200 = 10s)")
    p_vf.add_argument("--random-tick-speed", type=int, default=3, help="Vanilla random_tick_speed gamerule (default: 3)")
    p_vf.add_argument("--no-mobs", action="store_true", help="Disable mob spawning during farm benchmark")
    p_vf.add_argument("--keep-pasted", action="store_true", help="Leave farm pasted after benchmark")
    p_vf.add_argument("--host", help="Oracle RCON host (or REDSTONE_ORACLE_HOST)")
    p_vf.add_argument("--port", type=int, help="Oracle RCON port (or REDSTONE_ORACLE_PORT)")
    p_vf.add_argument("--password", help="Oracle RCON password (or REDSTONE_ORACLE_PASSWORD)")
    p_vf.add_argument("--password-file", help="Path to RCON password file (or REDSTONE_ORACLE_PASSWORD_FILE)")
    p_vf.add_argument("--shared-dir", help="Oracle world/scripts/shared dir (or REDSTONE_ORACLE_SHARED_DIR)")
    p_vf.add_argument("--json", action="store_true")
    p_vf.set_defaults(func=cmd_verify_farm)

    p_lift = sub.add_parser("lift", help="Lift a .litematic or live .mca world box into the Level-2/3 functional ontology")
    p_lift.add_argument("path", help="Path to .litematic file or Minecraft world directory (when --box is given)")
    p_lift.add_argument("--box", help="Optional inclusive x1,y1,z1,x2,y2,z2 when lifting from a live .mca world")
    p_lift.add_argument("--dimension", default="overworld", choices=["overworld", "nether", "end"])
    p_lift.add_argument("--name", help="Label for lifted volume")
    p_lift.add_argument("--out", help="Write ontology JSON to file")
    p_lift.add_argument("--json", action="store_true")
    p_lift.set_defaults(func=cmd_lift)

    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = ap.parse_args(_normalize_box_argv(raw_argv))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
