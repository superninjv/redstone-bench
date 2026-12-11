// redstone-bench headless MC 26.3 verification oracle Scarpet harness.
// Loaded into <oracle_world>/scripts/oracle.sc; driven over RCON by redstone_bench/oracle.py.
// Runs inside the real Java Edition server so QC, hopper hashing, instant rails, and water physics
// execute with 100% vanilla fidelity.

__config() -> {
    'scope' -> 'global',
    'stay_loaded' -> true,
    'commands' -> {
        '' -> 'cmd_status',
        'tick' -> 'cmd_tick',
        'clear' -> 'cmd_clear',
        'paste' -> 'cmd_paste',
        'inject' -> 'cmd_inject',
        'snapshot' -> 'cmd_snapshot',
        'sprint' -> 'cmd_sprint'
    }
};

cmd_status() -> print('redstone-bench oracle ready');
cmd_tick() -> print(str(tick_time()));

_do_freeze() -> (
    run('tick freeze');
    write_file('oracle_sprint_done', 'shared_json', {'done' -> true, 'tick' -> tick_time()});
);

// Run an exact N-tick uncapped sprint and re-freeze on exact tick t0 + N.
cmd_sprint() -> (
    req = read_file('oracle_sprint_req', 'shared_json');
    if(req == null, print('ERR: missing oracle_sprint_req.json'); return());
    n = number(req:'ticks');
    write_file('oracle_sprint_done', 'shared_json', {'done' -> false, 'start_tick' -> tick_time(), 'target_ticks' -> n});
    schedule(n, '_do_freeze');
    run(str('tick sprint %d', n));
    print(str('sprinting=%d start=%d', n, tick_time()))
);

_clear_box(x1, y1, z1, x2, y2, z2) -> (
    min_x = min(x1, x2); max_x = max(x1, x2);
    min_y = min(y1, y2); max_y = max(y1, y2);
    min_z = min(z1, z2); max_z = max(z1, z2);

    run(str('forceload add %d %d %d %d', min_x - 16, min_z - 16, max_x + 16, max_z + 16));

    cleared = 0;
    without_updates(
        volume(min_x, min_y, min_z, max_x, max_y, max_z,
            if(!air(_),
                set(_, 'air');
                cleared += 1
            )
        )
    );

    cx = (min_x + max_x) / 2;
    cy = (min_y + max_y) / 2;
    cz = (min_z + max_z) / 2;
    rx = (max_x - min_x) / 2 + 6;
    ry = (max_y - min_y) / 2 + 6;
    rz = (max_z - min_z) / 2 + 6;
    removed_ents = 0;
    for(entity_area('*', cx, cy, cz, rx, ry, rz),
        if(_~'type' != 'player',
            modify(_, 'remove');
            removed_ents += 1
        )
    );

    str('cleared=%d entities=%d', cleared, removed_ents)
);

cmd_clear() -> (
    req = read_file('oracle_clear', 'shared_json');
    if(req == null, print('ERR: missing oracle_clear.json'); return());
    b = req:'box';
    print(_clear_box(b:0, b:1, b:2, b:3, b:4, b:5))
);

// Paste a two-pass JSON schematic manifest from world/scripts/shared/oracle_paste.json.
// Pass 1 places solid/structural blocks; Pass 2 places attached/redstone/containers/fluids with NBT.
cmd_paste() -> (
    data = read_file('oracle_paste', 'shared_json');
    if(data == null, print('ERR: missing oracle_paste.json'); return());

    orig = data:'origin';
    sz = data:'size';
    ox = orig:0; oy = orig:1; oz = orig:2;
    sx = sz:0;   sy = sz:1;   sz_i = sz:2;

    _clear_box(ox, oy, oz, ox + sx - 1, oy + sy - 1, oz + sz_i - 1);

    pasted = 0;
    without_updates(
        for(data:'pass1',
            b = _;
            if(b:4 != null,
                set(ox + b:0, oy + b:1, oz + b:2, b:3, b:4),
                set(ox + b:0, oy + b:1, oz + b:2, b:3)
            );
            pasted += 1
        );
        for(data:'pass2',
            b = _;
            if(b:4 != null,
                set(ox + b:0, oy + b:1, oz + b:2, b:3, b:4),
                set(ox + b:0, oy + b:1, oz + b:2, b:3)
            );
            pasted += 1
        )
    );

    spawned = 0;
    if(data:'entities' != null,
        for(data:'entities',
            e = _;
            if(e:'nbt' != null,
                spawn(e:'id', ox + e:'pos':0, oy + e:'pos':1, oz + e:'pos':2, e:'nbt'),
                spawn(e:'id', ox + e:'pos':0, oy + e:'pos':1, oz + e:'pos':2)
            );
            spawned += 1
        )
    );

    print(str('pasted=%d entities=%d tick=%d', pasted, spawned, tick_time()))
);

// Inject test items into input containers and/or spawn item entities in water streams.
cmd_inject() -> (
    data = read_file('oracle_inject', 'shared_json');
    if(data == null, print('ERR: missing oracle_inject.json'); return());

    slots_set = 0;
    if(data:'containers' != null,
        for(data:'containers',
            c = _;
            p = c:'pos';
            for(c:'items',
                it = _;
                inventory_set(p:0, p:1, p:2, it:'slot', it:'count', it:'id');
                slots_set += 1
            )
        )
    );

    ents_spawned = 0;
    if(data:'item_entities' != null,
        for(data:'item_entities',
            ie = _;
            p = ie:'pos';
            nbt = str('{Item:{id:"%s",count:%d},PickupDelay:0s}', ie:'id', ie:'count');
            spawn('item', p:0, p:1, p:2, nbt);
            ents_spawned += 1
        )
    );

    print(str('slots=%d item_entities=%d tick=%d', slots_set, ents_spawned, tick_time()))
);

// Snapshot every container inventory and loose item entity in the volume to shared JSON.
cmd_snapshot() -> (
    req = read_file('oracle_snap_req', 'shared_json');
    if(req == null, print('ERR: missing oracle_snap_req.json'); return());
    b = req:'box';
    out_name = req:'out';
    if(out_name == null, out_name = 'oracle_snap_out');

    min_x = min(b:0, b:3); max_x = max(b:0, b:3);
    min_y = min(b:1, b:4); max_y = max(b:1, b:4);
    min_z = min(b:2, b:5); max_z = max(b:2, b:5);

    containers = [];
    volume(min_x, min_y, min_z, max_x, max_y, max_z,
        blk = _;
        bx = _x; by = _y; bz = _z;
        bname = str(blk);
        sz = inventory_size(bx, by, bz);
        // Skip the 'right' half ONLY when Minecraft merges both halves into a 54-slot double chest
        if((bname == 'chest' || bname == 'trapped_chest') && sz == 54 && block_state(blk, 'type') == 'right',
            continue()
        );
        if(sz != null && sz > 0,
            items = [];
            loop(sz,
                slot = _;
                entry = inventory_get(bx, by, bz, slot);
                if(entry != null,
                    items += {'slot' -> slot, 'id' -> entry:0, 'count' -> entry:1}
                )
            );
            containers += {
                'pos' -> [bx, by, bz],
                'block' -> bname,
                'slots' -> sz,
                'items' -> items
            }
        )
    );

    cx = (min_x + max_x) / 2;
    cy = (min_y + max_y) / 2;
    cz = (min_z + max_z) / 2;
    rx = (max_x - min_x) / 2 + 6;
    ry = (max_y - min_y) / 2 + 6;
    rz = (max_z - min_z) / 2 + 6;
    loose_items = [];
    for(entity_area('item', cx, cy, cz, rx, ry, rz),
        it = _~'item';
        if(it != null,
            loose_items += {
                'pos' -> [round(_~'x' * 100) / 100, round(_~'y' * 100) / 100, round(_~'z' * 100) / 100],
                'id' -> it:0,
                'count' -> it:1
            }
        )
    );

    out = {
        'tick' -> tick_time(),
        'container_count' -> length(containers),
        'containers' -> containers,
        'loose_item_count' -> length(loose_items),
        'loose_items' -> loose_items
    };
    write_file(out_name, 'shared_json', out);
    print(str('containers=%d loose=%d tick=%d', length(containers), length(loose_items), tick_time()))
);
