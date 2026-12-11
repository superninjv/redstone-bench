# redstone-bench — Agent Instructions

Canonical repo instructions (`CLAUDE.md` symlinks here).

## Documents to read at session start
- `direction.md` — standing goal and current milestone.
- `ledger.md` — append-only session log (append 3–5 lines before ending any session).
- `archive/README.md` — tombstones for failed or superseded approaches; read before proposing changes.

## Repo rules
- Zero hardcoded machine paths, hostnames, or user directories. All corpus/world paths come from CLI arguments or environment variables (`REDSTONE_CORPUS_DIR`, `REDSTONE_WORLD_DIR`).
- Keep core parsers and graph extractors dependency-light (Python standard library only for the core package) so the community can run them anywhere without heavy installs.
- Verify changes against real `.litematic` schematics and real `.mca` world chunks, not synthetic toy fixtures.
- Never approximate deep vanilla 1-gt physics in Python when ground truth is needed: static DRC handles structural checks; headless Fabric + Carpet handles cycle-accurate verification.
