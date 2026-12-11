"""Polite, resumable mirror of public MineMev (minemev.com) TMC schematics & metadata.

Uses MineMev's public sitemap.xml (robots.txt Allow: /) and unauthenticated /api/v2/
endpoints with configurable rate limiting, resume support, and SHA-256 deduplication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any

USER_AGENT = "redstone-bench-research/0.1 (+https://github.com)"
DEFAULT_SITEMAPS = (
    "https://www.minemev.com/sitemap-posts.xml",
    "https://www.minemev.com/sitemap-external.xml",
)
POST_URL_RE = re.compile(r"https://www\.minemev\.com/p/([^/]+)/([^/]+)/?")


def _http_get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._\-]+", "_", name.strip())
    return cleaned[:160] or "schematic.litematic"


def collect_post_ids(sitemaps: tuple[str, ...]) -> list[tuple[str, str]]:
    """Fetch vendor/uuid pairs from MineMev's public XML sitemaps."""
    seen: set[tuple[str, str]] = set()
    posts: list[tuple[str, str]] = []
    for sm in sitemaps:
        xml = _http_get(sm).decode("utf-8", errors="ignore")
        for loc in re.findall(r"<loc>([^<]+)</loc>", xml):
            m = POST_URL_RE.match(loc.strip())
            if m:
                key = (m.group(1), m.group(2))
                if key not in seen:
                    seen.add(key)
                    posts.append(key)
    return posts


def mirror_minemev(
    out_dir: str,
    delay_sec: float = 0.35,
    limit: int | None = None,
    existing_corpus_dir: str | None = None,
) -> None:
    os.makedirs(os.path.join(out_dir, "schematics"), exist_ok=True)
    meta_path = os.path.join(out_dir, "posts.jsonl")
    done_path = os.path.join(out_dir, "completed_ids.txt")

    completed: set[str] = set()
    if os.path.exists(done_path):
        with open(done_path) as f:
            completed = {line.strip() for line in f if line.strip()}

    # Pre-load SHA-256 hashes already on disk so we never store duplicate binaries
    known_shas: set[str] = set()
    scan_dirs = [os.path.join(out_dir, "schematics")]
    if existing_corpus_dir and os.path.isdir(existing_corpus_dir):
        scan_dirs.append(existing_corpus_dir)
    for d in scan_dirs:
        for root, _, fnames in os.walk(d):
            for fn in fnames:
                if fn.endswith((".litematic", ".schem", ".schematic", ".nbt")):
                    fp = os.path.join(root, fn)
                    try:
                        with open(fp, "rb") as fh:
                            known_shas.add(hashlib.sha256(fh.read()).hexdigest())
                    except OSError:
                        pass

    posts = collect_post_ids(DEFAULT_SITEMAPS)
    if limit is not None:
        posts = posts[:limit]
    print(f"MineMev sitemap posts: {len(posts)} | already completed: {len(completed)} | known shas: {len(known_shas)}", flush=True)

    fetched_posts = 0
    saved_files = 0
    dup_files = 0
    errors = 0

    with open(meta_path, "a") as meta_f, open(done_path, "a") as done_f:
        for idx, (vendor, uuid) in enumerate(posts, 1):
            key = f"{vendor}/{uuid}"
            if key in completed:
                continue
            try:
                det_raw = _http_get(f"https://www.minemev.com/api/v2/details/{vendor}/{uuid}/")
                details: dict[str, Any] = json.loads(det_raw.decode("utf-8", errors="replace"))
                time.sleep(delay_sec)

                files_raw = _http_get(f"https://www.minemev.com/api/v2/files/{vendor}/{uuid}/")
                file_list: list[dict[str, Any]] = json.loads(files_raw.decode("utf-8", errors="replace"))
                time.sleep(delay_sec)

                saved_for_post: list[dict[str, Any]] = []
                for finfo in file_list:
                    dl_url = finfo.get("file") or ""
                    fname = finfo.get("default_file_name") or os.path.basename(dl_url) or "file.litematic"
                    ext = os.path.splitext(fname)[1].lower()
                    ftype = (finfo.get("file_type") or "").lower()
                    # Keep schematic files (.litematic, .schem, .schematic, .nbt) and skip giant unrelated zips/images
                    if ext not in (".litematic", ".schem", ".schematic", ".nbt") and ftype != "litematic":
                        continue
                    if not dl_url.startswith("http"):
                        continue
                    blob = _http_get(dl_url, timeout=45)
                    time.sleep(delay_sec)
                    sha = hashlib.sha256(blob).hexdigest()
                    if sha in known_shas:
                        dup_files += 1
                        saved_for_post.append({"filename": fname, "sha256": sha[:16], "duplicate": True})
                        continue
                    known_shas.add(sha)
                    out_name = f"{vendor}_{uuid[:8]}_{_safe_filename(fname)}"
                    if not os.path.splitext(out_name)[1]:
                        out_name += ".litematic"
                    out_fp = os.path.join(out_dir, "schematics", out_name)
                    with open(out_fp, "wb") as fh:
                        fh.write(blob)
                    saved_files += 1
                    saved_for_post.append({
                        "filename": out_name,
                        "orig_name": fname,
                        "sha256": sha[:16],
                        "bytes": len(blob),
                        "versions": finfo.get("versions", []),
                        "verified": finfo.get("is_verified"),
                    })

                rec = {
                    "vendor": vendor,
                    "uuid": uuid,
                    "title": details.get("post_name"),
                    "creators": details.get("creators") or details.get("User"),
                    "tags": details.get("tags", []),
                    "versions": details.get("versions", []),
                    "published_at": details.get("published_at"),
                    "downloads": details.get("downloads"),
                    "yt_link": details.get("yt_link"),
                    "description": details.get("description_md") or details.get("description") or "",
                    "files": saved_for_post,
                }
                meta_f.write(json.dumps(rec) + "\n")
                meta_f.flush()
                done_f.write(key + "\n")
                done_f.flush()
                completed.add(key)
                fetched_posts += 1

                if fetched_posts % 25 == 0:
                    print(
                        f"[{idx}/{len(posts)}] posts={fetched_posts} saved_files={saved_files} dups={dup_files} errors={errors}",
                        flush=True,
                    )
            except urllib.error.HTTPError as e:
                errors += 1
                if e.code in (404, 410):
                    # Permanently gone; mark done so retries don't stall on 404s
                    done_f.write(key + "\n")
                    done_f.flush()
                elif e.code == 429:
                    print(f"Rate limited (429) at {key}; backing off 15s...", file=sys.stderr, flush=True)
                    time.sleep(15)
                else:
                    print(f"HTTP {e.code} on {key}", file=sys.stderr, flush=True)
                    time.sleep(2)
            except Exception as e:
                errors += 1
                print(f"ERR on {key}: {e}", file=sys.stderr, flush=True)
                time.sleep(2)

    print(
        f"Done! posts_fetched={fetched_posts} saved_files={saved_files} dups={dup_files} errors={errors}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Mirror public MineMev TMC schematics politely")
    ap.add_argument("--out-dir", required=True, help="Output directory for posts.jsonl and schematics/")
    ap.add_argument("--delay", type=float, default=0.35, help="Seconds to sleep between HTTP requests")
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on posts to fetch (for testing)")
    ap.add_argument("--dedup-against", default=None, help="Optional existing schematic corpus dir for SHA-256 dedup")
    args = ap.parse_args()
    mirror_minemev(args.out_dir, delay_sec=args.delay, limit=args.limit, existing_corpus_dir=args.dedup_against)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
