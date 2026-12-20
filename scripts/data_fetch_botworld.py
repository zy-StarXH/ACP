#!/usr/bin/env python3
"""Download the public BotWorld ACP TerrainMotion asset into datasets/raw.

Uses the same anonymous gallery listing the BotWorld page uses. It does not
sign in, does not read user credentials, and does not write signed URLs or
API tokens to disk. Partial files resume with HTTP Range.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/root/gpufree-data/ACP")
ASSET_ID = "94201b8e-0cba-4bfb-86d0-95f1a5c3f291"
PAGE = f"https://botworld.enkeebot.com/asset/{ASSET_ID}"
API = "https://botworld.enkeebot.com"
DEST = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
MANIFEST = ROOT / "artifacts/phase0/dataset/download_manifest.json"
REPORT = ROOT / "artifacts/phase0/dataset/download_report.json"
CONFIG_JS = "https://botworld.enkeebot.com/apollo-dev-config.js"
UA = "ACP-phase0-data-check/1.0"
WORKERS = 12
GIB = 1024**3
# AGENTS.md keeps 5 GiB free. This task's download-plus-unpack ceiling is 12 GiB.
KEEP_FREE = 5 * GIB
TASK_BUDGET = 12 * GIB


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def project_running() -> None:
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text())
    status = state.get("status")
    if status in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
        fail(f"PROJECT_STATE status is {status}; refusing to download")


def free_bytes() -> int:
    return os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize


def request(url: str, method: str = "GET", body: dict | None = None, headers: dict | None = None, timeout: int = 60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"User-Agent": UA, **(headers or {})})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read(400).decode("utf-8", "replace")
        fail(f"HTTP {exc.code} {method} {url.split('?', 1)[0]} {detail[:180]}")


def public_token() -> str:
    with request(CONFIG_JS, timeout=30) as resp:
        text = resp.read().decode("utf-8", "replace")
    match = re.search(r'"VITE_API_TOKEN":"([^"]+)"', text)
    if not match:
        fail("BotWorld public page config has no API token")
    return match.group(1)


def api_json(token: str, url: str, method: str = "GET", body: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", "Content-Type": "application/json"}
    with request(url, method=method, body=body, headers=headers, timeout=90) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not payload.get("success"):
        fail(f"BotWorld API rejected {url}: {payload.get('message') or payload.get('code')}")
    return payload


def list_files(token: str) -> tuple[dict, list[dict]]:
    asset = api_json(token, f"{API}/api/assets/{ASSET_ID}")["data"]
    listed = api_json(token, f"{API}/api/download-asset", method="POST", body={"assetId": ASSET_ID})["data"]
    files = listed.get("files") or []
    if not files:
        fail("BotWorld returned no downloadable files")
    return asset, files


def remote_size(url: str) -> tuple[int, str | None]:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        content_range = resp.headers.get("Content-Range") or ""
        etag = resp.headers.get("ETag")
        resp.read(1)
    total = content_range.rsplit("/", 1)[-1]
    if not total.isdigit():
        fail("object size missing from Content-Range")
    return int(total), etag


def download_one(item: dict) -> dict:
    rel = item["path"]
    if rel.startswith("/") or ".." in Path(rel).parts:
        fail(f"unsafe relative path: {rel}")
    dest = DEST / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, etag = remote_size(item["url"])
    have = dest.stat().st_size if dest.exists() else 0
    if have > size:
        dest.unlink()
        have = 0
    if have == size and size > 0:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        return {"path": rel, "bytes": size, "sha256": digest, "etag": etag, "resumed": False, "skipped": True}
    headers = {"User-Agent": UA}
    mode = "wb"
    if have:
        headers["Range"] = f"bytes={have}-"
        mode = "ab"
    req = urllib.request.Request(item["url"], headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        if have and resp.status == 200:
            mode = "wb"
            have = 0
        elif have and resp.status != 206:
            fail(f"resume failed for {rel}: HTTP {resp.status}")
        with dest.open(mode) as handle:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                have += len(chunk)
    if have != size:
        fail(f"size mismatch for {rel}: got {have}, expected {size}")
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {"path": rel, "bytes": size, "sha256": digest, "etag": etag, "resumed": mode == "ab", "skipped": False}


def main() -> None:
    project_running()
    started = time.time()
    token = public_token()
    asset, files = list_files(token)
    if asset.get("visibility") != "public" or asset.get("usageBlocked"):
        fail(f"asset is not publicly usable: visibility={asset.get('visibility')} blocked={asset.get('usageBlocked')}")
    sizes = []
    errors = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(remote_size, item["url"]) for item in files]
        for item, fut in zip(files, futures):
            try:
                size, _etag = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{item['path']}: {type(exc).__name__}")
                continue
            sizes.append(size)
    if errors:
        fail("size probe failed: " + "; ".join(errors[:8]))
    total = sum(sizes)
    if total > TASK_BUDGET:
        fail(f"stored size {total} bytes exceeds the 12 GiB budget; not downloading")
    if free_bytes() < total + KEEP_FREE:
        fail(f"free space {free_bytes()} bytes cannot hold {total} bytes and keep 5 GiB")
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(download_one, item) for item in files]
        for done, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if done % 400 == 0 or done == len(futures):
                print(f"downloaded {done}/{len(futures)}", flush=True)
    rows.sort(key=lambda row: row["path"])
    got = sum(row["bytes"] for row in rows)
    if got != total or len(rows) != len(files):
        fail(f"manifest incomplete: {len(rows)} files, {got} bytes, expected {len(files)} files, {total} bytes")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"asset_id": ASSET_ID, "files": rows}, indent=2) + "\n")
    public = {
        "asset_id": ASSET_ID,
        "page": PAGE,
        "name": asset.get("name"),
        "license": asset.get("license"),
        "visibility": asset.get("visibility"),
        "usage_blocked": asset.get("usageBlocked"),
        "status": asset.get("status"),
        "category": asset.get("category"),
        "asset_domain": asset.get("assetDomain"),
        "parameters": asset.get("parameters"),
        "formats": asset.get("formats"),
        "tags": asset.get("tags"),
        "last_updated": asset.get("lastUpdated"),
        "downloads_reported": asset.get("downloads"),
        "file_count": len(rows),
        "stored_bytes": got,
        "stored_gib": got / GIB,
        "resumed_files": sum(1 for row in rows if row["resumed"]),
        "skipped_complete": sum(1 for row in rows if row["skipped"]),
        "dest": str(DEST),
        "sha256_manifest": str(MANIFEST),
        "elapsed_s": round(time.time() - started, 2),
        "accept_ranges": True,
    }
    REPORT.write_text(json.dumps(public, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: public[k] for k in ("file_count", "stored_bytes", "stored_gib", "license", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
