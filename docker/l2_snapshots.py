"""The Layer-2 index as GitHub release files, restored in minutes.

Embedding the corpus for Layer 2 (chunks_raw, chunks_ctx) takes about four
hours on the FAU gateway. Instead, the collections of the evaluation runs are
published as Qdrant snapshots, zstd-compressed and cut into parts below
GitHub's 2 GiB limit per release file:

  <collection>.snapshot.zst.<NN>

config/l2_snapshots.json (the manifest) lists the release, the parts and a
SHA-256 for every part and for each whole snapshot.

  python docker/l2_snapshots.py make --tag l2-index-v1 [--out dist/l2-index-v1]
      maintainer: snapshot the collections of L2_QDRANT_URL (default
      http://127.0.0.1:6343), compress, split and write the manifest; then
      upload the parts to the GitHub release <tag>
  python docker/l2_snapshots.py restore [--url URL] [collection ...]
      download (resumable), verify, decompress and restore into URL; this is
      what docker/build_layer2.py does on first start

A restored collection is identical to the original: on 2026-12-17, the
restored chunks_raw returned the same top-10 ids and scores as the original
in 16 of 16 dense (MaxSim) and BM25 searches, with zero score difference.

Disk: the parts and one decompressed snapshot are kept in the work directory
(L2_SNAPSHOT_DIR, default <CHAT_STATE_DIR>/l2_snapshots) until the collection
is restored; peak about 12 GB beyond the final index for chunks_ctx.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "config" / "l2_snapshots.json"
GITHUB_REPO = "ritwik-ghosh09/Ontology-Guided-Agentic-RAG"
COLLECTIONS = ("chunks_raw", "chunks_ctx")
PART_BYTES = 1900 * 1024 ** 2          # < 2 GiB per GitHub release file
ZSTD_LEVEL = 10
CHUNK = 4 * 1024 ** 2
DOWNLOAD_ATTEMPTS = 6


def _print(msg: str) -> None:
    print(msg, flush=True)


def _gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def default_work_dir() -> Path:
    if os.getenv("L2_SNAPSHOT_DIR"):
        return Path(os.environ["L2_SNAPSHOT_DIR"])
    state = Path(os.getenv("CHAT_STATE_DIR") or REPO / ".chat-state")
    return state / "l2_snapshots"


def _headers(api_key: str | None) -> dict:
    return {"api-key": api_key} if api_key else {}


def exact_points(url: str, name: str, api_key: str | None = None) -> int:
    """Exact point count. The collection info's points_count is approximate:
    it can include overwritten point versions (chunks_ctx reported 474,044
    for 471,594 points)."""
    import httpx

    r = httpx.post(f"{url}/collections/{name}/points/count",
                   json={"exact": True}, headers=_headers(api_key), timeout=300)
    r.raise_for_status()
    return int(r.json()["result"]["count"])


# --------------------------------------------------------------------------- #
# maintainer: snapshot -> compressed parts + manifest
# --------------------------------------------------------------------------- #
class _PartWriter:
    """File-like sink that cuts a byte stream into numbered part files and
    hashes each part."""

    def __init__(self, out: Path, prefix: str, part_bytes: int):
        self.out, self.prefix, self.limit = out, prefix, part_bytes
        self.parts: list[dict] = []
        self._fh = None
        self._hash = None
        self._size = 0

    def _open(self) -> None:
        name = f"{self.prefix}.{len(self.parts):02d}"
        self._fh = open(self.out / name, "wb")
        self._hash = hashlib.sha256()
        self._size = 0
        self.parts.append({"name": name})

    def _close_part(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self.parts[-1].update(bytes=self._size, sha256=self._hash.hexdigest())
            self._fh = None

    def write(self, data) -> int:
        view = memoryview(data)
        while view:
            if self._fh is None or self._size == self.limit:
                self._close_part()
                self._open()
            take = min(len(view), self.limit - self._size)
            self._fh.write(view[:take])
            self._hash.update(view[:take])
            self._size += take
            view = view[take:]
        return len(data)

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        self._close_part()


def make(url: str, tag: str, out: Path, names=COLLECTIONS,
         api_key: str | None = None, manifest_path: Path = MANIFEST,
         log: Callable[[str], None] = _print) -> dict:
    import httpx
    import zstandard

    out.mkdir(parents=True, exist_ok=True)
    hdr = _headers(api_key)
    version = httpx.get(f"{url}/", headers=hdr, timeout=30).json().get("version")
    manifest = {
        "release": tag,
        "base_url": f"https://github.com/{GITHUB_REPO}/releases/download/{tag}",
        "qdrant_version": version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "format": "Qdrant collection snapshot, zstd-compressed, split into "
                  "parts; concatenate the parts in order and decompress",
        "collections": {},
    }
    for name in names:
        t0 = time.time()
        points = exact_points(url, name, api_key)
        r = httpx.post(f"{url}/collections/{name}/snapshots",
                       params={"wait": "true"}, headers=hdr, timeout=None)
        r.raise_for_status()
        snap = r.json()["result"]
        log(f"{name}: snapshot {snap['name']} ({_gb(snap['size'])}) in "
            f"{time.time() - t0:.0f}s")
        try:
            raw_hash = hashlib.sha256()
            raw_size = 0
            sink = _PartWriter(out, f"{name}.snapshot.zst", PART_BYTES)
            cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL, threads=-1)
            with httpx.stream("GET", f"{url}/collections/{name}/snapshots/"
                              f"{snap['name']}", headers=hdr,
                              timeout=None) as resp:
                resp.raise_for_status()
                with cctx.stream_writer(sink, closefd=False) as zw:
                    for chunk in resp.iter_bytes(CHUNK):
                        raw_hash.update(chunk)
                        raw_size += len(chunk)
                        zw.write(chunk)
            sink.close()
        finally:
            httpx.delete(f"{url}/collections/{name}/snapshots/{snap['name']}",
                         headers=hdr, timeout=120)
        if raw_size != snap["size"] or (snap.get("checksum") and
                                        snap["checksum"] != raw_hash.hexdigest()):
            raise SystemExit(f"{name}: snapshot download does not match the "
                             f"server's size/checksum")
        manifest["collections"][name] = {
            "points": points,
            "snapshot": {"name": f"{name}.snapshot", "bytes": raw_size,
                         "sha256": raw_hash.hexdigest()},
            "parts": sink.parts,
        }
        packed = sum(p["bytes"] for p in sink.parts)
        log(f"{name}: {len(sink.parts)} parts, {_gb(packed)} compressed, "
            f"{time.time() - t0:.0f}s in all")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"manifest: {manifest_path}")
    return manifest


# --------------------------------------------------------------------------- #
# consumer: parts -> snapshot -> restored collection
# --------------------------------------------------------------------------- #
class _Concat:
    """Read a list of files as one stream (the zstd parts in order)."""

    def __init__(self, paths: list[Path]):
        self._paths = list(paths)
        self._fh = None

    def read(self, n: int = -1) -> bytes:
        while True:
            if self._fh is None:
                if not self._paths:
                    return b""
                self._fh = open(self._paths.pop(0), "rb")
            data = self._fh.read(n if n and n > 0 else CHUNK)
            if data:
                return data
            self._fh.close()
            self._fh = None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._paths = []


def _download(url: str, part: dict, dst: Path, label: str,
              log: Callable[[str], None]) -> None:
    """Download one part with resume (HTTP Range) and verify its SHA-256."""
    import httpx

    if dst.exists() and dst.stat().st_size == part["bytes"]:
        if sha256_file(dst) == part["sha256"]:
            log(f"{label}: already downloaded")
            return
        dst.unlink()
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        have = dst.stat().st_size if dst.exists() else 0
        if have > part["bytes"]:
            dst.unlink()
            have = 0
        try:
            if have < part["bytes"]:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with httpx.stream("GET", url, headers=headers,
                                  follow_redirects=True,
                                  timeout=httpx.Timeout(60, read=300)) as r:
                    if r.status_code == 200 and have:
                        have = 0                 # server ignored the range
                    elif r.status_code not in (200, 206):
                        r.raise_for_status()
                    t0 = last = time.time()
                    start = have
                    with open(dst, "ab" if have else "wb") as fh:
                        for chunk in r.iter_bytes(CHUNK):
                            fh.write(chunk)
                            have += len(chunk)
                            now = time.time()
                            if now - last >= 15:
                                rate = (have - start) / max(now - t0, 1e-6)
                                log(f"{label}: {_gb(have)} of "
                                    f"{_gb(part['bytes'])} ({rate / 1e6:.0f} MB/s)")
                                last = now
            if dst.stat().st_size == part["bytes"] and \
                    sha256_file(dst) == part["sha256"]:
                log(f"{label}: {_gb(part['bytes'])} downloaded, checksum ok")
                return
            log(f"{label}: checksum mismatch, downloading again")
            dst.unlink()
        except (httpx.HTTPError, OSError) as exc:
            log(f"{label}: download interrupted ({exc}); retry "
                f"{attempt}/{DOWNLOAD_ATTEMPTS}")
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"{label}: download failed after "
                       f"{DOWNLOAD_ATTEMPTS} attempts ({url})")


def restore(qdrant_url: str, name: str, manifest: dict | None = None,
            work: Path | None = None, base_url: str | None = None,
            api_key: str | None = None,
            log: Callable[[str], None] = _print) -> int:
    """Restore collection ``name`` from the release; returns its points."""
    import httpx
    import zstandard

    manifest = manifest or load_manifest()
    if not manifest or name not in manifest.get("collections", {}):
        raise RuntimeError(f"no release snapshot listed for {name}")
    spec = manifest["collections"][name]
    base = (base_url or os.getenv("L2_SNAPSHOT_BASE_URL")
            or manifest["base_url"]).rstrip("/")
    work = work or default_work_dir()
    work.mkdir(parents=True, exist_ok=True)
    snap = work / spec["snapshot"]["name"]
    t0 = time.time()

    have_snapshot = (snap.exists()
                     and snap.stat().st_size == spec["snapshot"]["bytes"]
                     and sha256_file(snap) == spec["snapshot"]["sha256"])
    if not have_snapshot:
        total = sum(p["bytes"] for p in spec["parts"])
        log(f"{name}: downloading {len(spec['parts'])} parts, {_gb(total)} "
            f"({manifest['release']})")
        paths = []
        for i, part in enumerate(spec["parts"], 1):
            dst = work / part["name"]
            _download(f"{base}/{part['name']}", part, dst,
                      f"{name} part {i}/{len(spec['parts'])}", log)
            paths.append(dst)
        log(f"{name}: decompressing")
        h = hashlib.sha256()
        tmp = snap.with_suffix(".snapshot.tmp")
        reader = zstandard.ZstdDecompressor().stream_reader(
            _Concat(paths), read_across_frames=True)
        with open(tmp, "wb") as out:
            while chunk := reader.read(CHUNK):
                h.update(chunk)
                out.write(chunk)
        reader.close()
        if h.hexdigest() != spec["snapshot"]["sha256"]:
            tmp.unlink(missing_ok=True)
            for p in paths:
                p.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: decompressed snapshot fails its "
                               f"checksum; parts removed, run again")
        tmp.replace(snap)
        for p in paths:                          # free the disk before upload
            p.unlink(missing_ok=True)

    log(f"{name}: restoring into Qdrant ({_gb(snap.stat().st_size)})")
    with open(snap, "rb") as fh:
        r = httpx.post(f"{qdrant_url}/collections/{name}/snapshots/upload",
                       params={"priority": "snapshot", "wait": "true"},
                       headers=_headers(api_key),
                       files={"snapshot": (snap.name, fh,
                                           "application/octet-stream")},
                       timeout=httpx.Timeout(60, read=None, write=None))
    if r.status_code >= 400:
        raise RuntimeError(f"{name}: Qdrant refused the snapshot: "
                           f"{r.status_code} {r.text[:300]}")
    snap.unlink(missing_ok=True)                 # Qdrant holds its own copy
    points = exact_points(qdrant_url, name, api_key)
    if points < spec["points"]:
        raise RuntimeError(f"{name}: {points} points after the restore, "
                           f"{spec['points']} expected")
    log(f"{name}: restored, {points} points, {time.time() - t0:.0f}s")
    return points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="collections -> release parts + manifest")
    mk.add_argument("--tag", required=True, help="GitHub release tag")
    mk.add_argument("--out", type=Path, default=None,
                    help="output directory (default dist/<tag>)")
    mk.add_argument("collections", nargs="*", default=list(COLLECTIONS))
    rs = sub.add_parser("restore", help="release parts -> collections")
    rs.add_argument("collections", nargs="*", default=list(COLLECTIONS))
    for p in (mk, rs):
        p.add_argument("--url", default=os.getenv("L2_QDRANT_URL")
                       or "http://127.0.0.1:6343")
        p.add_argument("--api-key", default=os.getenv("L2_QDRANT_API_KEY") or None)
    args = ap.parse_args()
    url = args.url.rstrip("/")
    if args.cmd == "make":
        make(url, args.tag, args.out or REPO / "dist" / args.tag,
             args.collections, api_key=args.api_key)
    else:
        for name in args.collections:
            restore(url, name, api_key=args.api_key)


if __name__ == "__main__":
    sys.exit(main())
