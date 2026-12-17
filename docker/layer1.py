"""Layer 1 as files of the repository, so that no Qdrant Cloud access is needed.

Layer 1 is what the chat reads from the Qdrant collections

  descriptions        one jina-embeddings-v3 vector per corpus file (3,337)
  metatheme_concepts  the concept vectors of the ontology (243; dense, dense_de)

Both are stored in data/layer1/:

  <collection>.points.jsonl.gz   one JSON line per point: id, named vectors,
                                 payload
  <collection>.config.json       point count, vector parameters, HNSW config,
                                 payload indexes

  python docker/layer1.py export [--out data/layer1]
      maintainer: read-only scroll of the collections at QDRANT_URL (the
      Qdrant Cloud cluster of the evaluation runs) into the files
  python docker/layer1.py load [--url URL] [--force]
      create the collections at URL (default L2_QDRANT_URL, else
      http://127.0.0.1:6343) from the files; complete ones are skipped

docker/build_layer2.py runs the load step on first start, and
docker-compose.yml points the chat's QDRANT_URL at that Qdrant. A copy loaded
from these files answers like the Cloud collections: on 2026-12-17, 45 of 45
top-20 searches had the same ids in the same order (score differences up to
1.2e-7), and concept_scores() and description_matrix() returned the same
values.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data" / "layer1"
COLLECTIONS = ("descriptions", "metatheme_concepts")
BATCH = 256


def _print(msg: str) -> None:
    print(msg, flush=True)


def expected_points(name: str, src: Path = DATA_DIR) -> int:
    return int(json.loads((src / f"{name}.config.json").read_text())["points_count"])


def is_complete(client, name: str, src: Path = DATA_DIR) -> bool:
    if not client.collection_exists(name):
        return False
    return client.count(name, exact=True).count == expected_points(name, src)


def export(client, out: Path = DATA_DIR, names=COLLECTIONS,
           log: Callable[[str], None] = _print) -> None:
    """Scroll every point of ``names`` (vectors + payload) into ``out``.
    Only reads from the source Qdrant."""
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.time()
        info = client.get_collection(name)
        cfg = {
            "collection": name,
            "points_count": info.points_count,
            "config": info.config.model_dump(mode="json"),
            "payload_schema": {k: v.model_dump(mode="json")
                               for k, v in (info.payload_schema or {}).items()},
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        n, offset = 0, None
        with gzip.open(out / f"{name}.points.jsonl.gz", "wt",
                       encoding="utf-8") as fh:
            while True:
                points, offset = client.scroll(name, limit=500, offset=offset,
                                               with_vectors=True,
                                               with_payload=True)
                for p in points:
                    vec = p.vector if isinstance(p.vector, dict) else {"": p.vector}
                    fh.write(json.dumps({"id": p.id, "vector": vec,
                                         "payload": p.payload},
                                        ensure_ascii=False) + "\n")
                    n += 1
                if offset is None:
                    break
        if n != info.points_count:
            raise SystemExit(f"{name}: exported {n} of {info.points_count} points")
        (out / f"{name}.config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        log(f"{name}: {n} points exported in {time.time() - t0:.1f}s")


def load(client, src: Path = DATA_DIR, names=COLLECTIONS, force: bool = False,
         log: Callable[[str], None] = _print) -> None:
    """(Re)create ``names`` from ``src`` unless they are complete already."""
    from qdrant_client import models

    for name in names:
        if not force and is_complete(client, name, src):
            log(f"Layer 1 {name}: complete ({expected_points(name, src)} points)")
            continue
        t0 = time.time()
        cfg = json.loads((src / f"{name}.config.json").read_text())
        params = cfg["config"]["params"]
        hnsw = cfg["config"]["hnsw_config"]
        vectors = {
            vname: models.VectorParams(size=v["size"],
                                       distance=models.Distance(v["distance"]),
                                       on_disk=v.get("on_disk"))
            for vname, v in params["vectors"].items()
        }
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(
            name, vectors_config=vectors,
            on_disk_payload=params.get("on_disk_payload"),
            hnsw_config=models.HnswConfigDiff(
                m=hnsw["m"], ef_construct=hnsw["ef_construct"],
                full_scan_threshold=hnsw["full_scan_threshold"],
                on_disk=hnsw.get("on_disk")),
        )
        for field, spec in cfg["payload_schema"].items():
            client.create_payload_index(
                name, field, models.PayloadSchemaType(spec["data_type"]))
        batch, n = [], 0
        with gzip.open(src / f"{name}.points.jsonl.gz", "rt",
                       encoding="utf-8") as fh:
            for line in fh:
                p = json.loads(line)
                vec = p["vector"]
                batch.append(models.PointStruct(
                    id=p["id"], vector=vec[""] if list(vec) == [""] else vec,
                    payload=p["payload"]))
                if len(batch) == BATCH:
                    client.upsert(name, batch, wait=True)
                    n += len(batch)
                    batch = []
        if batch:
            client.upsert(name, batch, wait=True)
            n += len(batch)
        if not is_complete(client, name, src):
            raise SystemExit(f"Layer 1 {name}: {n} points loaded, "
                             f"{expected_points(name, src)} expected")
        log(f"Layer 1 {name}: {n} points loaded in {time.time() - t0:.1f}s")


def main() -> None:
    from qdrant_client import QdrantClient

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="Qdrant (QDRANT_URL) -> data/layer1/")
    ex.add_argument("--out", type=Path, default=DATA_DIR)
    ld = sub.add_parser("load", help="data/layer1/ -> Qdrant")
    ld.add_argument("--url", default=os.getenv("L2_QDRANT_URL")
                    or "http://127.0.0.1:6343")
    ld.add_argument("--api-key", default=os.getenv("L2_QDRANT_API_KEY") or None)
    ld.add_argument("--force", action="store_true",
                    help="reload collections that are complete already")
    args = ap.parse_args()

    if args.cmd == "export":
        try:
            from dotenv import load_dotenv

            load_dotenv(REPO / ".env")
        except ImportError:
            pass
        client = QdrantClient(url=os.environ["QDRANT_URL"],
                              api_key=os.getenv("QDRANT_API_KEY") or None,
                              timeout=120)
        export(client, args.out)
    else:
        client = QdrantClient(url=args.url, api_key=args.api_key, timeout=120)
        load(client, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
