"""Translate all English meta-theme definitions to German (definition_de).

242 of the 243 v3 nodes carry an English ``definition``; this script
translates each one into idiomatic German and stores ``definition_de`` (+ its
provenance ``definition_de_source``) alongside the existing ``concept_de`` /
``alternatives_de`` — in Neo4j (:MetaTheme), in
visualization/concept_pipeline/out/v3_nodes.json (enrichment in place), and in
the Qdrant ``metatheme_concepts`` payloads.

Dispatch (user directive 2026-10-02) — NO Cerebras, no FauLlmApi failover
chain (its plain ``gpt-oss-120b`` lane is cerebras-first and its nvidia
provider holds one key only). Direct OpenAI-compatible clients, 5 lanes:

  * Tier 1  ``fau``      FAU gateway ``gpt-oss-120b``            capacity 16
  * Tier 2  ``nv1..nv4`` NVIDIA ``nemotron-3-ultra-550b-a55b``   capacity 8/key
                         (one lane per NVIDIA_API_KEY{,2,3,4}; 40 RPM gate each)
  * last resort          NVIDIA ``riva-translate-4b-instruct-v2`` — only after
                         an item failed on every tier-1/2 lane

Routing is NOT round robin: ``LaneRouter`` picks the healthy lane with free
capacity minimizing ``(sent/capacity, in_flight/capacity, tier)`` — least
usage first (the initial idle wave spreads capacity-proportionally), then
least busy (slow nemotron lanes hold their slots, so fast FAU absorbs more),
tier as the final tie-break. Per-lane breakers: 429 Retry-After -> cooldown
for that window; 3 consecutive timeouts/5xx -> 60 s cooldown; a cooled lane is
excluded so load shifts automatically.

Probe (2026-10-02, one definition): FAU gpt-oss-120b 2.2 s / excellent;
nemotron-3-ultra 23 s / excellent; riva-4b-v2 1.6 s / good with minor grammar
slips; kimi-k3 + deepseek-v4.1-flash (NIM free) timed out at 240 s.

Embedding phase: the German-only text ``concept_de`` + ``definition_de`` +
``alternatives_de`` is embedded with the local jina-v3 DenseEmbedder (passage
task) and stored as the named vector ``dense_de`` on the ``metatheme_concepts``
points — the heterogeneous ``dense`` vector is left untouched (the retrieval
side scores against ``dense_de`` and falls back to ``dense`` per concept only
when English is measurably more relevant — see
agents/graph_retriever_agent.concept_scores).

Run:
    .venv/bin/python scripts/translate_definitions_de.py            # all phases
    .venv/bin/python scripts/translate_definitions_de.py --translation-only
    .venv/bin/python scripts/translate_definitions_de.py --embed-only
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

V3_NODES_JSON = REPO_ROOT / "visualization/concept_pipeline/out/v3_nodes.json"
CHECKPOINT = REPO_ROOT / "scripts/_definition_de_checkpoint.json"
BACKUP_JSON = REPO_ROOT / "ingestion/checkpoints/metatheme_concepts_backup.json"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("translate_definitions_de")

FAU_BASE_URL = "https://hub.nhr.fau.de/api/llmgw/v1"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
FAU_MODEL = "gpt-oss-120b"
NEMOTRON_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
RIVA_MODEL = "nvidia/riva-translate-4b-instruct-v2"
NVIDIA_KEY_VARS = ("NVIDIA_API_KEY", "NVIDIA_API_KEY2", "NVIDIA_API_KEY3",
                   "NVIDIA_API_KEY4")

TRANSLATION_WORKERS = 48   # >= total lane capacity (16 + 4x8)
TRANSLATION_TEMPERATURE = 0.2
MAX_ATTEMPTS = 3           # tier-1/2 dispatches per item before riva
STREAK_THRESHOLD = 3
STREAK_COOLDOWN = 60.0


def _load_fau_module():
    """fau-llm-api.py as a module — only for its _SlidingWindowRateGate."""
    spec = importlib.util.spec_from_file_location(
        "fau_llm_api", REPO_ROOT / "fau-llm-api.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# German-marker audit (soft validation; mirrors translate_labels)
# --------------------------------------------------------------------------- #
_GERMAN_FUNCTION = {
    "der", "die", "das", "und", "von", "vom", "zur", "zum", "mit", "auf",
    "aus", "bei", "für", "über", "ist", "sind", "war", "wird", "werden",
    "wurde", "wurden", "hat", "haben", "ein", "eine", "einen", "einem",
    "einer", "eines", "des", "dem", "den", "als", "auch", "nicht", "nur",
    "oder", "aber", "wenn", "dass", "nach", "vor", "unter", "zwischen",
    "dieser", "diese", "dieses", "welche", "welcher", "noch", "schon",
    "sowie", "gegen", "man", "sich", "seine", "seiner", "seinem", "ihre",
    "ihrer", "keine", "kein", "im", "am", "beim",
}
_ENGLISH_FUNCTION = {
    "the", "of", "and", "or", "in", "on", "at", "to", "for", "with", "by",
    "from", "as", "a", "an", "is", "are", "its", "their", "about", "into",
}
_UNG_WHITELIST = {"young", "sung", "rung", "flung", "clung", "stung", "swung"}


def _german_marker_score(text: str) -> tuple[int, int, bool]:
    """Soft audit: (german markers, english markers, has umlaut)."""
    tokens = re.findall(r"\w+", text.lower())
    de = sum(
        1 for t in tokens
        if t in _GERMAN_FUNCTION
        or ("ung" in t and len(t) >= 5 and t not in _UNG_WHITELIST)
    )
    en = sum(1 for t in tokens if t in _ENGLISH_FUNCTION)
    return de, en, any(c in "äöüÄÖÜß" for c in text)


# English place/event names that must appear as German exonyms
_ENGLISH_LEFTOVERS = re.compile(
    r"\b(Vienna|Bavaria|Prussia|Austria|Germany|Saxony|Bohemia|Hungary|"
    r"Switzerland|Cologne|Munich|German states|War of|Revolution of|the)\b"
)


def _validate(de: str, english: str) -> str:
    """Raise ValueError on the known failure modes; return cleaned text."""
    de = (de or "").strip().strip('"').strip()
    # reasoning models occasionally leak a preamble line ("German translation:")
    de = re.sub(r"^(german translation|übersetzung|deutsch)\s*:\s*", "", de,
                flags=re.I).strip()
    if not de:
        raise ValueError("empty translation")
    if de.lower() == english.strip().lower():
        raise ValueError("translation identical to English")
    left = _ENGLISH_LEFTOVERS.search(de)
    if left:
        raise ValueError(f"untranslated English name {left.group(0)!r}")
    de_m, en_m, _ = _german_marker_score(de)
    if de_m < en_m:
        raise ValueError(f"not German (de={de_m} < en={en_m}): {de[:80]}")
    return de


_SYSTEM = (
    "You are a professional translator for a historical German text corpus "
    "(Deutsches Textarchiv). Translate the English definition of a "
    "meta-theme concept into idiomatic modern German. Preserve the exact "
    "meaning, register, and level of detail of the original — a fluent, "
    "natural German paraphrase a German literary scholar would write, not a "
    "word-for-word rendering. Keep personal names as-is, but use the "
    "established German names for places, states and historical events "
    "(e.g. Vienna -> Wien, Bavaria -> Bayern, German states -> deutsche "
    "Staaten, Greek War of Independence -> Griechischer "
    "Unabhängigkeitskrieg). Output ONLY the German "
    "translation of the definition as plain prose — no quotes, no preamble, "
    "no notes."
)


def _llm_messages(concept: str, definition: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": (
            f"Concept (context only, do not translate): {concept}\n\n"
            f"Definition to translate:\n{definition}"
        )},
    ]


def _riva_messages(definition: str) -> list[dict]:
    # riva-translate's documented prompt format
    return [
        {"role": "system",
         "content": "You are an expert at translating text from English to German."},
        {"role": "user",
         "content": f"What is the German translation of the sentence: {definition}?"},
    ]


# --------------------------------------------------------------------------- #
# Lanes + least-usage / least-busy router
# --------------------------------------------------------------------------- #
class _LaneError(Exception):
    """Translation attempt failed on one lane (classified for the breaker)."""

    def __init__(self, msg: str, retry_after: float | None = None,
                 transient: bool = True):
        super().__init__(msg)
        self.retry_after = retry_after
        self.transient = transient


class Lane:
    def __init__(self, name: str, tier: int, base_url: str, api_key: str,
                 model: str, capacity: int, timeout: float, stream: bool,
                 rate_gate=None):
        from openai import OpenAI

        self.name = name
        self.tier = tier
        self.model = model
        self.capacity = capacity
        self.timeout = timeout
        self.stream = stream
        self.rate_gate = rate_gate
        self.client = OpenAI(api_key=api_key, base_url=base_url,
                             timeout=timeout, max_retries=0)
        # router-owned state (guarded by LaneRouter._cv)
        self.in_flight = 0
        self.sent = 0
        self.ok = 0
        self.failed = 0
        self.streak = 0
        self.cooldown_until = 0.0

    def call(self, messages: list[dict], model: str | None = None,
             temperature: float = TRANSLATION_TEMPERATURE) -> str:
        import openai

        kwargs = {"model": model or self.model, "messages": messages,
                  "temperature": temperature, "timeout": self.timeout}
        if self.tier != 1:
            kwargs["max_tokens"] = 2000   # NIM hangs without max_tokens
        try:
            if self.stream:
                out = []
                for ch in self.client.chat.completions.create(
                        stream=True, **kwargs):
                    if ch.choices and ch.choices[0].delta.content:
                        out.append(ch.choices[0].delta.content)
                return "".join(out)
            r = self.client.chat.completions.create(**kwargs)
            return r.choices[0].message.content or ""
        except openai.RateLimitError as exc:
            ra = None
            hdrs = getattr(getattr(exc, "response", None), "headers", {}) or {}
            try:
                ra = float(hdrs.get("retry-after")) if hdrs.get("retry-after") \
                    else None
            except ValueError:
                ra = None
            raise _LaneError(f"429 {exc}"[:200], retry_after=ra or 60.0) from exc
        except (openai.AuthenticationError, openai.PermissionDeniedError,
                openai.NotFoundError) as exc:
            raise _LaneError(f"hard {exc}"[:200], transient=False) from exc
        except Exception as exc:  # noqa: BLE001 — timeouts / 5xx / connection
            raise _LaneError(f"{type(exc).__name__}: {exc}"[:200]) from exc


class LaneRouter:
    """Least usage first, then least busy (no round robin), with breakers."""

    def __init__(self, lanes: list[Lane]):
        self.lanes = lanes
        self._cv = threading.Condition()

    def _healthy(self, lane: Lane, now: float) -> bool:
        return lane.cooldown_until <= now

    def acquire(self, tiers: set[int], exclude: set[str] = frozenset(),
                max_wait: float = 600.0) -> Lane | None:
        """Pick and reserve the best lane; blocks while every lane is full.

        Returns None when no candidate lane is healthy (all excluded/cooled
        beyond max_wait) — the caller escalates (riva last resort).
        """
        deadline = time.monotonic() + max_wait
        with self._cv:
            while True:
                now = time.monotonic()
                cands = [l for l in self.lanes
                         if l.tier in tiers and l.name not in exclude]
                healthy = [l for l in cands if self._healthy(l, now)]
                if not healthy:
                    # every candidate cooled: wait for the earliest recovery
                    if not cands:
                        return None
                    wake = min(l.cooldown_until for l in cands)
                    if wake > deadline:
                        return None
                    self._cv.wait(max(wake - now, 0.05))
                    continue
                free = sorted(
                    (l for l in healthy if l.in_flight < l.capacity),
                    key=lambda l: (l.sent / l.capacity,
                                   l.in_flight / l.capacity, l.tier),
                )
                for lane in free:
                    # rate gate is non-blocking: a full window == busy lane
                    if lane.rate_gate is None or lane.rate_gate.try_acquire():
                        lane.in_flight += 1
                        lane.sent += 1
                        return lane
                if time.monotonic() > deadline:
                    return None
                self._cv.wait(0.25)   # full / gated: re-check on release

    def release(self, lane: Lane, error: _LaneError | None) -> None:
        with self._cv:
            lane.in_flight = max(0, lane.in_flight - 1)
            now = time.monotonic()
            if error is None:
                lane.ok += 1
                lane.streak = 0
            else:
                lane.failed += 1
                if not error.transient:
                    lane.cooldown_until = now + 6 * 3600.0
                    logger.warning("lane %s disabled 6 h: %s", lane.name, error)
                elif error.retry_after is not None:
                    lane.cooldown_until = max(lane.cooldown_until,
                                              now + error.retry_after)
                    logger.warning("lane %s cooled %.0fs (429)", lane.name,
                                   error.retry_after)
                else:
                    lane.streak += 1
                    if lane.streak >= STREAK_THRESHOLD:
                        lane.cooldown_until = now + STREAK_COOLDOWN
                        lane.streak = 0
                        logger.warning("lane %s cooled %.0fs (error streak)",
                                       lane.name, STREAK_COOLDOWN)
            self._cv.notify_all()

    def stats(self) -> dict:
        with self._cv:
            return {l.name: {"model": l.model, "sent": l.sent, "ok": l.ok,
                             "failed": l.failed} for l in self.lanes}


def build_router() -> LaneRouter:
    gate_cls = _load_fau_module()._SlidingWindowRateGate
    lanes: list[Lane] = []
    fau_key = os.getenv("OPENAI_API_KEY", "")
    if fau_key:
        lanes.append(Lane("fau", 1, FAU_BASE_URL, fau_key, FAU_MODEL,
                          capacity=16, timeout=60.0, stream=False))
    for i, var in enumerate(NVIDIA_KEY_VARS, 1):
        key = os.getenv(var, "")
        if key:
            lanes.append(Lane(f"nv{i}", 2, NVIDIA_BASE_URL, key,
                              NEMOTRON_MODEL, capacity=8, timeout=90.0,
                              stream=True, rate_gate=gate_cls(40, 60.0)))
    if not lanes:
        raise RuntimeError("no FAU / NVIDIA keys configured")
    logger.info("lanes: %s", [(l.name, l.model, l.capacity) for l in lanes])
    return LaneRouter(lanes)


def translate_one(router: LaneRouter, concept: str,
                  definition: str) -> tuple[str, str]:
    """One definition -> (German, source model). Raises on total failure."""
    tried: set[str] = set()
    last: Exception | None = None
    for _ in range(MAX_ATTEMPTS):
        lane = router.acquire({1, 2}, exclude=tried)
        if lane is None:
            break
        err = None
        try:
            de = _validate(lane.call(_llm_messages(concept, definition)),
                           definition)
            return de, lane.model
        except _LaneError as exc:
            err = last = exc
        except ValueError as exc:   # bad output: not a lane-health signal
            last = exc
        finally:
            router.release(lane, err)
        tried.add(lane.name)
    # last resort: riva-translate on the least-usage / least-busy NVIDIA key
    for _ in range(2):
        lane = router.acquire({2}, max_wait=120.0)
        if lane is None:
            break
        err = None
        try:
            de = _validate(
                lane.call(_riva_messages(definition), model=RIVA_MODEL,
                          temperature=0.0),
                definition,
            )
            return de, RIVA_MODEL
        except _LaneError as exc:
            err = last = exc
        except ValueError as exc:
            last = exc
        finally:
            router.release(lane, err)
    raise RuntimeError(f"translation failed on all lanes: {last}")


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _neo4j_driver():
    from neo4j import GraphDatabase

    uri = os.getenv("NEO4J_URI", "")
    user = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME", "neo4j")
    pwd = os.getenv("NEO4J_PASSWORD", "")
    return GraphDatabase.driver(uri, auth=(user, pwd))


def persist_neo4j(translations: dict[str, dict]) -> int:
    """Batched SET definition_de / definition_de_source by concept_id."""
    drv = _neo4j_driver()
    done = 0
    with drv.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as s:
        items = list(translations.items())
        for i in range(0, len(items), 64):
            batch = [{"cid": cid, "de": t["de"], "src": t["source"]}
                     for cid, t in items[i:i + 64]]
            s.run(
                """
                UNWIND $batch AS row
                MATCH (m:MetaTheme {concept_id: row.cid})
                SET m.definition_de = row.de,
                    m.definition_de_source = row.src
                """,
                batch=batch,
            )
            done += len(batch)
    drv.close()
    return done


def persist_json(translations: dict[str, dict]) -> None:
    """Enrich v3_nodes.json in place (json.dumps indent=2, ensure_ascii=False
    roundtrips the file byte-identically)."""
    data = json.loads(V3_NODES_JSON.read_text(encoding="utf-8"))
    n = 0
    for node in data["nodes"]:
        t = translations.get(node["concept_id"])
        if t:
            node["definition_de"] = t["de"]
            node["definition_de_source"] = t["source"]
            n += 1
    V3_NODES_JSON.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("v3_nodes.json: %d definition_de fields written", n)


def _qdrant_client():
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=os.getenv("QDRANT_URL", ""),
        api_key=os.getenv("QDRANT_API_KEY", ""),
        timeout=120,
    )


def _metatheme_collection() -> str:
    return os.getenv("QDRANT_METATHEME_COLLECTION", "metatheme_concepts")


def persist_qdrant_payload(translations: dict[str, dict]) -> int:
    """set_payload per point (payload merge — existing keys untouched)."""
    from ingestion.qdrant_uploader import point_id_for

    client = _qdrant_client()
    coll = _metatheme_collection()
    for cid, t in translations.items():
        client.set_payload(
            collection_name=coll,
            payload={"definition_de": t["de"],
                     "definition_de_source": t["source"]},
            points=[point_id_for(f"concept::{cid}")],
            wait=True,
        )
    return len(translations)


# --------------------------------------------------------------------------- #
# Embedding: homogeneous German vectors (named vector dense_de)
# --------------------------------------------------------------------------- #
def _snapshot_points(client, coll: str) -> list:
    pts, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name=coll, limit=256, offset=offset,
            with_vectors=True, with_payload=True,
        )
        pts.extend(batch)
        if not offset:
            break
    return pts


def _recreate_with_dense_de(client, coll: str) -> None:
    """Recreate ``metatheme_concepts`` with BOTH named vectors.

    Qdrant cannot add a named vector to an existing collection
    (``update_collection`` accepts only ``VectorParamsDiff``). The
    collection is tiny (243 points): every point is snapshotted to
    BACKUP_JSON first, then the collection is recreated via
    QdrantUploader's config (dense + dense_de + payload indexes) and the
    points re-upserted with their original ``dense`` vectors and payloads.
    """
    from qdrant_client.models import PointStruct

    from ingestion.qdrant_uploader import QdrantUploader

    pts = _snapshot_points(client, coll)
    BACKUP_JSON.parent.mkdir(parents=True, exist_ok=True)
    BACKUP_JSON.write_text(json.dumps(
        [{"id": str(p.id), "vector": p.vector, "payload": p.payload}
         for p in pts], ensure_ascii=False,
    ), encoding="utf-8")
    logger.info("dense_de recreate: %d points backed up to %s", len(pts),
                BACKUP_JSON)

    uploader = QdrantUploader()
    client.delete_collection(coll)
    uploader.create_collections()   # creates only the missing metatheme collection
    try:
        uploader.upsert_metathemes([
            PointStruct(id=p.id, vector=p.vector, payload=p.payload)
            for p in pts
        ])
    except Exception:
        logger.error("re-upsert failed — restore with restore_backup()")
        raise
    logger.info("dense_de recreate: %d points restored", len(pts))


def restore_backup() -> int:
    """Re-upsert BACKUP_JSON (vectors + payloads) into the collection."""
    from qdrant_client.models import PointStruct

    from ingestion.qdrant_uploader import QdrantUploader

    rows = json.loads(BACKUP_JSON.read_text(encoding="utf-8"))
    uploader = QdrantUploader()
    uploader.create_collections()
    uploader.upsert_metathemes([
        PointStruct(id=r["id"], vector=r["vector"], payload=r["payload"])
        for r in rows
    ])
    return len(rows)


def embed_and_store() -> int:
    """Embed German-only node text -> dense_de named vector."""
    from qdrant_client.models import PointVectors

    from ingestion.qdrant_uploader import DENSE_DE_VECTOR_NAME, point_id_for
    from ingestion.run_ingestion import _concept_text_de

    client = _qdrant_client()
    coll = _metatheme_collection()

    vec_cfg = client.get_collection(coll).config.params.vectors
    if isinstance(vec_cfg, dict) and DENSE_DE_VECTOR_NAME in vec_cfg:
        logger.info("dense_de named vector already provisioned")
    else:
        _recreate_with_dense_de(client, coll)

    nodes = json.loads(V3_NODES_JSON.read_text(encoding="utf-8"))["nodes"]
    texts, ids = [], []
    for n in nodes:
        if (n.get("definition") or "").strip() and not n.get("definition_de"):
            logger.warning("node %s: English definition but no definition_de "
                           "— dense_de from concept_de + alternatives_de only",
                           n["concept_id"])
        text = _concept_text_de(n)
        if not text.strip():
            logger.warning("node %s: no German text — dense_de skipped",
                           n["concept_id"])
            continue
        texts.append(text)
        ids.append(point_id_for(f"concept::{n['concept_id']}"))

    from agents.llm import get_dense_embedder

    logger.info("embedding %d German-only texts (jina-v3 passage task)",
                len(texts))
    vecs = get_dense_embedder().embed_passages(texts)

    done = 0
    for i in range(0, len(ids), 64):
        chunk = [PointVectors(id=pid, vector={DENSE_DE_VECTOR_NAME: vec})
                 for pid, vec in zip(ids[i:i + 64], vecs[i:i + 64])]
        client.update_vectors(collection_name=coll, points=chunk, wait=True)
        done += len(chunk)
        logger.info("dense_de: %d/%d vectors stored", done, len(ids))
    return done


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _load_checkpoint() -> dict[str, dict]:
    if CHECKPOINT.exists():
        return json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    return {}


def run_translation(workers: int) -> dict[str, dict]:
    """Concurrent least-usage/least-busy translation of every definition."""
    nodes = json.loads(V3_NODES_JSON.read_text(encoding="utf-8"))["nodes"]
    missing = [n["concept_id"] for n in nodes
               if not (n.get("definition") or "").strip()]
    if missing:
        logger.warning("%d node(s) without English definition (German-only "
                       "dense_de): %s", len(missing), missing)
    done = _load_checkpoint()
    todo = [n for n in nodes
            if (n.get("definition") or "").strip()
            and n["concept_id"] not in done]
    logger.info("%d definitions: %d already checkpointed, %d to translate",
                len(nodes) - len(missing), len(done), len(todo))
    if not todo:
        return done

    router = build_router()
    lock = threading.Lock()
    failures: list[tuple[str, str]] = []
    t0 = time.perf_counter()

    def work(node: dict):
        cid = node["concept_id"]
        try:
            de, src = translate_one(router, node.get("concept") or "",
                                    node["definition"])
            return cid, de, src, ""
        except Exception as exc:  # noqa: BLE001
            return cid, None, None, str(exc)[:200]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, n) for n in todo]
        for n_done, fut in enumerate(as_completed(futs), 1):
            cid, de, src, err = fut.result()
            if de is None:
                failures.append((cid, err))
                logger.error("FAILED %s: %s", cid, err)
                continue
            with lock:
                done[cid] = {"de": de, "source": src}
                CHECKPOINT.write_text(
                    json.dumps(done, indent=1, ensure_ascii=False),
                    encoding="utf-8",
                )
            logger.info("[%d/%d] %s via %s: %s", n_done, len(todo), cid,
                        src.split("/")[-1], de[:70])

    logger.info("translation phase: %d ok, %d failed in %.1fs",
                len(todo) - len(failures), len(failures),
                time.perf_counter() - t0)
    logger.info("lane stats: %s", router.stats())
    logger.info("sources: %s", dict(Counter(t["source"] for t in done.values())))
    if failures:
        logger.warning("failed concept_ids: %s", [c for c, _ in failures])
    return done


def persist_all(translations: dict[str, dict]) -> None:
    """Neo4j + v3_nodes.json + Qdrant payloads (idempotent)."""
    if not translations:
        logger.warning("nothing to persist")
        return
    try:
        logger.info("Neo4j: %d definition_de properties set",
                    persist_neo4j(translations))
    except Exception as exc:  # noqa: BLE001 — Aura paused / unreachable
        logger.error("Neo4j persist FAILED (%s) — re-run with --persist-only "
                     "once the instance is reachable", str(exc)[:160])
    persist_json(translations)
    logger.info("Qdrant: %d payloads updated with definition_de",
                persist_qdrant_payload(translations))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate English meta-theme definitions to German."
    )
    parser.add_argument("--translation-only", action="store_true",
                        help="Translate + persist, skip the dense_de phase.")
    parser.add_argument("--embed-only", action="store_true",
                        help="Skip translation; (re)build dense_de.")
    parser.add_argument("--redo", default="",
                        help="Comma-separated concept_ids to drop from the "
                             "checkpoint and re-translate.")
    parser.add_argument("--persist-only", action="store_true",
                        help="Re-persist the checkpointed translations "
                             "(Neo4j + JSON + Qdrant payload) and exit.")
    parser.add_argument("--restore-backup", action="store_true",
                        help="Re-upsert the metatheme_concepts backup and exit.")
    parser.add_argument("--workers", type=int, default=TRANSLATION_WORKERS,
                        help=f"Worker threads (default {TRANSLATION_WORKERS}).")
    args = parser.parse_args()

    if args.restore_backup:
        logger.info("restored %d points from backup", restore_backup())
        return
    if args.redo:
        ck = _load_checkpoint()
        for cid in args.redo.split(","):
            ck.pop(cid.strip(), None)
        CHECKPOINT.write_text(json.dumps(ck, indent=1, ensure_ascii=False),
                              encoding="utf-8")
    if args.persist_only:
        persist_all(_load_checkpoint())
        return
    if not args.embed_only:
        persist_all(run_translation(args.workers))
    if not args.translation_only:
        logger.info("dense_de: %d homogeneous German vectors stored",
                    embed_and_store())
    logger.info("done")


if __name__ == "__main__":
    main()
