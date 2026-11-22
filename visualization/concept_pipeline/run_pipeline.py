"""Stage 16: staged orchestration with resume (``run_pipeline.py`` rewrite).

Runs the v2 pipeline stages in order, each caching its artifact under ``out/``
and **resumable** (a stage is skipped when its artifact exists and is newer
than all of its inputs):

    embed-v2 → whiten → dedup → cluster(→gate) → label → translate
    → nli-verify → merge → aggregate → candidates → arbitrate → consensus
    → rearbitrate → temporal-veto → granger → dag → load

Flags:
  --skip-load        build all artifacts without touching Neo4j
  --wipe             clear existing :MetaTheme nodes before loading
  --llm-workers N    §9 concurrency (default 32 — FAU gateway capacity; the
                     multi-provider fallback in fau-llm-api.py dissipates the
                     load across OpenRouter/Zenmux/TokenRouter/NVIDIA when FAU
                     errors under concurrency)
  --stage NAME       run exactly one stage (inputs assumed present)
  --force            ignore resume freshness and re-run every selected stage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from . import (
    aggregate_metadata,
    causal_edges,
    causal_stats,
    cluster_concepts,
    common,
    dedup,
    embedding_space,
    label_concepts,
    load_neo4j,
    merge_concepts,
    nli_verify,
    temporal_veto,
    translate_labels,
)

logger = logging.getLogger("run_pipeline")

REPO_ROOT = common.REPO_ROOT
CACHE_DIR = common.CACHE_DIR
OUT_DIR = common.OUT_DIR

_V2_CACHE = [CACHE_DIR / "description_v2_embeddings.npy",
             CACHE_DIR / "description_v2_meta.json"]
_WHITENING = [OUT_DIR / "whitening_params.npy", OUT_DIR / "whitening_params.json"]
_BASELINE = OUT_DIR / "space_baseline.json"
_DEDUP = OUT_DIR / "dedup_manifest.json"
_CONCEPTS = OUT_DIR / "concepts.json"
_LABELED = OUT_DIR / "labeled_concepts.json"
_NLI = OUT_DIR / "nli_report.json"
_MERGED = OUT_DIR / "merged_concepts.json"
_NODES = OUT_DIR / "meta_theme_nodes.json"
_CANDIDATES = OUT_DIR / "candidate_pairs.json"
_ARBITRATION = OUT_DIR / "arbitration_raw.json"
_JUDGE_RUNS = [OUT_DIR / causal_edges.judge_artifact(causal_edges.judge_tag(m))
               for m in causal_edges.consensus_judges()]
_REARBITRATION = OUT_DIR / "rearbitration.json"
_TEMPORAL = OUT_DIR / "temporal_veto.json"
_GRANGER = OUT_DIR / "granger_report.json"
_EDGES = OUT_DIR / "causal_edges.json"


def _corpus_mtime() -> float:
    latest = 0.0
    for p in (REPO_ROOT / "dta_corpus").rglob("*.md"):
        st = p.stat().st_mtime
        if st > latest:
            latest = st
    return latest


def _fresh(outputs: list[Path], input_mtimes: list[float]) -> bool:
    """Resume rule: every output exists and is newer than every input.

    Stages without file outputs (the Neo4j ``load`` stage) are never fresh —
    they are idempotent side effects and must always run.
    """
    if not outputs:
        return False
    out_times = []
    for o in outputs:
        if not o.exists():
            return False
        out_times.append(o.stat().st_mtime)
    if not input_mtimes:
        return True
    return min(out_times) >= max(input_mtimes)


# Top-level artifact keys that record the write event, not the content.
# Excluded from content hashing so a deterministic re-run that only changes
# the timestamp still counts as byte-stable (content-addressed resume).
_VOLATILE_KEYS = {"generated_at", "rescored_at"}


def _content_hash(path: Path) -> str:
    if path.suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload = {k: v for k, v in payload.items()
                           if k not in _VOLATILE_KEYS}
            return hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False)
                .encode("utf-8")).hexdigest()
        except (json.JSONDecodeError, OSError):
            pass
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _embed_v2() -> None:
    """Stage 1 as a subprocess (heavy model load stays out of this process;
    the script has its own corpus-hash freshness check)."""
    cmd = [sys.executable, str(REPO_ROOT / "visualization" / "description_embedder.py")]
    logger.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def _translate_skip() -> bool:
    """translate enriches labeled_concepts.json in place — resume by content."""
    import json

    if not _LABELED.exists():
        return False
    try:
        payload = json.loads(_LABELED.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return "labeling_de" in payload


class Stage:
    def __init__(self, name: str, fn, inputs: list[Path], outputs: list[Path],
                 input_mtimes=None, skip_check=None):
        self.name = name
        self.fn = fn
        self.inputs = inputs
        self.outputs = outputs
        self.input_mtimes = input_mtimes  # lazy callable -> list[float]
        self.skip_check = skip_check      # custom resume predicate

    def fresh(self) -> bool:
        if self.skip_check is not None:
            return self.skip_check()
        if self.inputs and not all(p.exists() for p in self.inputs):
            return False  # missing input -> stage must run (or fail loudly)
        mtimes = self.input_mtimes() if callable(self.input_mtimes) else [
            p.stat().st_mtime for p in self.inputs if p.exists()]
        return _fresh(self.outputs, mtimes)


def build_stages(args) -> list[Stage]:
    def file_mtimes(paths: list[Path]):
        return [p.stat().st_mtime for p in paths if p.exists()]

    stages = [
        Stage("embed-v2", _embed_v2,
              [], _V2_CACHE,
              input_mtimes=lambda: [_corpus_mtime()]),
        Stage("whiten", lambda: embedding_space.run(variant=args.variant),
              _V2_CACHE, _WHITENING + [_BASELINE]),
        Stage("dedup", lambda: dedup.run(variant=args.variant),
              _V2_CACHE + _WHITENING, [_DEDUP]),
        Stage("cluster", lambda: cluster_concepts.run(variant=args.variant),
              _V2_CACHE + _WHITENING + [_DEDUP, _BASELINE], [_CONCEPTS]),
        Stage("label", lambda: label_concepts.run(workers=args.llm_workers),
              [_CONCEPTS] + _V2_CACHE, [_LABELED]),
        Stage("translate", lambda: translate_labels.run(workers=args.llm_workers),
              [_LABELED], [_LABELED], skip_check=_translate_skip),
        Stage("nli-verify", lambda: nli_verify.run(workers=args.llm_workers),
              [_LABELED], [_NLI]),
        Stage("merge", lambda: merge_concepts.run(workers=args.llm_workers),
              [_NLI, _LABELED, _BASELINE] + _V2_CACHE, [_MERGED]),
        Stage("aggregate", aggregate_metadata.run,
              [_MERGED] + _V2_CACHE, [_NODES]),
        Stage("candidates", causal_edges.run_candidates,
              [_NODES] + _V2_CACHE, [_CANDIDATES]),
        # v3.2: every consensus judge runs Stage 11 on its own (each
        # resumes from its own checkpoint), then Stage 11c intersects them;
        # v3.3: each slot's judge is chosen by health + throughput first
        Stage("arbitrate",
              lambda: [causal_edges.run_arbitration(
                           workers=args.llm_workers,
                           judge_models=(causal_edges.select_judge(i),))
                       for i in range(len(causal_edges.JUDGE_SLOTS))],
              [_CANDIDATES, _NODES], _JUDGE_RUNS),
        Stage("consensus", causal_edges.run_consensus,
              _JUDGE_RUNS + [_CANDIDATES, _NODES], [_ARBITRATION]),
        Stage("rearbitrate",
              lambda: causal_edges.run_rearbitration(workers=args.llm_workers),
              [_ARBITRATION, _NODES], [_REARBITRATION]),
        Stage("temporal-veto", temporal_veto.run,
              [_ARBITRATION, _REARBITRATION, _NODES], [_TEMPORAL]),
        Stage("granger", causal_stats.run,
              [_TEMPORAL, _NODES], [_GRANGER]),
        Stage("dag", causal_edges.run_dag,
              [_GRANGER], [_EDGES]),
    ]
    if not args.skip_load:
        stages.append(Stage("load", lambda: load_neo4j.run(wipe=args.wipe),
                            [_NODES, _EDGES], []))
    return stages


_ALIASES = {"gate": "cluster", "arbitration": "arbitrate"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-load", action="store_true",
                   help="build artifacts only, skip Neo4j")
    p.add_argument("--wipe", action="store_true",
                   help="wipe :MetaTheme nodes before loading")
    p.add_argument("--llm-workers", type=int, default=32,
                   help="concurrent LLM calls (§9; FAU gateway sustains ~32; "
                        "fallback providers dissipate overflow)")
    p.add_argument("--stage", default=None,
                   help="run exactly one stage and stop")
    p.add_argument("--force", action="store_true",
                   help="ignore resume freshness; re-run selected stages")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    common.configure_llm_pool(args.llm_workers)

    args.variant = "description_v2"
    stages = build_stages(args)
    by_name = {s.name: s for s in stages}

    if args.stage:
        name = _ALIASES.get(args.stage, args.stage)
        if name not in by_name:
            sys.exit(f"ERROR: unknown stage {args.stage!r}; "
                     f"choose from {sorted(by_name)}")
        selected = [by_name[name]]
    else:
        selected = stages

    t_total = time.time()
    for i, stage in enumerate(selected, 1):
        if not args.force and stage.fresh():
            logger.info("[%d/%d] %-14s skipped (artifact fresh)",
                        i, len(selected), stage.name)
            continue
        # Snapshot outputs before the run: deterministic stages whose outputs
        # are content-identical after a re-run (ignoring write-event fields
        # like generated_at) keep their freshness without invalidating
        # downstream artifacts. Their mtime is set to the newest input's
        # ("as of" its inputs) so the whole chain stabilizes.
        pre = {o: (o.stat().st_mtime, _content_hash(o))
               for o in stage.outputs if o.exists()}
        logger.info("[%d/%d] %-14s running", i, len(selected), stage.name)
        t0 = time.time()
        stage.fn()
        in_mtimes = (stage.input_mtimes() if callable(stage.input_mtimes)
                     else [p.stat().st_mtime for p in stage.inputs if p.exists()])
        in_mt = max(in_mtimes, default=time.time())
        for o in stage.outputs:
            if o in pre and o.exists():
                if _content_hash(o) == pre[o][1]:
                    t = max(pre[o][0], in_mt)
                    os.utime(o, (t, t))
        logger.info("[%d/%d] %-14s done in %.1fs",
                    i, len(selected), stage.name, time.time() - t0)

    logger.info("Pipeline complete (%.1fs total).", time.time() - t_total)


if __name__ == "__main__":
    main()
