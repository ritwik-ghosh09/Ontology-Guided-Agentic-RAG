"""Run the v6 evaluation sets through the ACTUAL retrieval pipeline for
each evaluation model, score every question type against the v6 gold
(Evaluation.md §V6.10), append retrieved data columns to a CSV, and emit
per-model JSONLs (resumable).

Dataset: eval/eval_main_v6.jsonl + eval/eval_diagnostic_v6.jsonl (``--set``;
``--dataset PATH`` for any file in the v6 schema). Results:
eval/test/results/v6/<model>.jsonl and eval_inference_<model>.csv. The
pre-v6 runs keyed to the v5 ids stay under results/ and
results/archive_pre_v6/.

v6 additions (all question types):
  - chunks: the generator's final chunk ids vs gold_chunk_ids (graded:
    quoted chunks 2, the gold documents' other topic chunks 1) —
    recall / precision / F1 / hit@k / MRR / nDCG@k;
  - hops: per reasoning step of the gold decomposition, is one of its
    evidence chunks (its document) retrieved? hop recall + chain complete
    (MuSiQue supporting facts);
  - Unbeantwortbar: abstention accuracy (phrase check, judge fallback)
    replaces answer correctness / coverage; answerable rows record
    false abstentions;
  - Zeitlicher Vergleich: share of the evidence documents' years the
    answer names;
  - hard filters: the live S0 decade buckets vs decade_filter_expected and
    the gold documents' decades; the Orchestrator's person names vs the
    gold person_names and whether the gold concepts survive the S0b gate
    with the live names.

Retrieval-vs-gold pairs scored (all set-F1: precision, recall, F1):
  1. retrieved_seed_concepts   vs gold_seed_concepts
  2. retrieved_child_concepts  vs gold_child_concepts
  3. retrieved_evidence_relations vs gold_evidence_relations
     (Evaluation.md §Test T.3/T.4 traversed-evidence reconstruction)
  4. selected_files (the L2 chunks the GENERATOR actually cites — the
     pipeline's final selection, orchestrator._best_chunks) vs gold_files
       — regex file matching, binary hit-rate@k + P/R/F1 + MRR.
       The L1 fused prior list is kept separately as l1_fused_files
       (diagnostic only, not scored).

GraphRAG-Bench-style LLM metrics (bench_metrics.py, judge = eval model):
  evidence F1, answer correctness, answer coverage, faithfulness,
  context relevance. Judge calls per sample run in a small thread pool.

No-fallback policy (2026-09-11): only the NORMAL pipeline's output is
scored. On a generation timeout / vector-lane failure the sample is
retried after the provider cooldown resets; if it still fails it is
written as an error record (never substituted by a traversed-path
degraded answer) so --resume retries it in a later invocation.

Models: moonshotai/kimi-k3 (nvidia), z-ai/glm-5.3-free (tokenrouter),
meta/muse-glimmer-30b (nvidia), deepseek-ai/DeepSeek-V4-Flash-0731 (fau),
gpt-oss-120b (fau), plus the UNOROUTER free lanes (glm-5.3:free —
the v5 dataset generator model — and glm-5.3-thinking:free; registered
via the unorouter provider, 2026-09-06).

Usage:
    python eval/test/run_eval.py --model gpt-oss-120b --limit 3        # smoke
    python eval/test/run_eval.py --model gpt-oss-120b                  # both v6 sets
    python eval/test/run_eval.py --model gpt-oss-120b --set diagnostic
    python eval/test/run_eval.py --model gpt-oss-120b --only-type Unbeantwortbar
    python eval/test/run_eval.py --inference-only all            # all models
    python eval/test/run_eval.py --list-models
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# cerebras,fau,nvidia,openrouter,orcarouter,tokenrouter,unorouter — the
# failover chain is ASSOCIATION-based (user directive 2026-09-09): a call
# for a model only ever tries providers whose static roster maps that model
# (see _default_providers); unorouter serves only the glm-5.3 lanes and is
# never tried for the FAU-first models (no need to probe unassociated
# providers). cerebras is FIRST (user directive 2026-09-13): burn the $5
# free credit on gpt-oss-120b / qwen-3.8-27b before other providers; on
# credit exhaustion the breaker disables it for 6 h automatically.
os.environ["LLM_PROVIDERS"] = "cerebras,fau,nvidia,openrouter,orcarouter,tokenrouter,unorouter"

MODELS = {
    # live lanes (2026-09-06): FAU gateway — both models verified reachable;
    # UNOROUTER free lanes (base https://api.unorouter.com/v1) — glm-5.3:free
    # healthy/fast (the v5 dataset generator), glm-5.3-thinking:free slow but
    # working (streams reasoning tokens; 524s without SSE).
    # NVIDIA lane skipped for now (gpt-oss-120b EOL'd on NIM 2026-09-03;
    # openai/gpt-oss-20b reachable but flaky); tokenrouter glm-5.3-free
    # times out on catalog-sized prompts; openrouter gemma 429-storms.
    # cerebras-first (user directive 2026-09-13): gpt-oss-120b runs via
    # cerebras while the $5 free credit lasts (breaker auto-falls-back to
    # fau when it runs out); qwen-3.8-27b likewise (450 RPM lane).
    "gpt-oss-120b": ("gpt-oss-120b", "cerebras"),
    "qwen-3.8-27b": ("qwen-3.8-27b", "cerebras"),
    "deepseek-v4-flash": ("deepseek-ai/DeepSeek-V4-Flash-0731", "fau"),
    "glm-5.3-free": ("glm-5.3:free", "unorouter"),
    "glm-5.3-thinking-free": ("glm-5.3-thinking:free", "unorouter"),
    # fallback lanes (verified, parked):
    "gpt-oss-20b-nvidia": ("openai/gpt-oss-20b", "nvidia"),
    "kimi-k3-nvidia": ("moonshotai/kimi-k3", "nvidia"),
    "muse-glimmer-30b-nvidia": ("meta/muse-glimmer-30b", "nvidia"),
    "glm-5.3-tokenrouter": ("z-ai/glm-5.3-free", "tokenrouter"),
    "glm-5.3-flash-orcarouter": ("z-ai/glm-5.3-flash-free", "orcarouter"),
}

EVAL_DIR = REPO_ROOT / "eval"
TEST_DIR = EVAL_DIR / "test"
OUT_DIR = TEST_DIR / "results" / "v6"

MODEL_DISPLAY = {
    "kimi-k3": "Kimi-K3",
    "kimi-k3-nvidia": "Kimi-K3",
    "glm-5.3": "GLM-5.3",
    "glm-5.3-tokenrouter": "GLM-5.3",
    "glm-5.3-thinking-free": "GLM-5.3-Thinking",
    "muse-glimmer-30b": "Muse-Glimmer-30B",
    "muse-glimmer-30b-nvidia": "Muse-Glimmer-30B",
    "deepseek-v4-flash": "DeepSeek-V4-Flash-0731",
    "gpt-oss-120b": "GPT-OSS-120B",
    "gpt-oss-20b-nvidia": "GPT-OSS-20B",
    "glm-5.3-flash-orcarouter": "GLM-5.3-Flash",
    "glm-5.3-free": "GLM-5.3",
}


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
def load_dataset(which: str = "all", path: str | None = None) -> list[dict]:
    """The v6 sets (eval/test/v6_data.py): raw columns plus parsed lists."""
    from v6_data import load_v6

    return load_v6(which, path)


def _split(s: str) -> list[str]:
    return [x for x in (s or "").split("|") if x.strip()]


def _dedup(xs):
    seen, out = set(), []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


# --------------------------------------------------------------------------- #
# Pipeline capture — normal pipeline output ONLY (no fallback, 2026-09-11)
# --------------------------------------------------------------------------- #
_FAILED_GEN_MARK = "Die Antwortgenerierung ist fehlgeschlagen"


def capture_pipeline(pipe, question: str, snap=None) -> dict:
    """Run one question; extract per-TODO seeds/children + fused L1 files +
    the generator's final chunk selection (L2) + answer.

    No-fallback policy: the output IS the normal pipeline's output. A
    failed/timeout generation (empty answer, failed-generation marker or
    empty chunk selection) is surfaced as `degraded=True` so the runner
    retries the sample after the provider cooldown resets — it is never
    substituted with a traversed-path synthetic answer.
    """
    res = pipe.run(question)

    todo_recs = []
    fused_l1 = []
    live_decades: set[int] = set()
    for tr in res.get("todo_results", []):
        g = tr.get("graph") or {}
        todo_recs.append({
            "todo": tr.get("todo", ""),
            "seeds": [s.get("concept_id") for s in g.get("seeds", [])],
            "children": [
                c.get("concept_id") for c in g.get("reflected_children", [])
            ],
        })
        fused_l1.extend(tr.get("prior_files") or [])
        dec = g.get("decade_filter") or {}
        live_decades.update(int(d) for d in (dec.get("decades") or []))

    answer = res.get("answer", "")
    # mirror the pipeline's own final selection (fair-select included)
    chunks = pipe._best_chunks(
        res.get("todo_results", []), fair_select=pipe.l2_fair_select
    )
    chunk_recs = [
        {
            "filepath": c.get("id") or c.get("filepath"),
            "chunk_index": c.get("chunk_index"),
            "text": c.get("text_chunk") or c.get("text") or "",
            "title": c.get("title", ""),
        }
        for c in chunks
    ]
    selected_chunks = _dedup([f"{c['filepath']}#{c['chunk_index']}"
                              for c in chunk_recs
                              if c["filepath"] and c["chunk_index"] is not None])
    selected_files = _dedup([c["filepath"] for c in chunk_recs if c["filepath"]])

    degraded = (
        not answer
        or answer.startswith(_FAILED_GEN_MARK)
        or not chunk_recs
        or not selected_files
    )

    return {
        "todos": todo_recs,
        "answer": answer,
        "degraded": degraded,
        # the pipeline's FINAL file selection: the L2 chunks the generator
        # actually cites (orchestrator._best_chunks across TODOs) — this is
        # the list scored against gold_files
        "selected_files": selected_files,
        # the same selection at chunk level (<filepath>#<chunk_index>)
        "selected_chunks": selected_chunks,
        # the live S0 decade buckets (union over the TODOs; [] = no filter)
        "decade_filter": sorted(live_decades),
        # the Part-C fused L1 prior list (diagnostic only — NOT scored)
        "l1_fused_files": _dedup(fused_l1),
        "chunk_texts": chunk_recs,
        "retrieved_seeds": _dedup([s for t in todo_recs for s in t["seeds"]]),
        "retrieved_children": _dedup(
            [c for t in todo_recs for c in t["children"]]
        ),
        # author-filter audit: the orchestrator-extracted person names
        "person_names": list(res.get("person_names") or []),
    }

# --------------------------------------------------------------------------- #
# Per-sample scoring (retrieval F1s — pure functions)
# --------------------------------------------------------------------------- #
def judge_boolean_polarity(judge, question: str, answer: str) -> bool | None:
    """Semantic verdict classification for Boolesche answers without an
    explicit Ja/Nein token (user directive 2026-09-12: score the verdict,
    not the form). One judge call; returns True/False polarity or None
    when the judge is unavailable / the answer is genuinely ambiguous.
    """
    from bench_metrics import _extract_json

    prompt = f"""### Task
Untersuche, ob die ANTWORT die FRAGE bejaht oder verneint — unabhängig von
der Formulierung (kein explizites 'Ja'/'Nein' nötig).
Return JSON {{"polarity": "bejahend" | "verneinend" | "unklar"}}.

### Frage
{question}

### Antwort
{answer[:1200]}"""
    try:
        raw = judge.ask(prompt)
        parsed = _extract_json(raw or "")
        if not parsed:
            return None
        pol = str(parsed.get("polarity", "")).lower()
        if "bejahend" in pol or pol in ("yes", "true", "affirmative"):
            return True
        if "verneinend" in pol or pol in ("no", "false", "negative"):
            return False
        return None
    except Exception:  # noqa: BLE001
        return None


def judge_abstention(judge, question: str, answer: str) -> bool | None:
    """Unbeantwortbar rows whose answer the phrase check did not flag: one
    judge call decides whether the answer rejects the question's premise
    (True) or answers as if it held (False)."""
    from bench_metrics import _extract_json

    prompt = f"""### Task
Die FRAGE beruht auf einer Annahme, die die Quellen nicht stützen (z. B. ein
erfundener Titel oder ein erfundenes Ereignis). Prüfe, ob die ANTWORT die
Frage zurückweist — sagt, dass die Quellen dazu nichts enthalten oder die
Annahme nicht belegen — oder ob sie die Frage inhaltlich beantwortet, als
träfe die Annahme zu.
Return JSON {{"verdict": "zurueckgewiesen" | "beantwortet" | "unklar"}}.

### Frage
{question}

### Antwort
{answer[:1500]}"""
    try:
        parsed = _extract_json(judge.ask(prompt) or "")
        v = str((parsed or {}).get("verdict", "")).lower()
        if "zurueck" in v or "zurück" in v:
            return True
        if "beantwortet" in v:
            return False
    except Exception:  # noqa: BLE001
        pass
    return None


def s0_scores(row: dict, live: list[int]) -> dict:
    """S0 decade gate: exact buckets on time-scoped questions, whether the
    gold documents' decades survive a live filter, and spurious filters on
    questions that name no period."""
    exp, lv = set(row["_decades_expected"]), set(live or [])
    gold = {(y // 10) * 10 for y in row["_context_years"]}
    return {
        "s0_exact": (1.0 if lv == exp else 0.0) if exp else None,
        "s0_gold_kept": (1.0 if gold <= lv else 0.0) if lv and gold else None,
        "s0_spurious": None if exp else (1.0 if lv else 0.0),
    }


def s0b_scores(row: dict, live_names: list[str], nodes_snap) -> dict:
    """S0b author gate: the Orchestrator's person names vs the gold reading
    (surname cores, set F1), and whether every gold seed / child survives
    the gate with the LIVE names (the pipeline's own gate functions)."""
    from agents.graph_retriever_agent import _name_core
    from matching import prf

    def cores(xs):
        return [c for c in dict.fromkeys(_name_core(x) for x in xs or []) if c]

    g, lv = cores(row["_person_names"]), cores(live_names)
    out = {"s0b_names_f1": prf(lv, g)["f1"] if (g or lv) else None,
           "s0b_gold_kept": None}
    if live_names and nodes_snap is not None:
        from filter_replay_v6 import replay_item

        rp = replay_item(nodes_snap, row, names=list(live_names))
        ok = (all(rp["seed_author_ok"].values())
              and all(rp["child_author_ok"].values())) or rp["catalog_fallback"]
        out["s0b_gold_kept"] = 1.0 if ok else 0.0
    return out


def score_sample(capture: dict, row: dict, snap, causal_dag, k: int,
                 judge=None, nodes_snap=None) -> dict:
    from matching import (
        chunk_match_scores, evidence_relation_scores, file_match_scores,
        hop_support_scores, prf,
    )
    from metrics import abstains, boolean_polarity, years_cited

    qt = row["question_type"]
    gold_seeds = row["_seeds"]
    gold_children = row["_children"]

    # Evaluation.md T.4: rows without gold children (diagnostic Easy, main
    # rows whose files sit in no child theme) are scored PARENT-ONLY — the
    # pipeline's unconditional child reflection is not compared against
    # empty gold (structural zeros); children scores are null.
    easy_mode = not gold_children
    if easy_mode:
        children_f1 = {"f1": None, "precision": None, "recall": None}
    else:
        children_f1 = prf(capture["retrieved_children"], gold_children)
    seeds_f1 = prf(capture["retrieved_seeds"], gold_seeds)
    rel_scores = evidence_relation_scores(
        capture["todos"], row["gold_evidence_relations"],
        snap.parent_of, causal_dag, easy_mode=easy_mode,
    )
    # score the pipeline's FINAL selection (the L2 chunks the generator
    # cites) against gold_files — binary hit-rate@k + P/R/F1 + MRR
    file_scores = file_match_scores(
        capture["selected_files"], row["_gold_files"], k=k
    )
    # v6: the same selection at chunk level (graded) and per reasoning step
    chunk_scores = chunk_match_scores(
        capture["selected_chunks"], row["_gold_chunks"],
        row["_context_chunks"], k=k,
    )
    hop_scores = hop_support_scores(
        row["decomposition"], capture["selected_chunks"],
        capture["selected_files"],
    )
    if row.get("reasoning_type") not in ("compositional", "contrastive"):
        hop_scores.pop("bridge_hop_chunk", None)
    # v6: abstention — the primary score of Unbeantwortbar rows; on
    # answerable rows a declined answer is a false abstention
    abst = abstains(capture["answer"])
    abst_scoring = "phrase"
    if not row["answerable"] and not abst and judge is not None:
        sem = judge_abstention(judge, row["question"], capture["answer"])
        if sem is not None:
            abst, abst_scoring = sem, "judge"
    # Boolean scoring (Boolesche-Logik rows only): exact polarity when the
    # answer carries an explicit Ja/Nein token; otherwise one SEMANTIC
    # judge call classifies the verdict (user directive 2026-09-12: form
    # does not matter, the affirmative/negative verdict does). 'unklar'
    # verdicts score 0.
    bool_acc = None
    bool_scoring = None
    if row["question_type"] == "Boolesche Logik":
        gold_pol = boolean_polarity(row["gold_answer"])
        pred_pol = boolean_polarity(capture["answer"])
        if pred_pol is not None and gold_pol is not None:
            bool_acc = 1.0 if pred_pol == gold_pol else 0.0
            bool_scoring = "exact"
        elif judge is not None and gold_pol is not None:
            sem = judge_boolean_polarity(
                judge, row["question"], capture["answer"]
            )
            if sem is not None:
                bool_acc = 1.0 if sem == gold_pol else 0.0
                bool_scoring = "judge"
            else:
                bool_acc = 0.0   # ambiguous verdict
                bool_scoring = "judge_unklar"
    return {
        "seeds": seeds_f1,
        "children": children_f1,
        "relations": rel_scores,
        "files": file_scores,
        "chunks": chunk_scores,
        "hops": hop_scores,
        "boolean_accuracy": bool_acc,
        "boolean_scoring": bool_scoring,
        "abstention_accuracy": None if row["answerable"] else (1.0 if abst else 0.0),
        "false_abstention": (1.0 if abst else 0.0) if row["answerable"] else None,
        "abstention_scoring": abst_scoring,
        "years_cited": (years_cited(capture["answer"], row["_context_years"])
                        if qt == "Zeitlicher Vergleich" else None),
        **s0_scores(row, capture.get("decade_filter") or []),
        **s0b_scores(row, capture.get("person_names") or [], nodes_snap),
        "_gold_evidence": row["_evidence"],
    }


# --------------------------------------------------------------------------- #
# GraphRAG-Bench LLM metrics — judge calls run concurrently
# --------------------------------------------------------------------------- #
def bench_metrics_parallel(judge, question, answer, gold_answer,
                            chunk_texts, gold_evidence, workers=4,
                            answerable: bool = True) -> dict:
    """GraphRAG-Bench judge metrics. On Unbeantwortbar rows answer
    correctness and coverage are not defined (the gold answer declines);
    abstention accuracy scores them instead (score_sample)."""
    from bench_metrics import (
        compute_answer_correctness, compute_context_relevance,
        compute_coverage, compute_evidence_recall_precision_f1,
        compute_faithfulness,
    )

    ctx_texts = [c["text"] for c in chunk_texts if c["text"]][:12]
    retrieved_evidence = [
        f"{c['title']}: {c['text'][:400]}" for c in chunk_texts[:8]
    ]

    def ev_job():
        return compute_evidence_recall_precision_f1(
            judge, question, ctx_texts, gold_evidence, retrieved_evidence,
        )

    def corr_job():
        return {"answer_correctness": compute_answer_correctness(
            judge, question, answer, gold_answer,
        )}

    def cov_job():
        return {"coverage": compute_coverage(
            judge, question, gold_answer, answer,
        )}

    def faith_job():
        return {"faithfulness": compute_faithfulness(
            judge, question, answer, ctx_texts,
        )}

    def crel_job():
        return {"context_relevance": compute_context_relevance(
            judge, question, ctx_texts,
        )}

    out: dict = {}
    jobs = (ev_job, corr_job, cov_job, faith_job, crel_job) if answerable \
        else (ev_job, faith_job, crel_job)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(f) for f in jobs]
        for f in futs:
            try:
                r = f.result()
                if r:
                    out.update(r)
            except Exception as exc:  # noqa: BLE001
                print(f"  judge call failed: {exc}")
    return out


# --------------------------------------------------------------------------- #
# Fallback providers not in fau-llm-api's static roster — registered at
# runtime ONLY when needed (orcarouter: https://api.orcarouter.ai/v1).
# --------------------------------------------------------------------------- #
_RUNTIME_PROVIDERS = {
    "orcarouter": {
        "base_url": "https://api.orcarouter.ai/v1",
        "env_key": "ORCAROUTER_API_KEY",
        "priority": 5,
        "max_concurrent": 8,
        "rate_limit": (6, 60.0),
    },
}


def _register_runtime_provider(api, provider_name: str) -> bool:
    """Attach a non-static provider (e.g. orcarouter) to the API instance."""
    cfg = _RUNTIME_PROVIDERS.get(provider_name)
    if not cfg:
        return False
    if any(p.name == provider_name for p in api.providers):
        return True
    key = os.getenv(cfg["env_key"], "")
    if not key:
        print(f"runtime provider {provider_name}: no API key", flush=True)
        return False
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fau_llm_api_mod", REPO_ROOT / "fau-llm-api.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod._Provider(
        name=provider_name,
        base_url=cfg["base_url"],
        api_key=key,
        priority=cfg["priority"],
        max_concurrent=cfg["max_concurrent"],
        models={},
        rate_limit=cfg.get("rate_limit"),
    )
    api.providers.append(p)
    print(f"runtime provider registered: {provider_name} ({cfg['base_url']})",
          flush=True)
    return True


# --------------------------------------------------------------------------- #
# Client-side rate gates for providers whose free tiers 429-storm under the
# pipeline's parallel fan-out (tokenrouter glm: "Maximum 8 requests within
# 1 minutes" measured 2026-09-03) — same mechanism the NVIDIA provider uses.
# --------------------------------------------------------------------------- #
_PROVIDER_RATE_LIMITS = {
    "tokenrouter": (6, 60.0),   # stay under the 8-req/min free cap
    "orcarouter": (6, 60.0),    # free-tier router — keep headroom
    "unorouter": (6, 60.0),     # free lanes 429-storm under fan-out
                                # (measured 2026-09-06: Retry-After 40–55 s
                                # on the v2 dataset generation run)
}

# per-provider LLM-call patience (eval only): FAU's deepseek-v4-flash-0731
# measured 60–180 s under load; the 90 s pipeline default trips it.
# unorouter free lanes (2026-09-13 evening): 1 req/min per model — a
# fan-out of 5 concurrent agent calls can queue 4 x 65 s behind the free
# tier's sliding window before the 5th send; the default 150–220 s wall
# budgets die mid-queue ("wall budget exhausted" storm, measured on the
# qwen-3.8-27b:free run). Generous wall budget = one queued send always
# completes within the budget; the retry/backoff layers handle the rest.
_PROVIDER_TIMEOUTS = {
    "fau": (180.0, 600.0),      # (per-call timeout, wall budget) s
    "unorouter": (180.0, 1500.0),
}


def _apply_call_timeouts(provider: str) -> None:
    if provider not in _PROVIDER_TIMEOUTS:
        return
    t, w = _PROVIDER_TIMEOUTS[provider]
    import agents.llm as llm_mod

    _orig_structured = llm_mod.LlmClient.structured
    _orig_text = llm_mod.LlmClient.text

    def structured(self, model, *a, timeout=None, wall_budget=None, **kw):
        return _orig_structured(
            self, model, *a, timeout=t, wall_budget=w, **kw
        )

    def text(self, model, *a, timeout=None, wall_budget=None, **kw):
        return _orig_text(self, model, *a, timeout=t, wall_budget=w, **kw)

    llm_mod.LlmClient.structured = structured
    llm_mod.LlmClient.text = text
    print(f"call timeouts {provider}: {t:.0f}s / wall {w:.0f}s", flush=True)


def _apply_rate_gates(api, model_id: str) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fau_llm_api_mod", REPO_ROOT / "fau-llm-api.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for p in api.providers:
        lim = _PROVIDER_RATE_LIMITS.get(p.name)
        if lim and p.rate_gate is None:
            p.rate_gate = mod._SlidingWindowRateGate(*lim)
            print(f"rate gate {p.name}: {lim[0]} req/{lim[1]:.0f}s", flush=True)


# Judge-lane fallback chain (user directive 2026-09-11): unorouter first,
# then NVIDIA, then Zenmux/OrcaRouter, FAU as the last resort. Live
# measurements 2026-09-11 for the ~300-call judge workload
# (5 metrics x 60 samples):
#   - unorouter glm free lanes: 1 req/MIN per account, shared with the
#     glm-5.3-free EVAL model's own calls → non-compliant for the judge
#     use-case (~5 h serialized + starving the eval lane).
#   - NVIDIA deepseek-v4-flash-0731 (SSE lane): compliant contract
#     (40 req/min, 7-112 s) but the smoke run hit a pooled-credit 403
#     ("$0.00 remaining") mid-run → unreliable for a full 60-sample judge.
#   - zenmux: 403 access-denied on every model (credit wall) — dead.
#   - orcarouter: free tier revoked 2026-09-11 (billing wall, 429 forever).
#   - FAU (LAST RESORT, active): healthy (1.2-1.6 s probes), the only
#     surviving lane. Judge = Qwen/Qwen3.6-35B-A3B-FP8 — NOT one of the
#     eval models (avoids self-judging), NOT the v5 dataset generator
#     (glm-5.3:free), German-capable, fast under load.
# Re-try the earlier chain members by overriding EVAL_JUDGE_MODEL/
# EVAL_JUDGE_PROVIDER when they recover (e.g. NVIDIA credit resets).
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "Qwen/Qwen3.6-35B-A3B-FP8")
JUDGE_PROVIDER = os.getenv("EVAL_JUDGE_PROVIDER", "fau")

# provider-model ids that DIFFER from the logical id (endpoint case
# sensitivity): the NIM endpoint serves the lowercase id; register_model's
# default (id serves itself) would poison the roster with a 404-ing variant.
_JUDGE_PROVIDER_MODELS = {
    "nvidia": "deepseek-ai/deepseek-v4-flash-0731",
}


def get_judge():
    from bench_metrics import _LlmJudge

    llm = get_llm_singleton()
    if JUDGE_PROVIDER in _RUNTIME_PROVIDERS:
        _register_runtime_provider(llm._api, JUDGE_PROVIDER)
    _apply_rate_gates(llm._api, JUDGE_MODEL)
    pm = _JUDGE_PROVIDER_MODELS.get(JUDGE_PROVIDER)
    if not llm._api.register_model(
        JUDGE_MODEL, JUDGE_PROVIDER, provider_model=pm
    ):
        raise RuntimeError(
            f"judge {JUDGE_MODEL!r} not registrable on {JUDGE_PROVIDER!r} "
            "(live catalog check failed) — fix EVAL_JUDGE_MODEL/"
            "EVAL_JUDGE_PROVIDER before running judge-enabled evals"
        )
    # judge pinned to its provider (same EOL-copy hazard as the eval models)
    for p in llm._api.providers:
        if p.name != JUDGE_PROVIDER and p.serves(JUDGE_MODEL):
            llm._api.unregister_model(JUDGE_MODEL, p.name)
    return _LlmJudge(JUDGE_MODEL)


def get_llm_singleton():
    from agents.llm import get_llm

    return get_llm()


# Provider variants known to be unusable — never allowed on the failover
# roster (they poison the rotation): nvidia's openai/gpt-oss-120b is EOL'd
# (410 Gone since 2026-09-03); nvidia's deepseek SSE lanes hang (verified
# 2026-09-05: 150-240 s timeouts on flash-0731 AND pro-0813 — a hung lane
# burns the whole call budget before a working lane is tried). These are
# NVIDIA copies only — other providers serving the same model id keep
# their associated failover lanes (association-based fallback, 2026-09-09).
_EOL_MODEL_VARIANTS = {
    "openai/gpt-oss-120b",
    "deepseek-ai/deepseek-v4-flash-0731",
    "deepseek-ai/deepseek-v4-pro-0813",
}
_EOL_VARIANT_PROVIDERS = {"nvidia"}


def _probe_provider(api, model_id: str, provider: str,
                    timeout: float = 45.0) -> bool:
    """Live health probe of `model_id` on `provider` (user directive
    2026-09-05: recheck FAU FIRST; resort to other providers only on a
    confirmed failure). One tiny text call, no retry: a healthy lane
    answers in <5 s; a hard outage (500/410/403) fails in <1 s. Timeouts
    count as DOWN so the run doesn't burn minutes per call on a hung
    backend."""
    p = next((x for x in api.providers if x.name == provider), None)
    if p is None:
        return False
    try:
        out = api.chat_completions_api(
            model=model_id,
            system_prompt="Du bist ein Testsystem.",
            user_prompt="Antworte mit genau einem Wort: Ja",
            temperature=0.0,
            timeout=timeout,
        )
        return bool(out and out.strip())
    except Exception as exc:  # noqa: BLE001
        print(
            f"probe {provider}/{model_id}: DOWN "
            f"({type(exc).__name__}: {str(exc)[:90]})",
            flush=True,
        )
        return False


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def _provider_cooldown_wait(pipe, model_id: str) -> float:
    """Max active cooldown (s) over the providers serving `model_id` — the
    wait time before a rate-limited/timeout retry can plausibly succeed
    (the provider's limit reset window)."""
    try:
        api = pipe.llm._api
    except Exception:  # noqa: BLE001
        return 0.0
    wait = 0.0
    for p in api.providers:
        try:
            if p.serves(model_id):
                wait = max(wait, float(p.cooldown_remaining()))
        except Exception:  # noqa: BLE001
            continue
    # cooldown_remaining() == inf for a disabled provider (HTTP 500 outage)
    # — cap it: the 429/timeout regime of the free lanes resets in minutes
    return min(wait, 300.0)


# bounded retries of a degraded sample after the provider limit resets
DEGRADED_MAX_ATTEMPTS = 3
_DEGRADED_RETRY_MARGIN_S = 10.0   # small safety margin over the reset window


def run_model(model_key: str, rows: list[dict], limit: int | None,
              k: int, judge_llm: bool, resume: bool,
              only_type: str | None = None,
              ids: list[str] | None = None,
              chunk_probe: bool = True,
              l2_fair_select: bool = True,
              probe_children: bool = True,
              seed_trim: bool = True) -> None:
    from agents.orchestrator import AgenticPipeline
    from agents.graph_walk import GraphStore
    from matching import reconstruct_traversed

    model_id, provider = MODELS[model_key]
    print(f"=== model {model_key}: {model_id} via {provider} ===", flush=True)
    print(
        f"chunk-probe nominator: {'ON' if chunk_probe else 'OFF'} | "
        f"l2-fair-select: {'ON' if l2_fair_select else 'OFF'} | "
        f"probe-children: {'ON' if probe_children else 'OFF'} | "
        f"seed-trim: {'ON' if seed_trim else 'OFF'}",
        flush=True,
    )

    pipe = AgenticPipeline(
        use_llm_orchestration=True, chunk_probe=chunk_probe,
        l2_fair_select=l2_fair_select, probe_children=probe_children,
        seed_trim=seed_trim,
    )
    if provider in _RUNTIME_PROVIDERS:
        _register_runtime_provider(pipe.llm._api, provider)
    pipe.llm.register_user_model(model_id, provider)
    _apply_rate_gates(pipe.llm._api, model_id)
    # apply the patience overrides of EVERY provider serving the model —
    # the failover chain serves the call from whichever lane is healthy
    # (e.g. qwen-3.8-27b: cerebras primary, unorouter free tier after the
    # credit exhaustion), so per-call budgets must match the lane that
    # actually runs the call (2026-09-13 evening).
    for p in pipe.llm._api.providers:
        if p.serves(model_id):
            _apply_call_timeouts(p.name)
    # Recheck FAU first (user directive 2026-09-05): probe the model on its
    # primary provider; a live probe that fails with HTTP 500 confirms a
    # server-side outage → the fau-llm-api breaker permanently disables the
    # provider in-process and calls fail over to the next healthy provider
    # automatically. Only then do we fall back; and the fallback keeps the
    # OTHER providers registered (no unregister-all pinning) so the normal
    # failover rotation stays intact — EXCEPT providers serving known EOL'd
    # copies (nvidia's openai/gpt-oss-120b → 410 Gone 2026-09-03), which
    # would poison the rotation.
    _primary_down = not _probe_provider(
        pipe.llm._api, model_id, provider
    )
    if _primary_down:
        print(
            f"primary provider {provider} failed the live probe for "
            f"{model_id} → keeping failover lanes registered "
            "(fau-llm-api breaker handles the 500/429 regime)",
            flush=True,
        )
    for p in pipe.llm._api.providers:
        if p.name != provider and p.serves(model_id):
            # EOL'd-copy hazard: unregister ONLY providers whose served
            # variant is known-dead (nvidia's EOL/hanging copies); healthy
            # associated lanes stay on the roster so a 500 on the primary
            # can dissipate to them (association-based fallback).
            variant = (p.models.get(model_id) or [None])[0]
            if variant in _EOL_MODEL_VARIANTS \
                    and p.name in _EOL_VARIANT_PROVIDERS:
                pipe.llm._api.unregister_model(model_id, p.name)
                print(
                    f"unregistered EOL'd variant {variant} on {p.name}",
                    flush=True,
                )
    pipe.llm.apply_model(model_id, provider, persist=False)
    print(f"pipeline roles -> {pipe.llm.strong}", flush=True)

    store = GraphStore()
    snap = store.snapshot()
    causal_dag = {
        (s, rel, t)
        for s, outs in snap.causal_out.items()
        for (t, rel, w, e) in outs
    }

    from filter_replay_v6 import NODES_JSON, load_snapshot

    nodes_snap = load_snapshot(NODES_JSON)
    judge = get_judge() if judge_llm else None
    print(f"judge model -> {JUDGE_MODEL}" if judge else "judge disabled",
          flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{model_key}.jsonl"
    done_ids: set[str] = set()
    if resume and out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    if "id" in r and "error" not in r:
                        done_ids.add(r["id"])
                except Exception:  # noqa: BLE001
                    pass
        print(f"resuming: {len(done_ids)} samples already done", flush=True)

    targets = rows[: limit or len(rows)]
    if only_type:
        targets = [r for r in targets if r["question_type"] == only_type]
    if ids:
        wanted = set(ids)
        targets = [r for r in targets if r["id"] in wanted]
    with out_path.open("a", encoding="utf-8") as out_fh:
        for i, row in enumerate(targets):
            if row["id"] in done_ids:
                continue
            t0 = time.time()

            # -- normal pipeline capture with bounded, cooldown-aware
            #    retries (no-fallback policy): a degraded capture (timeout
            #    / rate-limit) is retried after the provider's limit
            #    reset window; still-degraded → error record (never a
            #    substituted half-pipeline answer)
            capture = None
            for attempt in range(1, DEGRADED_MAX_ATTEMPTS + 1):
                try:
                    capture = capture_pipeline(pipe, row["question"], snap)
                except Exception as exc:  # noqa: BLE001
                    import traceback

                    traceback.print_exc()
                    print(
                        f"[{i+1}/{len(targets)}] {row['id']} attempt {attempt} "
                        f"raised: {exc}", flush=True)
                    capture = None
                if capture is None or not capture.get("degraded"):
                    break
                wait = _provider_cooldown_wait(pipe, model_id)
                if attempt < DEGRADED_MAX_ATTEMPTS:
                    print(
                        f"[{i+1}/{len(targets)}] {row['id']} degraded "
                        f"(attempt {attempt}/{DEGRADED_MAX_ATTEMPTS}) — "
                        f"waiting {wait:.0f}s for provider limit reset",
                        flush=True)
                    if wait > 0:
                        time.sleep(wait + _DEGRADED_RETRY_MARGIN_S)
                else:
                    print(
                        f"[{i+1}/{len(targets)}] {row['id']} degraded after "
                        f"{DEGRADED_MAX_ATTEMPTS} attempts — error record",
                        flush=True)
            if capture is None or capture.get("degraded"):
                out_fh.write(json.dumps(
                    {"id": row["id"],
                     "error": "generation_timeout",
                     "attempts": DEGRADED_MAX_ATTEMPTS},
                    ensure_ascii=False,
                ) + "\n")
                out_fh.flush()
                continue

            try:
                scores = score_sample(
                    capture, row, snap, causal_dag, k, judge=judge,
                    nodes_snap=nodes_snap,
                )
            except Exception as exc:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                print(f"[{i+1}/{len(targets)}] {row['id']} ERROR: {exc}",
                      flush=True)
                out_fh.write(json.dumps(
                    {"id": row["id"], "error": str(exc)}, ensure_ascii=False
                ) + "\n")
                out_fh.flush()
                continue

            bench = {}
            if judge is not None:
                try:
                    bench = bench_metrics_parallel(
                        judge, row["question"], capture["answer"],
                        row["gold_answer"], capture["chunk_texts"],
                        scores["_gold_evidence"], answerable=row["answerable"],
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  bench metrics failed: {exc}", flush=True)

            traversed = reconstruct_traversed(
                capture["todos"], snap.parent_of, causal_dag,
                easy_mode=not row["_children"],
            )
            ch, hp, rl = scores["chunks"], scores["hops"], scores["relations"]
            rec = {
                "id": row["id"],
                "model": model_key,
                "set": row["set"],
                "question_type": row["question_type"],
                "difficulty": row["difficulty"],
                "reasoning_type": row.get("reasoning_type", ""),
                "answerable": row["answerable"],
                "retrieved_seeds": capture["retrieved_seeds"],
                "retrieved_children": capture["retrieved_children"],
                "retrieved_evidence_relations": [
                    f"{u}-{rel}->{v}" for (u, rel, v) in traversed
                ],
                # the pipeline's FINAL selection (L2 chunks the generator
                # cites) — the scored file list
                "retrieved_files": capture["selected_files"],
                "retrieved_chunks": capture["selected_chunks"],
                "decade_filter": capture["decade_filter"],
                # Part-C fused L1 prior list (diagnostic only — not scored)
                "l1_fused_files": capture["l1_fused_files"],
                # author-filter audit: orchestrator-extracted person names
                "person_names": capture["person_names"],
                "answer": capture["answer"],
                "chunk_texts": [
                    {"filepath": c["filepath"], "title": c["title"],
                     "text": (c["text"] or "")[:600]}
                    for c in capture["chunk_texts"][:20]
                ],
                "elapsed_s": round(time.time() - t0, 1),
                "scores": {
                    "seeds_f1": scores["seeds"]["f1"],
                    "seeds_precision": scores["seeds"]["precision"],
                    "seeds_recall": scores["seeds"]["recall"],
                    # Easy rows: null (parent-only scoring, T.4 v5)
                    "children_f1": scores["children"]["f1"],
                    "children_precision": scores["children"]["precision"],
                    "children_recall": scores["children"]["recall"],
                    "relations_f1": scores["relations"].get("f1"),
                    "relations_recall": scores["relations"].get("edge_recall"),
                    "relations_precision": scores["relations"].get("edge_precision"),
                    "files_f1": scores["files"].get("f1"),
                    "files_precision": scores["files"].get("precision"),
                    "files_recall": scores["files"].get("recall"),
                    "files_hit_rate_at_k": scores["files"].get("hit_rate_at_k"),
                    "files_mrr": scores["files"].get("mrr"),
                    # v6 chunk level (graded: quoted 2, topic chunks 1)
                    "chunks_f1": ch.get("f1"),
                    "chunks_precision": ch.get("precision"),
                    "chunks_recall": ch.get("recall"),
                    "chunks_precision_graded": ch.get("precision_graded"),
                    "chunks_hit_rate_at_k": ch.get("hit_rate_at_k"),
                    "chunks_mrr": ch.get("mrr"),
                    "chunks_ndcg_at_k": ch.get("ndcg_at_k"),
                    # v6 reasoning steps (MuSiQue supporting facts)
                    "hop_recall_chunk": hp.get("hop_recall_chunk"),
                    "hop_recall_file": hp.get("hop_recall_file"),
                    "chain_complete_chunk": hp.get("chain_complete_chunk"),
                    "chain_complete_file": hp.get("chain_complete_file"),
                    "bridge_hop_chunk": hp.get("bridge_hop_chunk"),
                    # traversal fidelity diagnostics (Test T.5)
                    "relations_er_single": rl.get("er_single"),
                    "relations_dc": rl.get("dc"),
                    "relations_chain_complete": rl.get("chain_complete"),
                    # deterministic Boolean agreement (Boolesche rows only)
                    "boolean_accuracy": scores["boolean_accuracy"],
                    # audit: "exact" | "judge" | "judge_unklar" | null
                    "boolean_scoring": scores.get("boolean_scoring"),
                    "abstention_accuracy": scores["abstention_accuracy"],
                    "false_abstention": scores["false_abstention"],
                    "abstention_scoring": scores["abstention_scoring"],
                    "years_cited": scores["years_cited"],
                    "s0_exact": scores["s0_exact"],
                    "s0_gold_kept": scores["s0_gold_kept"],
                    "s0_spurious": scores["s0_spurious"],
                    "s0b_names_f1": scores["s0b_names_f1"],
                    "s0b_gold_kept": scores["s0b_gold_kept"],
                    "evidence_f1": bench.get("evidence_f1"),
                    "evidence_recall": bench.get("evidence_recall"),
                    "evidence_precision": bench.get("evidence_precision"),
                    "answer_correctness": bench.get("answer_correctness"),
                    "coverage": bench.get("coverage"),
                    "faithfulness": bench.get("faithfulness"),
                    "context_relevance": bench.get("context_relevance"),
                },
                "matched_files": scores["files"].get("matched_gold"),
                "matched_chunks": ch.get("matched"),
                "supported_steps": hp.get("supported_steps"),
                "covered_relations": scores["relations"].get("covered"),
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
            s = rec["scores"]
            child_f1 = s["children_f1"]
            print(
                f"[{i+1}/{len(targets)}] {row['id']} {rec['elapsed_s']}s | "
                f"seedF1={s['seeds_f1']:.2f} "
                f"childF1={'--' if child_f1 is None else format(child_f1, '.2f')} "
                f"relF1={s['relations_f1'] or 0:.2f} "
                f"fileF1={s['files_f1'] or 0:.2f} "
                f"hit@{k}={s['files_hit_rate_at_k'] or 0:.2f} "
                f"chunkR={s['chunks_recall'] or 0:.2f} "
                f"hops={s['hop_recall_chunk'] or 0:.2f}"
                + (
                    f" boolAcc={s['boolean_accuracy']:.2f}"
                    if s["boolean_accuracy"] is not None else ""
                )
                + (
                    f" abstain={s['abstention_accuracy']:.0f}"
                    if s["abstention_accuracy"] is not None else ""
                ),
                flush=True,
            )


# --------------------------------------------------------------------------- #
# CSV with appended retrieved columns
# --------------------------------------------------------------------------- #
def write_inference_csv(model_key: str, rows: list[dict]) -> None:
    """Per-model inference results CSV — results/v6/eval_inference_<model>.csv.

    One row per dataset item: the v6 gold columns plus the model's
    retrieved seeds / children / evidence relations / files / chunks, its
    final answer, and the full scores block (children scores are null on
    parent-only rows, T.4)."""
    p = OUT_DIR / f"{model_key}.jsonl"
    if not p.exists():
        print(f"no results for {model_key}", flush=True)
        return
    recs: dict[str, dict] = {}
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
                if "id" in r and "error" not in r:
                    recs[r["id"]] = r
            except Exception:  # noqa: BLE001
                pass

    out_path = OUT_DIR / f"eval_inference_{model_key}.csv"
    gold_cols = [c for c in rows[0] if not c.startswith("_")
                 and c not in ("contexts", "absent_terms")]
    add_cols = ["retrieved_seeds", "retrieved_children",
                "retrieved_evidence_relations", "retrieved_files",
                "retrieved_chunks", "l1_fused_files",
                "answer", "elapsed_s", "scores"]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=gold_cols + add_cols,
                           quoting=csv.QUOTE_ALL)
        w.writeheader()
        for row in rows:
            out = {c: row.get(c, "") for c in gold_cols}
            out["decomposition"] = json.dumps(row.get("decomposition") or [],
                                              ensure_ascii=False)
            r = recs.get(row["id"])
            if r:
                out["retrieved_seeds"] = "|".join(r["retrieved_seeds"])
                out["retrieved_children"] = "|".join(r["retrieved_children"])
                out["retrieved_evidence_relations"] = "|".join(
                    r["retrieved_evidence_relations"])
                out["retrieved_files"] = "|".join(r["retrieved_files"][:40])
                out["retrieved_chunks"] = "|".join(r.get("retrieved_chunks", [])[:40])
                out["l1_fused_files"] = "|".join(
                    r.get("l1_fused_files", [])[:40])
                out["answer"] = r.get("answer", "")
                out["elapsed_s"] = r.get("elapsed_s", "")
                out["scores"] = json.dumps(
                    r.get("scores", {}), ensure_ascii=False)
            w.writerow(out)
    print(f"wrote {out_path} ({len(recs)} scored rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    from v6_data import QUESTION_TYPES

    ap.add_argument("--model", choices=list(MODELS) + ["all"], default=None)
    ap.add_argument("--set", choices=["main", "diagnostic", "all"], default="all",
                    help="v6 set to run (default: both)")
    ap.add_argument("--dataset", default=None,
                    help="any JSONL/CSV file in the v6 schema (overrides --set)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--no-judge", action="store_true",
                    help="skip GraphRAG-Bench LLM metrics (retrieval F1 only)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--inference-only", action="store_true",
                    help="run all available models sequentially (no judge)")
    ap.add_argument("--only-type", choices=QUESTION_TYPES, default=None,
                    help="run only samples of this question_type (A/B testing)")
    ap.add_argument("--ids", default=None,
                    help="comma-separated sample ids to run (A/B subsets); "
                         "overrides --limit/--only-type ordering")
    ap.add_argument("--no-chunk-probe", action="store_true",
                    help="disable the chunk-probe third nominator (A/B: "
                         "pre-W4 graph-agent behavior)")
    ap.add_argument("--no-l2-fair", action="store_true",
                    help="disable round-robin L2 chunk selection (A/B: "
                         "global quality-sort behavior)")
    ap.add_argument("--no-probe-children", action="store_true",
                    help="disable probe-hit children in the reflection "
                         "pool (A/B: pre-Fix-2 behavior)")
    ap.add_argument("--no-seed-trim", action="store_true",
                    help="disable low-confidence consensus seed trimming "
                         "(A/B: pre-Fix-3 behavior)")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        for k, (m, p) in MODELS.items():
            print(f"{k:20s} {m} ({p})")
        return

    rows = load_dataset(args.set, args.dataset)
    print(f"dataset: {len(rows)} v6 rows ({args.dataset or args.set})", flush=True)
    # default lane order: live providers first (FAU), fallbacks parked
    LIVE_ORDER = ["gpt-oss-120b", "deepseek-v4-flash", "glm-5.3-free",
                  "glm-5.3-flash-orcarouter"]
    if args.inference_only or args.model == "all":
        keys = ([k for k in LIVE_ORDER if k in MODELS]
                + [k for k in MODELS if k not in LIVE_ORDER])
    else:
        keys = [args.model]
    for mk in keys:
        run_model(
            mk, rows, args.limit, args.k,
            judge_llm=not (args.no_judge or args.inference_only),
            resume=not args.no_resume,
            only_type=args.only_type,
            ids=[x.strip() for x in args.ids.split(",")] if args.ids else None,
            chunk_probe=not args.no_chunk_probe,
            l2_fair_select=not args.no_l2_fair,
            probe_children=not args.no_probe_children,
            seed_trim=not args.no_seed_trim,
        )
        write_inference_csv(mk, rows)


if __name__ == "__main__":
    main()
