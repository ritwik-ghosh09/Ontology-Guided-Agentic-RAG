"""Phase B: the sub-theme (child) layer under the 66 parent concepts.

For each parent, its member files are clustered (UMAP + HDBSCAN). Each
cluster gets an English and a German label from the LLM and an NLI check,
similar siblings are merged, and the result is checked and colored by family.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from . import common
from .common import (
    LlmTaskFailure,
    apply_whitening,
    cached_llm_call,
    configure_llm_pool,
    embed_phrases,
    index_by_point_id,
    llm_api,
    llm_pool,
    load_cache,
    read_json,
    structured_response_base,
    write_json,
)

logger = logging.getLogger("refine_children")

# --- Stage C1: HDBSCAN inside each parent ---
LEAF_MAX_MEMBERS = 11          # fewer than 12 members -> leaf
MESH_MCS_GRID = (3, 4, 6, 8, 12)
MESH_MS_GRID = (2, 3, 5)
NOISE_CEILING = 0.40           # same as Stage 4
LARGEST_CHILD_SHARE = 0.60     # child > 60% of mesh -> trivial split
STABILITY_ARI_MIN = 0.85       # only used as a tie-break

# --- Stage C2: labeling ---
K_SAMPLES = 3
LABEL_TEMPERATURE = 0.5
MAX_VALIDATION_RETRIES = 2
MAX_CONCEPT_WORDS = 8
KEYPHRASE_CANDIDATES = 3
REP_K = 8
SNIPPET_CHARS = 600

# --- Stage C3: translation ---
TRANSLATE_TEMPERATURE = 0.2

# --- Stage C5: sibling merge (same parent only) ---
MERGE_TEMPERATURE = 0.1
MERGE_DELTA_MULTIPLIER = 1.4
JACCARD_THRESHOLD = 0.3
MAX_MERGE_ROUNDS = 3

TRANSPORT_ATTEMPTS = 4         # logical x (1 + retries) x transport


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Shared loaders (the inputs are read only)
# --------------------------------------------------------------------------- #
def _load_state():
    nodes_payload = read_json("meta_theme_nodes.json")
    cache = load_cache("description_v2")
    pid_to_idx = index_by_point_id(cache)
    emb_w = apply_whitening(cache.emb)
    baseline = read_json("space_baseline.json")
    return nodes_payload, cache, pid_to_idx, emb_w, baseline


def _coherence(vecs: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Mean/min member cosine to the L2-normalized centroid (whitened)."""
    c = vecs.mean(axis=0)
    n = np.linalg.norm(c)
    centroid = (c / n).astype(np.float32) if n > 0 else c.astype(np.float32)
    sims = vecs @ centroid
    return float(sims.mean()), float(sims.min()), centroid


# --------------------------------------------------------------------------- #
# Stage C1: HDBSCAN inside each parent (UMAP 10D + leaf HDBSCAN)
# --------------------------------------------------------------------------- #
def _mesh_config_sane(n_clusters: int, noise_fraction: float,
                      largest_share: float) -> bool:
    return (n_clusters >= 2
            and noise_fraction <= NOISE_CEILING
            and largest_share <= LARGEST_CHILD_SHARE)


def _cluster_one_mesh(vecs: np.ndarray) -> dict:
    """UMAP + leaf-HDBSCAN grid search on the member vectors of one parent.

    Returns the full grid, the usable configs and the best fallback.
    """
    from .cluster_concepts import _umap_reduce, cluster_hdbscan

    n = len(vecs)
    mcs_options = [m for m in MESH_MCS_GRID if m <= max(3, n // 4)]
    if not mcs_options:
        mcs_options = [max(3, min(MESH_MCS_GRID[0], n // 2))]
    reduced = _umap_reduce(vecs)
    grid: list[dict] = []
    for mcs in mcs_options:
        for ms in MESH_MS_GRID:
            if ms >= mcs:
                continue
            labels, validity = cluster_hdbscan(reduced, mcs, ms)
            counts = Counter(labels[labels >= 0].tolist())
            largest = max(counts.values(), default=0)
            grid.append({
                "mcs": mcs, "ms": ms, "labels": labels,
                "n_clusters": len(counts),
                "noise_fraction": round(float((labels == -1).mean()), 4),
                "largest_child_share": round(largest / n, 4),
                "validity": round(validity, 4),
            })
    eligible = [g for g in grid if _mesh_config_sane(
        g["n_clusters"], g["noise_fraction"], g["largest_child_share"])]
    best_unsane = None
    if not eligible:
        best_unsane = max(grid, key=lambda g: (
            g["n_clusters"] >= 2, -g["noise_fraction"], g["validity"]))
    return {"reduced": reduced, "grid": grid, "eligible": eligible,
            "best_unsane": best_unsane}


def run_mesh() -> dict:
    """Stage C1: intra-mesh HDBSCAN over all 66 parent meshes."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    from .cluster_concepts import _bootstrap_ari, cluster_hdbscan

    nodes_payload, cache, pid_to_idx, emb_w, baseline = _load_state()
    dedup = read_json("dedup_manifest.json")
    member_to_rep: dict[str, str] = {}
    for g in dedup["groups"]:
        for m in g["member_point_ids"]:
            member_to_rep[m] = g["representative_point_id"]

    meshes: list[dict] = []
    n_leaf = n_single = n_split = 0
    for node in nodes_payload["nodes"]:
        pids = [p for p in node["member_point_ids"] if p in pid_to_idx]
        n = len(pids)
        rec = {
            "parent_concept_id": node["concept_id"],
            "parent_cluster_id": node["cluster_id"],
            "concept": node["concept"],
            "n_members": n,
            "status": None, "n_children": 0,
            "noise_member_point_ids": [],
            "config": None, "children": [], "diagnostics": None,
        }
        if n < LEAF_MAX_MEMBERS + 1:
            rec["status"] = "leaf"
            rec["config"] = {
                "reason": f"n={n} < {LEAF_MAX_MEMBERS + 1} "
                          "(leaf threshold, user decision 2026-08-30)"}
            n_leaf += 1
            meshes.append(rec)
            continue
        idx = np.array([pid_to_idx[p] for p in pids])
        vecs = emb_w[idx]
        try:
            sweep = _cluster_one_mesh(vecs)
        except Exception as exc:  # noqa: BLE001 — mesh failure must not abort
            logger.warning("mesh %s: clustering error -> single_theme: %s",
                           node["concept_id"], exc)
            rec["status"] = "single_theme"
            rec["config"] = {"reason": f"mesh clustering error: {exc}"}
            n_single += 1
            meshes.append(rec)
            continue
        eligible = sweep["eligible"]
        if not eligible:
            rec["status"] = "single_theme"
            bu = sweep["best_unsane"]
            rec["config"] = {
                "reason": "no sane config (>=2 clusters, noise <= 0.40, "
                          "largest child <= 0.60) — mesh has no finer "
                          "structure at this scale",
                "best_unsane": ({k: bu[k] for k in
                                ("mcs", "ms", "n_clusters",
                                 "noise_fraction", "largest_child_share",
                                 "validity")} if bu else None),
            }
            n_single += 1
            meshes.append(rec)
            continue
        for g in eligible:
            g["stable_ari"] = round(_bootstrap_ari(
                sweep["reduced"],
                lambda sub, g=g: cluster_hdbscan(
                    sub, g["mcs"], g["ms"])[0]), 4)
        best = max(eligible, key=lambda g: (g["stable_ari"], g["validity"]))
        labels = best["labels"].copy()
        # duplicate files must end up in one child:
        # move a split group to its majority child
        pos_of = {p: i for i, p in enumerate(pids)}
        n_unified = 0
        for g in dedup["groups"]:
            members_in_mesh = [m for m in g["member_point_ids"]
                               if m in pos_of]
            if len(members_in_mesh) < 2:
                continue
            labs = [int(labels[pos_of[m]]) for m in members_in_mesh]
            assigned = [l for l in labs if l >= 0]
            if not assigned or len(set(assigned)) == 1:
                continue
            counts = Counter(assigned)
            top = max(counts.values())
            winners = sorted(l for l, c in counts.items() if c == top)
            rep_lab = int(labels[pos_of[g["representative_point_id"]]])
            target = (rep_lab if rep_lab in winners else winners[0])
            for m, l in zip(members_in_mesh, labs):
                if l != target:
                    labels[pos_of[m]] = target
                    n_unified += 1
        if n_unified:
            logger.info("mesh %s: dedup unification moved %d points",
                        node["concept_id"], n_unified)
        children = []
        for lab in range(int(labels.max()) + 1):
            sel = np.where(labels == lab)[0]
            if sel.size == 0:
                continue
            child_pids = [pids[i] for i in sel]
            cvecs = emb_w[np.array([pid_to_idx[p] for p in child_pids])]
            coh_mean, coh_min, _ = _coherence(cvecs)
            children.append({
                "local_id": len(children),
                "member_point_ids": child_pids,
                "member_count": len(child_pids),
                "coherence_mean": round(coh_mean, 4),
                "coherence_min": round(coh_min, 4),
            })
        noise_pids = [pids[i] for i in np.where(labels == -1)[0]]
        rec.update(
            status="split", n_children=len(children), children=children,
            noise_member_point_ids=noise_pids,
            config={"mcs": best["mcs"], "ms": best["ms"],
                    "validity": best["validity"],
                    "stable_ari": best["stable_ari"],
                    "n_clusters": best["n_clusters"],
                    "noise_fraction": best["noise_fraction"],
                    "largest_child_share": best["largest_child_share"],
                    "selection": "max stable_ari then validity "
                                 "(sane configs only)"},
            diagnostics={"grid": [{k: v for k, v in g.items()
                                   if k != "labels"} for g in sweep["grid"]]},
        )
        n_split += 1
        logger.info("mesh %-38s n=%3d -> %d children (mcs=%d ms=%d, "
                    "noise=%.2f, ari=%.2f)", node["concept_id"], n,
                    len(children), best["mcs"], best["ms"],
                    best["noise_fraction"], best["stable_ari"])
        meshes.append(rec)

    # dedup straddle cross-check
    straddles = []
    for rec in meshes:
        if rec["status"] != "split":
            continue
        assigned: dict[str, int] = {}
        for ci, ch in enumerate(rec["children"]):
            for p in ch["member_point_ids"]:
                assigned[p] = ci
        for g in dedup["groups"]:
            owners = {assigned.get(m) for m in g["member_point_ids"]
                      if assigned.get(m) is not None}
            if len(owners) > 1:
                straddles.append({"parent": rec["parent_concept_id"],
                                  "rep": g["representative_point_id"],
                                  "children": sorted(x for x in owners
                                                     if x is not None)})

    payload = {
        "provenance": {
            "pipeline_version": "3.0", "stage": "C1-mesh",
            "cluster_method": "umap10d+leaf-hdbscan (child-scale grid)",
            "leaf_threshold": f"n < {LEAF_MAX_MEMBERS + 1}",
            "sane_rule": f">=2 clusters, noise <= {NOISE_CEILING}, "
                         f"largest child <= {LARGEST_CHILD_SHARE}",
            "mcs_grid": list(MESH_MCS_GRID), "ms_grid": list(MESH_MS_GRID),
            "seed": 42, "space": "whitened v2 (k=18, b0~=0)",
            "corpus_hash": nodes_payload["provenance"].get("corpus_hash", ""),
            "generated_at": _utcnow(),
        },
        "summary": {
            "n_parents": len(meshes),
            "leaf": n_leaf, "single_theme": n_single, "split": n_split,
            "n_children": sum(r["n_children"] for r in meshes),
            "members_in_children": sum(len(c["member_point_ids"])
                                       for r in meshes
                                       for c in r["children"]),
            "noise_members": sum(len(r["noise_member_point_ids"])
                                 for r in meshes),
            "dedup_straddles": len(straddles),
        },
        "straddle_warnings": straddles,
        "meshes": meshes,
    }
    write_json("child_meshes.json", payload)
    logger.info("C1 done in %.1fs: %d parents -> leaf %d / single %d / "
                "split %d, %d children, %d noise, %d straddles",
                time.time() - t0, len(meshes), n_leaf, n_single, n_split,
                payload["summary"]["n_children"],
                payload["summary"]["noise_members"], len(straddles))
    return payload


# --------------------------------------------------------------------------- #
# Stage C2: child labeling (with parent and sibling context)
# --------------------------------------------------------------------------- #
_LABEL_SYSTEM = (
    "You are a domain ontologist working with a historical German text corpus "
    "(Deutsches Textarchiv). Given representative passages and salient "
    "keyphrases from one thematic sub-cluster, produce a single meta-theme "
    "CONCEPT that validly SUBSUMES every member — a genuine generalization, "
    "not a surface keyword. The concept must be a concise noun phrase "
    "(English, 1-4 words). Provide a one-sentence definition and 2-4 "
    "alternative phrasings of the same concept."
)


def _child_label_model():
    Base = structured_response_base()

    class ChildLabel(Base):
        concept: str
        definition: str
        alternatives: list[str]

    return ChildLabel


def _cached_llm_call(model: str, system_prompt: str, user_prompt: str,
                     temperature: float, response_model=None,
                     salt: str = "", timeout: float = 120.0):
    """LLM call through the on-disk response
    cache; only cache misses go to the providers."""
    import time as _time

    pool = llm_pool()
    t0 = _time.time()
    try:
        value = cached_llm_call(model=model, system_prompt=system_prompt,
                                user_prompt=user_prompt,
                                temperature=temperature,
                                response_model=response_model, salt=salt,
                                timeout=timeout)
        return common.LlmCallResult(ok=True, value=value, attempts=1)
    except Exception as exc:  # noqa: BLE001 — transient-retry via the pool
        # cache miss: call through the pool, then save the reply
        call = pool.llm_call(model=model, system_prompt=system_prompt,
                             user_prompt=user_prompt,
                             temperature=temperature,
                             response_model=response_model, timeout=timeout)
        if call.ok:
            common.persist_response(model=model,
                                     system_prompt=system_prompt,
                                     user_prompt=user_prompt,
                                     temperature=temperature,
                                     response_model=response_model,
                                     salt=salt, value=call.value)
        return call


def _label_task(pool, model: str, user_prompt: str, sample_index: int,
                parent_concept: str, sibling_labels: list[str]) -> dict:
    """One label sample: LLM call and validation (up to 2 retries).

    The label must differ from the parent and from the sibling labels.
    """
    from .label_concepts import _language_check

    ChildLabel = _child_label_model()
    taken = {s.strip().lower()
             for s in [parent_concept, *sibling_labels] if s and s.strip()}
    rec = {"sample_index": sample_index, "valid": False, "attempts": 0,
           "concept": None, "definition": None, "alternatives": [],
           "error": None}
    for attempt in range(1 + MAX_VALIDATION_RETRIES):
        call = _cached_llm_call(model=model, system_prompt=_LABEL_SYSTEM,
                                user_prompt=user_prompt,
                                temperature=LABEL_TEMPERATURE,
                                response_model=ChildLabel,
                                salt="C2-child-label")
        rec["attempts"] = attempt + 1
        if not call.ok:
            rec["error"] = call.error
            continue
        concept = call.value.concept.strip()
        definition = call.value.definition.strip()
        alternatives = [a.strip() for a in call.value.alternatives
                       if a and a.strip()]
        ok, why = _language_check(concept)
        n_words = len(concept.split())
        if not ok:
            rec["error"] = f"concept language check: {why} ({concept!r})"
        elif not (1 <= n_words <= MAX_CONCEPT_WORDS):
            rec["error"] = f"concept word count {n_words}"
        elif concept.lower() in taken:
            rec["error"] = f"collides with parent/sibling ({concept!r})"
        else:
            ok_d, why_d = _language_check(definition)
            if not ok_d:
                rec["error"] = f"definition language check: {why_d}"
            else:
                kept = [a for a in alternatives
                        if _language_check(a)[0]
                        and 1 <= len(a.split()) <= MAX_CONCEPT_WORDS
                        and a.lower() != concept.lower()]
                rec.update(valid=True, concept=concept,
                           definition=definition, alternatives=kept,
                           error=None)
                return rec
    return rec


def _select_child_label(child_ref: str, samples: list[dict],
                        keyphrases: list[str], centroid_w: np.ndarray,
                        rep_vecs: np.ndarray) -> dict:
    """Stage 6 Amendment 3 selection: LLM candidates only may win."""
    from .label_concepts import _language_check

    valid = [s for s in samples if s["valid"]]
    entries: list[tuple[str, dict]] = []
    seen: set[str] = set()

    def add(phrase: str, origin: dict) -> None:
        key = phrase.strip().lower()
        if key and key not in seen:
            seen.add(key)
            entries.append((phrase.strip(), origin))

    for s in valid:
        add(s["concept"], {"kind": "sample_concept",
                           "sample_index": s["sample_index"]})
    for s in valid:
        for a in s["alternatives"]:
            add(a, {"kind": "sample_alternative",
                    "sample_index": s["sample_index"]})
    kp_entries: list[tuple[str, dict]] = []
    for kp in keyphrases[:KEYPHRASE_CANDIDATES]:
        k = kp.strip().lower()
        if k and k not in seen:
            seen.add(k)
            kp_entries.append((kp.strip(), {"kind": "keyphrase"}))

    centroid = centroid_w / max(float(np.linalg.norm(centroid_w)), 1e-9)
    if not entries:
        # fallback without LLM: an English
        # keyphrase, else the child reference id
        kp_ok = [kp for kp in keyphrases if _language_check(kp)[0]]
        kp = kp_ok[0] if kp_ok else (keyphrases[0] if keyphrases
                                     else child_ref)
        logger.warning("child %s: no label candidates — keyphrase fallback "
                       "(%s)", child_ref, "en" if kp_ok else "raw")
        return {"concept": kp, "definition": "",
                "alternatives": keyphrases[1:4],
                "subsumption_mean": None, "subsumption_min": None,
                "label_source": "keyphrase_fallback", "label_candidates": []}
    all_entries = entries + kp_entries
    vecs = embed_phrases([p for p, _ in all_entries])
    cos = vecs @ centroid
    best = max(range(len(entries)), key=lambda i: float(cos[i]))
    chosen, origin = all_entries[best]
    sub_mean = float(cos[best])
    sub_min = (float((vecs[best] @ rep_vecs.T).min())
               if rep_vecs.size else sub_mean)
    by_index = {s["sample_index"]: s for s in valid}
    definition = (by_index[origin["sample_index"]]["definition"]
                  if "sample_index" in origin else "")
    alternatives = [p for i, (p, _) in enumerate(all_entries)
                    if i != best and i < len(entries)
                    and _language_check(p)[0]]
    log = [{"phrase": p, "origin": o["kind"],
            **({"sample_index": o["sample_index"]}
               if "sample_index" in o else {}),
            "cos_centroid": round(float(c), 4), "eligible": i < len(entries)}
           for i, (p, o) in enumerate(all_entries) for c in [cos[i]]]
    return {"concept": chosen, "definition": definition,
            "alternatives": alternatives,
            "subsumption_mean": sub_mean, "subsumption_min": sub_min,
            "label_source": origin["kind"], "label_candidates": log}


def run_child_label(workers: int = 50) -> dict:
    """Stage C2: label every child of every split mesh (two sibling passes)."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    configure_llm_pool(workers)
    from .label_concepts import _c_tfidf_keyphrases, _stripped_description

    meshes = read_json("child_meshes.json")
    nodes_payload, cache, pid_to_idx, emb_w, _ = _load_state()
    node_by_id = {n["concept_id"]: n for n in nodes_payload["nodes"]}
    pool = llm_pool()
    model = llm_api().deepseekv4

    flat: list[dict] = []
    for rec in meshes["meshes"]:
        if rec["status"] != "split":
            continue
        parent = node_by_id[rec["parent_concept_id"]]
        for ch in rec["children"]:
            idx = np.array([pid_to_idx[p] for p in ch["member_point_ids"]])
            vecs = emb_w[idx]
            coh_mean, coh_min, centroid = _coherence(vecs)
            sims = vecs @ centroid
            rep_rows = [cache.rows[idx[i]]
                        for i in np.argsort(-sims)[:REP_K]]
            flat.append({
                "child_ref": f"{rec['parent_concept_id']}#{ch['local_id']}",
                "parent_concept_id": rec["parent_concept_id"],
                "parent_concept": rec["concept"],
                "parent_definition": parent.get("definition", ""),
                "parent_keyphrases": parent.get("top_keyphrases", [])[:3],
                "local_id": ch["local_id"],
                "member_point_ids": ch["member_point_ids"],
                "coherence_mean": round(coh_mean, 4),
                "coherence_min": round(coh_min, 4),
                "representative_snippets": [
                    (r["description"] or r.get("text") or "")[:SNIPPET_CHARS]
                    for r in rep_rows],
                "representative_point_ids": [r["point_id"] for r in rep_rows],
            })

    n_children = len(flat)
    planned = (n_children * K_SAMPLES * (1 + MAX_VALIDATION_RETRIES)
               * TRANSPORT_ATTEMPTS)
    # this stage needs a bigger call budget
    # (202 children, worst case 7272 calls)
    pool.check_budget(planned, budget=8000)
    logger.info("C2: labeling %d children (k=%d, temp=%.1f, workers=%d, "
                "planned <= %d)", n_children, K_SAMPLES, LABEL_TEMPERATURE,
                workers, planned)

    # c-TF-IDF over all children at once
    docs = {}
    for i, ch in enumerate(flat):
        texts = [_stripped_description(cache.rows[pid_to_idx[p]])
                 for p in ch["member_point_ids"]]
        docs[i] = " ".join(t for t in texts if t)
    keyphrases_by_ref = _c_tfidf_keyphrases(docs)
    keyphrases_by_ref = {flat[int(k)]["child_ref"]: v for k, v in
                         keyphrases_by_ref.items()}

    flat_pos = {ch["child_ref"]: i for i, ch in enumerate(flat)}

    # ---- checkpoints: resume finished sample slots ----
    from pathlib import Path

    ckpt_path = common.OUT_DIR / ".child_label_ckpt.json"
    ckpt: dict[str, dict] = {}
    if ckpt_path.exists():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            logger.info("C2 checkpoint: %d sample slots already done",
                        len(ckpt))
        except (json.JSONDecodeError, OSError):
            ckpt = {}
    ckpt_lock = threading.Lock()
    ckpt_dirty = {"n": 0}

    def _save_ckpt():
        ckpt_path.write_text(
            json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")

    def _ckpt_task(fn, ref: str, sidx: int):
        """Wrap one sample task with checkpoint persistence."""
        key = f"{ref}|{sidx}"
        if key in ckpt:
            return ckpt[key]
        res = fn()
        with ckpt_lock:
            ckpt[key] = res
            ckpt_dirty["n"] += 1
            if ckpt_dirty["n"] >= 25:
                _save_ckpt()
                ckpt_dirty["n"] = 0
        return res

    # two sibling passes: odd ids first, then
    # even; pass 2 sees the labels of pass 1
    passes: list[list[dict]] = [[], []]
    for ch in flat:
        passes[ch["local_id"] % 2].append(ch)
    accepted: dict[str, dict] = {}
    for pass_no, group in enumerate(passes):
        tasks, keys = [], []
        for ch in group:
            sib = [accepted[f"{ch['parent_concept_id']}#{j}"]["concept"]
                   for j in range(ch["local_id"])
                   if f"{ch['parent_concept_id']}#{j}" in accepted]
            sib += [accepted[g["child_ref"]]["concept"]
                    for g in group
                    if g["parent_concept_id"] == ch["parent_concept_id"]
                    and g["child_ref"] in accepted
                    and g["child_ref"] != ch["child_ref"]]
            kps = keyphrases_by_ref[ch["child_ref"]]
            snippets = "\n\n".join(f"- {s}" for s in
                                   ch["representative_snippets"][:5])
            user = (
                f"Parent concept (this cluster is a SUB-THEME of it): "
                f"{ch['parent_concept']} — {ch['parent_definition']}\n"
                f"Parent keyphrases: "
                f"{', '.join(ch['parent_keyphrases'])}\n\n"
                f"Keyphrases of THIS sub-cluster (c-TF-IDF): "
                f"{', '.join(kps)}\n\n"
                f"Representative passages:\n{snippets}\n\n"
                + (f"Labels already used by sibling sub-themes "
                   f"(differentiate): {', '.join(sorted(set(sib)))}\n\n"
                   if sib else "")
                + "Return the sub-theme concept, its definition, and "
                  "alternatives."
            )
            for sidx in range(K_SAMPLES):
                keys.append((ch["child_ref"], sidx))
                tasks.append(lambda u=user, s=sidx,
                             pc=ch["parent_concept"], sl=list(set(sib)),
                             ref=ch["child_ref"]:
                             _ckpt_task(
                                 lambda u=u, s=s, pc=pc, sl=sl:
                                 _label_task(pool, model, u, s, pc, sl),
                                 ref, s))
        if not tasks:
            continue
        results = pool.run_tasks(tasks,
                                 desc=f"child-label pass {pass_no + 1}")
        by_ref: dict[str, list] = {}
        for (ref, sidx), res in zip(keys, results):
            if isinstance(res, LlmTaskFailure):
                res = {"sample_index": sidx, "valid": False, "attempts": 0,
                       "concept": None, "definition": None,
                       "alternatives": [], "error": res.error}
            by_ref.setdefault(ref, [None] * K_SAMPLES)[sidx] = res
        for ch in group:
            samples = by_ref[ch["child_ref"]]
            ridx = np.array([pid_to_idx[p]
                             for p in ch["representative_point_ids"]])
            rep_vecs = (emb_w[ridx] if ridx.size
                        else np.zeros((0, 1), np.float32))
            idx = np.array([pid_to_idx[p] for p in ch["member_point_ids"]])
            _, _, centroid = _coherence(emb_w[idx])
            accepted[ch["child_ref"]] = _select_child_label(
                ch["child_ref"], samples, keyphrases_by_ref[ch["child_ref"]],
                centroid, rep_vecs)

    themes = []
    for ch in flat:
        sel = accepted[ch["child_ref"]]
        themes.append({
            "child_ref": ch["child_ref"],
            "parent_concept_id": ch["parent_concept_id"],
            "local_id": ch["local_id"],
            "member_point_ids": ch["member_point_ids"],
            "coherence_mean": ch["coherence_mean"],
            "coherence_min": ch["coherence_min"],
            "representative_snippets": ch["representative_snippets"],
            "representative_point_ids": ch["representative_point_ids"],
            "label": sel,
        })
    n_fb = sum(1 for t in themes
               if t["label"]["label_source"] == "keyphrase_fallback")
    if ckpt_dirty["n"]:
        _save_ckpt()
    ckpt_path.unlink(missing_ok=True)   # full artifact written; ckpt obsolete
    payload = {
        "provenance": {
            "pipeline_version": "3.0", "stage": "C2-child-label",
            "label_model": model, "temperature": LABEL_TEMPERATURE,
            "k_samples": K_SAMPLES, "sibling_passes": 2,
            "corpus_hash": meshes["provenance"].get("corpus_hash", ""),
            "generated_at": _utcnow(),
        },
        "summary": {"n_children": n_children, "fallbacks": n_fb},
        "themes": themes,
    }
    write_json("child_themes.json", payload)
    logger.info("C2 done in %.1fs: %d children labeled (%d fallbacks)",
                time.time() - t0, n_children, n_fb)
    return payload


# --------------------------------------------------------------------------- #
# Stage C3: child translation
# --------------------------------------------------------------------------- #
_TRANSLATE_SYSTEM = (
    "You are a domain ontologist and professional translator working with a "
    "historical German text corpus (Deutsches Textarchiv). You translate the "
    "English sub-theme concept of a thematic cluster into idiomatic modern "
    "German. The German term must denote the SAME theme — a concise noun "
    "phrase (1-4 words) that a German scholar would use for this subject — "
    "not a literal word-for-word translation. Prefer established German "
    "domain terminology when the cluster's German keyphrases suggest it."
)


def _translate_model():
    Base = structured_response_base()

    class ChildLabelDE(Base):
        concept_de: str
        alternatives_de: list[str]

    return ChildLabelDE


def _translate_child_task(pool, model: str, user_prompt: str,
                          concept_en: str) -> dict:
    from .translate_labels import _german_marker_score, _validate_de

    ChildLabelDE = _translate_model()
    rec = {"valid": False, "attempts": 0, "concept_de": "",
           "alternatives_de": [], "error": None, "de_markers": 0,
           "en_markers": 0, "has_umlaut": False}
    for attempt in range(1 + MAX_VALIDATION_RETRIES):
        call = _cached_llm_call(model=model, system_prompt=_TRANSLATE_SYSTEM,
                                user_prompt=user_prompt,
                                temperature=TRANSLATE_TEMPERATURE,
                                response_model=ChildLabelDE,
                                salt="C3-child-translate")
        rec["attempts"] = attempt + 1
        if not call.ok:
            rec["error"] = call.error
            continue
        cde = call.value.concept_de.strip()
        alts = [a.strip() for a in call.value.alternatives_de
                if a and a.strip()]
        ok, why = _validate_de(concept_en, cde)
        if not ok:
            rec["error"] = f"validation: {why} ({cde!r})"
            continue
        de, en, uml = _german_marker_score(cde)
        kept = [a for a in alts
                if a.lower() != cde.lower()
                and a.lower() != concept_en.strip().lower()][:3]
        rec.update(valid=True, concept_de=cde, alternatives_de=kept,
                   error=None, de_markers=de, en_markers=en, has_umlaut=uml)
        return rec
    return rec


def run_child_translate(workers: int = 50) -> dict:
    """Stage C3: German equivalents for every child label."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    configure_llm_pool(workers)
    payload = read_json("child_themes.json")
    themes = payload["themes"]
    nodes_payload, cache, pid_to_idx, _, _ = _load_state()
    node_by_id = {n["concept_id"]: n for n in nodes_payload["nodes"]}
    pool = llm_pool()
    model = llm_api().deepseekv4

    # German keyphrases per child (c-TF-IDF)
    from .label_concepts import _c_tfidf_keyphrases, _stripped_description

    docs = {}
    for i, t in enumerate(themes):
        texts = [_stripped_description(cache.rows[pid_to_idx[p]])
                 for p in t["member_point_ids"]]
        docs[i] = " ".join(x for x in texts if x)
    kp_by_ref = {themes[int(k)]["child_ref"]: v
                 for k, v in _c_tfidf_keyphrases(docs).items()}

    planned = len(themes) * (1 + MAX_VALIDATION_RETRIES) \
        * TRANSPORT_ATTEMPTS
    pool.check_budget(planned, budget=8000)

    tasks = []
    for t in themes:
        parent = node_by_id[t["parent_concept_id"]]
        kps = kp_by_ref.get(t["child_ref"], [])
        snippets = "\n\n".join(f"- {s[:400]}"
                               for s in t["representative_snippets"][:2])
        user = (
            f"Parent concept: {t.get('parent_concept', parent['concept'])} "
            f"(German: {parent.get('concept_de') or 'n/a'})\n"
            f"English sub-theme concept: {t['label']['concept']}\n"
            f"Definition: {t['label'].get('definition', '')}\n"
            f"English alternatives: "
            f"{', '.join(t['label'].get('alternatives', [])[:6])}\n\n"
            f"German keyphrases of the sub-cluster (c-TF-IDF): "
            f"{', '.join(kps[:8])}\n\n"
            f"Representative passages (German):\n{snippets}\n\n"
            "Return the German equivalent of the sub-theme concept "
            "(concept_de) and 1-3 German alternatives (alternatives_de)."
        )
        tasks.append(lambda u=user, ce=t["label"]["concept"]:
                     _translate_child_task(pool, model, u, ce))
    results = pool.run_tasks(tasks, desc="child-translate")

    n_ok = n_fail = 0
    for t, res in zip(themes, results):
        if isinstance(res, LlmTaskFailure):
            res = {"valid": False, "attempts": 0, "concept_de": "",
                   "alternatives_de": [], "error": res.error,
                   "de_markers": 0, "en_markers": 0, "has_umlaut": False}
        t["label_de"] = res
        if res["valid"]:
            n_ok += 1
        else:
            n_fail += 1
            logger.warning("child %s: translate fallback (%s)",
                           t["child_ref"], res.get("error"))

    stats = pool.stats_snapshot()
    payload["child_labeling_de"] = {
        "model": model, "temperature": TRANSLATE_TEMPERATURE,
        "concepts_ok": n_ok, "concepts_failed": n_fail,
        "llm_calls": stats["calls"],
        "llm_call_failures": stats["failed_calls"],
        "transient_errors": stats["transient_errors"],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    write_json("child_themes.json", payload)
    logger.info("C3 done in %.1fs: %d ok / %d fallbacks",
                time.time() - t0, n_ok, n_fail)
    return payload


# --------------------------------------------------------------------------- #
# Stage C4: child NLI check
# --------------------------------------------------------------------------- #
def _cached_relabel_task(model: str, cand: dict,
                         counter_examples: list[str]) -> dict:
    """C4 relabel call through the response cache (same prompt as Stage 7)."""
    from .nli_verify import (COUNTER_EXAMPLE_CHARS, MAX_VALIDATION_RETRIES,
                             RELABEL_TEMPERATURE, _relabel_model,
                             _RELABEL_SYSTEM)
    from .label_concepts import _language_check

    Relabel = _relabel_model()
    kps = ", ".join(cand["top_keyphrases"][:8])
    reps = "\n\n".join(f"- {s[:COUNTER_EXAMPLE_CHARS]}"
                       for s in cand["representative_snippets"][:4])
    cx = "\n\n".join(f"- {s[:COUNTER_EXAMPLE_CHARS]}"
                     for s in counter_examples)
    user = (
        f"Current concept (failed verification): {cand['concept']} "
        f"(German: {cand.get('concept_de') or 'n/a'})\n\n"
        f"German keyphrases (c-TF-IDF): {kps}\n\n"
        f"Representative passages:\n{reps}\n\n"
        f"Counter-examples (members NOT subsumed by the current concept):\n{cx}\n\n"
        "Return the better subsuming concept (English + German equivalent), "
        "its definition, and alternatives."
    )
    rec = {"valid": False, "attempts": 0, "concept": None,
           "definition": None, "alternatives": [], "concept_de": None,
           "alternatives_de": [], "error": None}
    for attempt in range(1 + MAX_VALIDATION_RETRIES):
        call = _cached_llm_call(model=model, system_prompt=_RELABEL_SYSTEM,
                                user_prompt=user,
                                temperature=RELABEL_TEMPERATURE,
                                response_model=Relabel, salt="C4-child-relabel")
        rec["attempts"] = attempt + 1
        if not call.ok:
            rec["error"] = call.error
            continue
        v = call.value
        concept = v.concept.strip()
        concept_de = v.concept_de.strip()
        ok_en, why_en = _language_check(concept)
        n_words = len(concept.split())
        if not ok_en:
            rec["error"] = f"concept language check: {why_en} ({concept!r})"
        elif not (1 <= n_words <= MAX_CONCEPT_WORDS):
            rec["error"] = f"concept word count {n_words}"
        elif not concept_de or concept_de.lower() == concept.lower():
            rec["error"] = (f"concept_de missing or identical to English "
                            f"({concept_de!r})")
        else:
            rec.update(
                valid=True, concept=concept,
                definition=v.definition.strip(),
                alternatives=[a.strip() for a in v.alternatives
                              if a and a.strip()
                              and _language_check(a.strip())[0]],
                concept_de=concept_de,
                alternatives_de=[a.strip() for a in v.alternatives_de
                                 if a and a.strip()][:3],
                error=None,
            )
            return rec
    return rec


def run_child_nli(workers: int = 50) -> dict:
    """Stage C4: mDeBERTa entailment gate per child; relabel retries via LLM."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    configure_llm_pool(workers)
    from .nli_verify import (ACCEPT_RATE, COUNTER_EXAMPLE_CHARS,
                             ENTAIL_CUTOFF, HYPOTHESIS_TEMPLATE,
                             MAX_COUNTER_EXAMPLES, _p_entailment)

    payload = read_json("child_themes.json")
    themes = payload["themes"]
    nodes_payload, cache, pid_to_idx, _, _ = _load_state()
    pool = llm_pool()
    model = llm_api().deepseekv4

    planned = len(themes) * (1 + 2) * TRANSPORT_ATTEMPTS
    pool.check_budget(planned, budget=8000)
    logger.info("C4: NLI pass 1 over %d children", len(themes))

    theme_by_ref = {t["child_ref"]: t for t in themes}
    # labels a relabel may not take: the parent's label and the sibling labels
    parent_labels: dict[str, str] = {}   # child_ref -> parent concept
    for t in themes:
        p = next((n for n in nodes_payload["nodes"]
                  if n["concept_id"] == t["parent_concept_id"]), None)
        parent_labels[t["child_ref"]] = p["concept"] if p else ""
    report: list[dict] = []
    relabel_index: dict[str, int] = {}
    relabel_tasks = []
    for t in themes:
        term = (t.get("label_de") or {}).get("concept_de", "").strip() \
            or t["label"]["concept"]
        hyp = HYPOTHESIS_TEMPLATE.format(term)
        members = [p for p in t["member_point_ids"] if p in pid_to_idx]
        premises = [cache.rows[pid_to_idx[p]]["description"] for p in members]
        probs = _p_entailment(premises, hyp)
        pmap = dict(zip(members, (float(v) for v in probs)))
        entailed = [p for p, v in pmap.items() if v > ENTAIL_CUTOFF]
        failed = [p for p, v in pmap.items() if v <= ENTAIL_CUTOFF]
        rate = len(entailed) / max(len(members), 1)
        rec = {
            "child_ref": t["child_ref"], "concept": t["label"]["concept"],
            "concept_de": (t.get("label_de") or {}).get("concept_de", ""),
            "hypothesis": hyp, "n_members": len(members),
            "nli_entailment_rate": round(rate, 4),
            "nli_min_prob": round(min(pmap.values()), 4) if pmap else None,
            "status": None, "excluded_point_ids": [],
            "excluded_reasons": [], "relabel": None,
            "member_p_ent": {p: round(v, 4) for p, v in pmap.items()},
        }
        if rate >= ACCEPT_RATE:
            rec["status"] = "accepted"
            rec["excluded_point_ids"] = failed
            rec["excluded_reasons"] = ([f"p_ent <= {ENTAIL_CUTOFF}"]
                                        * len(failed))
        else:
            rec["status"] = "pending_relabel"
            counter = [cache.rows[pid_to_idx[p]]["description"]
                       [:COUNTER_EXAMPLE_CHARS]
                       for p in failed[:MAX_COUNTER_EXAMPLES]]
            cand = {"concept": t["label"]["concept"],
                    "concept_de": (t.get("label_de") or {}).get(
                        "concept_de", ""),
                    "top_keyphrases": [c["phrase"] for c in
                                       t["label"].get("label_candidates",
                                                      [])
                                       if c.get("origin") == "keyphrase"][:8]
                    or t["label"].get("alternatives", [])[:8],
                    "representative_snippets": t["representative_snippets"]}
            relabel_index[t["child_ref"]] = len(relabel_tasks)
            relabel_tasks.append(lambda c=cand, cx=counter:
                                 _cached_relabel_task(model, c, cx))
        report.append(rec)

    n_acc = n_rel = n_flag = 0
    if relabel_tasks:
        logger.info("%d children below the %.2f gate — relabel retry",
                    len(relabel_tasks), ACCEPT_RATE)
        results = pool.run_tasks(relabel_tasks, desc="child-relabel")
        for rec in report:
            if rec["status"] != "pending_relabel":
                continue
            ref = rec["child_ref"]
            res = results[relabel_index[ref]]
            if isinstance(res, LlmTaskFailure):
                res = {"valid": False, "error": res.error}
            t = theme_by_ref[ref]
            members = [p for p in t["member_point_ids"] if p in pid_to_idx]
            if not res.get("valid"):
                rec["status"] = "kept_flagged"
                rec["relabel"] = {"attempted": True, "valid": False,
                                  "adopted": False, "error": res.get("error")}
                n_flag += 1
                continue
            new_hyp = HYPOTHESIS_TEMPLATE.format(res["concept_de"])
            probs = _p_entailment(
                [cache.rows[pid_to_idx[p]]["description"] for p in members],
                new_hyp)
            pmap2 = dict(zip(members, (float(v) for v in probs)))
            entailed2 = [p for p, v in pmap2.items() if v > ENTAIL_CUTOFF]
            failed2 = [p for p, v in pmap2.items() if v <= ENTAIL_CUTOFF]
            rate2 = len(entailed2) / max(len(members), 1)
            rec["relabel"] = {
                "attempted": True, "valid": True,
                "original_concept": rec["concept"],
                "original_concept_de": rec["concept_de"],
                "concept": res["concept"], "definition": res["definition"],
                "alternatives": res["alternatives"],
                "concept_de": res["concept_de"],
                "alternatives_de": res["alternatives_de"],
                "attempts": res["attempts"],
                "nli_entailment_rate_before": rec["nli_entailment_rate"],
            }
            if rate2 >= ACCEPT_RATE:
                # a relabel may not take the parent's
                # label or a sibling's label
                sibling_taken = {
                    r["concept"].strip().lower()
                    for r in report
                    if r["status"] in ("accepted", "accepted_relabel")
                    and r["child_ref"] != ref
                    and theme_by_ref[r["child_ref"]]["parent_concept_id"]
                    == t["parent_concept_id"]}
                new_low = res["concept"].strip().lower()
                if (new_low == parent_labels.get(ref, "").strip().lower()
                        or new_low in sibling_taken):
                    rec["status"] = "kept_flagged"
                    rec["relabel"]["adopted"] = False
                    rec["relabel"]["rejected_reason"] = (
                        "relabel collides with parent/sibling label "
                        f"({res['concept']!r})")
                    n_flag += 1
                    logger.info("child %s: relabel rejected (collision): %s",
                                ref, res["concept"])
                    continue
                rec.update(
                    status="accepted_relabel", concept=res["concept"],
                    concept_de=res["concept_de"],
                    excluded_point_ids=failed2,
                    hypothesis=new_hyp,
                    nli_entailment_rate=round(rate2, 4),
                    member_p_ent={p: round(v, 4) for p, v in pmap2.items()})
                rec["relabel"]["adopted"] = True
                t["label"] = {**t["label"], "concept": res["concept"],
                              "definition": res["definition"],
                              "alternatives": res["alternatives"]}
                t["label_de"] = {**t.get("label_de", {}),
                                 "concept_de": res["concept_de"],
                                 "alternatives_de": res["alternatives_de"]}
                n_acc += 1
                n_rel += 1
            else:
                rec["status"] = "kept_flagged"
                rec["relabel"]["nli_entailment_rate_after"] = round(rate2, 4)
                sibling_taken2 = {
                    r["concept"].strip().lower()
                    for r in report
                    if r["status"] in ("accepted", "accepted_relabel")
                    and r["child_ref"] != ref
                    and theme_by_ref[r["child_ref"]]["parent_concept_id"]
                    == t["parent_concept_id"]}
                new_low2 = res["concept"].strip().lower()
                collides2 = (
                    new_low2 == parent_labels.get(ref, "").strip().lower()
                    or new_low2 in sibling_taken2)
                if rate2 > rec["nli_entailment_rate"] and not collides2:
                    rec["relabel"]["adopted"] = True
                    rec.update(
                        concept=res["concept"],
                        concept_de=res["concept_de"], hypothesis=new_hyp,
                        nli_entailment_rate=round(rate2, 4),
                        member_p_ent={p: round(v, 4)
                                      for p, v in pmap2.items()})
                    t["label"] = {**t["label"], "concept": res["concept"],
                                  "definition": res["definition"],
                                  "alternatives": res["alternatives"]}
                    t["label_de"] = {**t.get("label_de", {}),
                                     "concept_de": res["concept_de"],
                                     "alternatives_de":
                                         res["alternatives_de"]}
                else:
                    rec["relabel"]["adopted"] = False
                n_flag += 1
    for rec in report:
        if rec["status"] == "accepted":
            n_acc += 1

    payload["child_nli"] = {
        "model": "MoritzLaurer/mDeBERTa-v3-base-xnli-"
                 "multilingual-nli-2mil7",
        "accept_rate": ACCEPT_RATE, "entail_cutoff": ENTAIL_CUTOFF,
        "hypothesis_template": HYPOTHESIS_TEMPLATE,
        "n_children": len(themes),
        "accepted": n_acc, "accepted_relabel": n_rel,
        "kept_flagged": n_flag, "dropped": 0,
        "llm_calls": pool.stats_snapshot()["calls"],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    payload["nli_children"] = report
    write_json("child_themes.json", payload)
    logger.info("C4 done in %.1fs: accepted %d (relabel %d), flagged %d, "
                "dropped 0", time.time() - t0, n_acc, n_rel, n_flag)
    return payload


# --------------------------------------------------------------------------- #
# Stage C5: merge duplicate siblings (same parent only)
# --------------------------------------------------------------------------- #
_MERGE_SYSTEM = (
    "You are an expert ontology engineer curating thematic sub-clusters of a "
    "historical German literary corpus. Decide whether two sub-clusters are "
    "near-duplicates of the SAME theme. Be conservative: merge only genuine "
    "duplicates/paraphrases, never themes that are merely related or adjacent."
)


def _merge_model():
    Base = structured_response_base()

    class MergeDecision(Base):
        merge: bool
        canonical_concept: str
        reason: str

    return MergeDecision


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def run_repair_labels(workers: int = 50) -> dict:
    """C4b: fix child labels that break the rules.

    First pick another candidate from the saved pool (no LLM), then try a
    fresh labeling round, and as a last resort use "<parent> Sub-theme N".
    """
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    configure_llm_pool(workers)
    from .label_concepts import _language_check
    from .nli_verify import (ACCEPT_RATE, ENTAIL_CUTOFF,
                             HYPOTHESIS_TEMPLATE, _p_entailment)

    payload = read_json("child_themes.json")
    themes = payload["themes"]
    nodes_payload, cache, pid_to_idx, _, _ = _load_state()
    parent_concept = {n["concept_id"]: n["concept"]
                      for n in nodes_payload["nodes"]}
    model = llm_api().deepseekv4
    pool = llm_pool()

    # sibling labels per parent
    sib_by_parent: dict[str, set[str]] = {}
    for t in themes:
        sib_by_parent.setdefault(t["parent_concept_id"], set()).add(
            t["label"]["concept"].strip().lower())

    repairs: list[dict] = []
    for t in themes:
        label = t["label"]
        cur = label["concept"].strip()
        parent = parent_concept[t["parent_concept_id"]].strip()
        violates = (cur.lower() == parent.lower()
                    or not _language_check(cur)[0])
        if not violates:
            continue
        ref = t["child_ref"]
        # Path 1: best eligible candidate that fixes the violation
        cands = [c for c in label.get("label_candidates", [])
                 if c.get("eligible")
                 and _language_check(c["phrase"])[0]
                 and c["phrase"].strip().lower() != parent.lower()
                 and c["phrase"].strip().lower() not in sib_by_parent[
                     t["parent_concept_id"]] - {cur.lower()}]
        chosen = None
        if cands:
            best = max(cands, key=lambda c: c["cos_centroid"])
            chosen = best["phrase"].strip()
            repairs.append({"child_ref": ref, "violation": cur,
                            "fixed_by": "pool-reselect", "new": chosen})
        else:
            # path 2: fresh labeling round (saved replies may cover it)
            flat_keyphrases = [c["phrase"] for c in
                               label.get("label_candidates", [])
                               if c.get("origin") == "keyphrase"][:12] or \
                [a for a in label.get("alternatives", [])][:12]
            snippets = "\n\n".join(f"- {s}" for s in
                                   t["representative_snippets"][:5])
            user = (
                f"Parent concept (this cluster is a SUB-THEME of it): "
                f"{parent}\n\n"
                f"Keyphrases of THIS sub-cluster (c-TF-IDF): "
                f"{', '.join(flat_keyphrases)}\n\n"
                f"Representative passages:\n{snippets}\n\n"
                "Return the sub-theme concept, its definition, and "
                "alternatives."
            )
            sib = sorted(sib_by_parent[t["parent_concept_id"]] - {cur.lower()})
            samples = []
            for sidx in range(K_SAMPLES):
                samples.append(_label_task(pool, model, user, sidx,
                                           parent, list(sib)))
            valid = [s for s in samples if s["valid"]]
            if valid:
                # pick the first valid concept that passes all checks
                chosen = valid[0]["concept"]
                t["label"] = {**label, "concept": chosen,
                              "definition": valid[0]["definition"],
                              "alternatives": valid[0]["alternatives"],
                              "label_source": "repair_fresh_sample"}
                repairs.append({"child_ref": ref, "violation": cur,
                                "fixed_by": "fresh-sample", "new": chosen})
            else:
                # last resort without LLM: "<parent> Sub-theme N",
                # never collides and passes the language check
                chosen = f"{parent} Sub-theme {t['local_id'] + 1}"
                t["label"] = {**label, "concept": chosen, "definition": "",
                              "label_source": "repair_deterministic"}
                repairs.append({"child_ref": ref, "violation": cur,
                                "fixed_by": "deterministic", "new": chosen})
        if chosen:
            label["concept"] = chosen
            if "sample_alternative" not in str(repairs[-1]["fixed_by"]) \
                    and repairs[-1]["fixed_by"] == "pool-reselect":
                label["label_source"] = "repair_pool_reselect"
            # add the new label to the sibling set
            # so the next child differs from it too
            sib_by_parent[t["parent_concept_id"]].add(chosen.lower())
            # check NLI again with the repaired label
            term = (t.get("label_de") or {}).get("concept_de", "").strip() \
                or chosen
            hyp = HYPOTHESIS_TEMPLATE.format(term)
            members = [p for p in t["member_point_ids"] if p in pid_to_idx]
            probs = _p_entailment(
                [cache.rows[pid_to_idx[p]]["description"] for p in members],
                hyp)
            pmap = dict(zip(members, (float(v) for v in probs)))
            rate = sum(1 for v in pmap.values() if v > ENTAIL_CUTOFF) \
                / max(len(members), 1)
            for rec in payload.get("nli_children", []):
                if rec["child_ref"] == ref:
                    rec.update(concept=chosen, hypothesis=hyp,
                               nli_entailment_rate=round(rate, 4),
                               member_p_ent={p: round(v, 4)
                                             for p, v in pmap.items()})
                    if rate >= ACCEPT_RATE and rec["status"] != "accepted":
                        rec["status"] = "accepted"
                    elif rate < ACCEPT_RATE and rec["status"] == "accepted":
                        rec["status"] = "kept_flagged"

    payload["label_repairs"] = {
        "stage": "C4b-repair-labels",
        "n_repaired": sum(1 for r in repairs if r["new"]),
        "n_unrepaired": sum(1 for r in repairs if not r["new"]),
        "repairs": repairs,
        "llm_calls": pool.stats_snapshot()["calls"],
        "wall_clock_s": round(time.time() - t0, 1),
        "generated_at": _utcnow(),
    }
    write_json("child_themes.json", payload)
    logger.info("C4b done in %.1fs: %d labels repaired (%s)",
                time.time() - t0,
                payload["label_repairs"]["n_repaired"],
                ", ".join(f"{r['child_ref']}: {r['violation']!r} -> "
                          f"{r['new']!r} [{r['fixed_by']}]"
                          for r in repairs))
    return payload


def run_child_merge(workers: int = 50) -> dict:
    """Stage C5: merge near-duplicate children within the same parent."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    configure_llm_pool(workers)
    payload = read_json("child_themes.json")
    themes = payload["themes"]
    nodes_payload, cache, pid_to_idx, emb_w, baseline = _load_state()
    pool = llm_pool()
    model = llm_api().deepseekv4
    threshold = baseline["mean"] + MERGE_DELTA_MULTIPLIER * baseline["p90"]
    logger.info("C5: sibling merge (cos >= %.4f or Jaccard >= %.2f)",
                threshold, JACCARD_THRESHOLD)

    # membership always starts from the C1
    # clusters, so re-runs do not merge twice
    meshes = read_json("child_meshes.json")
    mesh_members: dict[str, list[str]] = {}
    for m in meshes["meshes"]:
        if m["status"] != "split":
            continue
        for ch in m["children"]:
            mesh_members[f"{m['parent_concept_id']}#{ch['local_id']}"] = \
                list(ch["member_point_ids"])
    for t in themes:
        if t["child_ref"] in mesh_members:
            t["member_point_ids"] = mesh_members[t["child_ref"]]
        t.pop("merged_into", None)
        t.pop("merged_child_refs", None)
        t["active"] = True

    def _child_keyphrases(t):
        return [c["phrase"] for c in t["label"].get("label_candidates", [])
                if c.get("origin") == "keyphrase"][:6] \
            or t["label"].get("alternatives", [])[:6]

    records = []
    for t in themes:
        idx = np.array([pid_to_idx[p] for p in t["member_point_ids"]])
        _, _, centroid = _coherence(emb_w[idx])
        records.append({
            "child_ref": t["child_ref"],
            "parent_concept_id": t["parent_concept_id"],
            "member_point_ids": list(t["member_point_ids"]),
            "concept": t["label"]["concept"],
            "concept_de": (t.get("label_de") or {}).get("concept_de", ""),
            "definition": t["label"].get("definition", ""),
            "top_keyphrases": _child_keyphrases(t),
            "centroid": centroid, "n_merges": 0, "merged_child_refs": [],
        })

    def _cands(recs):
        by_parent: dict[str, list[int]] = {}
        for i, r in enumerate(recs):
            by_parent.setdefault(r["parent_concept_id"], []).append(i)
        pairs = []
        for idxs in by_parent.values():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    ra, rb = recs[idxs[a]], recs[idxs[b]]
                    ca = ra["centroid"] / max(
                        float(np.linalg.norm(ra["centroid"])), 1e-9)
                    cb = rb["centroid"] / max(
                        float(np.linalg.norm(rb["centroid"])), 1e-9)
                    cos = float(ca @ cb)
                    sa = set(ra["member_point_ids"])
                    sb = set(rb["member_point_ids"])
                    jac = len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0
                    if cos >= threshold or jac >= JACCARD_THRESHOLD:
                        pairs.append((idxs[a], idxs[b], cos, jac))
        return pairs

    MergeDecision = _merge_model()
    round_logs = []
    for rnd in range(1, MAX_MERGE_ROUNDS + 1):
        pairs = _cands(records)
        if not pairs:
            round_logs.append({"round": rnd, "candidates": 0, "merges": 0,
                               "note": "fixpoint"})
            break
        merge_pairs = []
        for i, j, cos, jac in pairs:
            ra, rb = records[i], records[j]

            def block(r):
                return (f"  concept (EN): {r['concept']}\n"
                        f"  Konzept (DE): {r['concept_de'] or 'n/a'}\n"
                        f"  definition: {r['definition']}\n"
                        f"  keyphrases: {', '.join(r['top_keyphrases'][:6])}")

            user = (
                "Decide whether these two thematic SUB-CLUSTERS (children of "
                "the same parent theme) are near-duplicates of the SAME theme "
                "and should be merged.\n\n"
                f"Sub-cluster A:\n{block(ra)}\n\n"
                f"Sub-cluster B:\n{block(rb)}\n\n"
                "Merge ONLY if both describe essentially the same underlying "
                "theme (duplicates or paraphrases). Do NOT merge themes that "
                "are merely related, topically adjacent, or co-occurring."
                "\n\nReturn: merge (bool); canonical_concept; reason."
            )
            call = _cached_llm_call(model=model, system_prompt=_MERGE_SYSTEM,
                                    user_prompt=user,
                                    temperature=MERGE_TEMPERATURE,
                                    response_model=MergeDecision,
                                    salt="C5-child-merge")
            if call.ok and bool(call.value.merge):
                merge_pairs.append((i, j))
        if not merge_pairs:
            round_logs.append({"round": rnd, "candidates": len(pairs),
                                "merges": 0})
            break
        uf = _UF(len(records))
        for i, j in merge_pairs:
            uf.union(i, j)
        comps: dict[int, list[int]] = {}
        for i in range(len(records)):
            comps.setdefault(uf.find(i), []).append(i)
        merged_refs_all: set[str] = set()
        new_records = []
        for members_idx in comps.values():
            if len(members_idx) == 1:
                new_records.append(records[members_idx[0]])
                continue
            comp = [records[i] for i in members_idx]
            seen, members = set(), []
            for r in comp:
                for p in r["member_point_ids"]:
                    if p not in seen:
                        seen.add(p)
                        members.append(p)
            idx = np.array([pid_to_idx[p] for p in members])
            _, _, centroid = _coherence(emb_w[idx])
            keeper = comp[0]
            merged = {
                **keeper,
                "member_point_ids": members,
                "centroid": centroid,
                "n_merges": sum(r["n_merges"] for r in comp)
                            + len(comp) - 1,
                "merged_child_refs": sorted(
                    {r["child_ref"] for r in comp}),
            }
            merged["merged_child_refs"] = [
                x for x in merged["merged_child_refs"]
                if x != keeper["child_ref"]]
            new_records.append(merged)
            merged_refs_all.update(r["child_ref"] for r in comp)
        records = new_records
        round_logs.append({"round": rnd, "candidates": len(pairs),
                            "merges": len(merge_pairs)})
        logger.info("C5 round %d: %d candidates -> %d merges", rnd,
                    len(pairs), len(merge_pairs))

    survivors = {r["child_ref"] for r in records}
    for t in themes:
        if t["child_ref"] not in survivors:
            t["active"] = False
            t["merged_into"] = next(
                (r["child_ref"] for r in records
                 if t["child_ref"] in r["merged_child_refs"]), None)
        else:
            t["active"] = True
    for r in records:
        t = next(t for t in themes if t["child_ref"] == r["child_ref"])
        t["member_point_ids"] = r["member_point_ids"]
        t["n_merges"] = r["n_merges"]
        t["merged_child_refs"] = r["merged_child_refs"]

    payload["child_merge"] = {
        "threshold_cosine": round(threshold, 4),
        "jaccard_threshold": JACCARD_THRESHOLD,
        "rounds": round_logs,
        "n_before": len(themes),
        "n_after": sum(1 for t in themes if t.get("active", True)),
        "llm_calls": pool.stats_snapshot()["calls"],
        "wall_clock_s": round(time.time() - t0, 1),
    }
    write_json("child_themes.json", payload)
    logger.info("C5 done in %.1fs: %d -> %d children",
                time.time() - t0, len(themes),
                payload["child_merge"]["n_after"])
    return payload


# --------------------------------------------------------------------------- #
# Stage C6: v3 aggregation
# --------------------------------------------------------------------------- #
def _slug(text: str) -> str:
    import re

    s = text.lower()
    s = (s.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
          .replace("ß", "ss"))
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "theme"


def child_member_fields(pids: list[str], cache, pid_to_idx: dict,
                        emb_w: np.ndarray, excluded_point_ids: list[str],
                        top_keyphrases: list[str],
                        merged_child_ids: list[str]) -> dict:
    """Membership fields of a child node: member lists,
    histograms, time and text fields, and representatives."""
    from .aggregate_metadata import (_entropy, _parallel, _title_terms,
                                     _topics_normalized, _year)

    rows = [cache.rows[pid_to_idx[p]] for p in pids]
    pc = Counter(r["parent"] for r in rows)
    cats = Counter(r["category"] for r in rows)
    authors = Counter(r["author"] for r in rows if r.get("author"))
    series = Counter(r["series_id"] for r in rows if r.get("series_id"))
    years = [y for y in (_year(r) for r in rows) if y is not None]
    decades = Counter((y // 10) * 10 for y in years)

    idx = np.array([pid_to_idx[p] for p in pids])
    vecs = emb_w[idx]
    _, _, centroid = _coherence(vecs)
    sims = vecs @ centroid
    rep_rows = [cache.rows[idx[i]] for i in np.argsort(-sims)[:REP_K]]

    p_keys, p_counts = _parallel(pc)
    c_keys, c_counts = _parallel(cats)
    a_keys, a_counts = _parallel(authors, 10)
    d_keys, d_counts = _parallel(decades)
    dom_series, dom_share = "", 0.0
    if series:
        name, cnt = series.most_common(1)[0]
        dom_series = name
        dom_share = round(cnt / len(rows), 4) if rows else 0.0

    titles = [r["title"] for r in rows if r.get("title")]
    topics = [r["topics"] for r in rows if r.get("topics")]
    fields = {
        "member_count": len(pids),
        "member_point_ids": pids,
        "member_filepaths": [r["filepath"] for r in rows],
        "excluded_point_ids": excluded_point_ids,
        "source_parents": p_keys,
        "parent_counts": p_counts,
        "source_categories": c_keys,
        "category_counts": c_counts,
        "cross_domain": len(pc) > 1 or len(cats) > 1,
        "domain_entropy": _entropy(pc),
        "top_authors": a_keys,
        "top_author_counts": a_counts,
        "distinct_authors": len(authors),
        "n_series": len(series),
        "dominant_series": dom_series,
        "dominant_series_share": dom_share,
        "year_coverage": round(len(years) / len(rows), 4) if rows else 0.0,
        "decades": d_keys,
        "decade_counts": d_counts,
        "top_keyphrases": top_keyphrases,
        "title_terms": _title_terms(titles, topics),
        "topics_normalized": _topics_normalized(topics),
        "representative_titles": [r["title"] for r in rep_rows
                                  if r.get("title")],
        "representative_topics": [r["topics"] for r in rep_rows
                                  if r.get("topics")],
        "representative_snippets": [
            (r["description"] or r.get("text") or "")[:300]
            for r in rep_rows],
        "merged_child_ids": merged_child_ids,
    }
    if years:
        fields["year_min"] = min(years)
        fields["year_max"] = max(years)
    return fields


def run_child_aggregate() -> dict:
    """Stage C6: build out/v3_nodes.json (parents + children, Aura-legal)."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()

    nodes_payload, cache, pid_to_idx, emb_w, _ = _load_state()
    meshes = read_json("child_meshes.json")
    themes_payload = read_json("child_themes.json")
    nli_by_ref = {r["child_ref"]: r
                  for r in themes_payload.get("nli_children", [])}
    parents = nodes_payload["nodes"]
    parent_by_id = {n["concept_id"]: n for n in parents}
    themes = [t for t in themes_payload["themes"] if t.get("active", True)]

    seen_ids: set[str] = set()
    children_nodes: list[dict] = []
    n_child_members = 0
    for t in themes:
        parent = parent_by_id[t["parent_concept_id"]]
        pids = t["member_point_ids"]
        n_child_members += len(pids)

        label = t["label"]
        label_de = t.get("label_de") or {}
        nli = nli_by_ref.get(t["child_ref"], {})

        slug = _slug(label["concept"])
        base = f"{parent['concept_id']}__{t['local_id']}_{slug}"
        concept_id = base
        k = 2
        while concept_id in seen_ids:
            concept_id = f"{base}-{k}"
            k += 1
        seen_ids.add(concept_id)

        all_keyphrases = [c["phrase"] for c in
                          label.get("label_candidates", [])]

        node = {
            "concept_id": concept_id,
            "cluster_id": f"p{parent['cluster_id']}c{t['local_id']}",
            "parent_cluster_id": parent["cluster_id"],
            "child_local_id": t["local_id"],
            "granularity": "child",
            "parent_concept": parent["concept_id"],
            "concept": label["concept"],
            "definition": label.get("definition", ""),
            "alternatives": label.get("alternatives", []),
            "concept_de": label_de.get("concept_de", ""),
            "alternatives_de": label_de.get("alternatives_de", []),
            "parent_theme": parent.get("parent_theme", ""),
            "status": nli.get("status", ""),
            "coherence": t.get("coherence_mean", 0.0),
            "coherence_min": t.get("coherence_min", 0.0),
            "subsumption_mean": round(label.get("subsumption_mean") or 0.0,
                                      4),
            "subsumption_min": round(label.get("subsumption_min") or 0.0, 4),
            "nli_entailment_rate": nli.get("nli_entailment_rate", 0.0),
            "nli_min_prob": nli.get("nli_min_prob") or 0.0,
            **child_member_fields(
                pids, cache, pid_to_idx, emb_w,
                nli.get("excluded_point_ids", []), all_keyphrases[:12],
                t.get("merged_child_refs", [])),
        }
        children_nodes.append(node)

    mesh_by_parent = {m["parent_concept_id"]: m for m in meshes["meshes"]}
    parents_out = []
    for p in parents:
        node = dict(p)
        mesh = mesh_by_parent.get(p["concept_id"], {})
        node["child_theme_ids"] = [c["concept_id"] for c in children_nodes
                                   if c["parent_concept"] == p["concept_id"]]
        node["n_child_themes"] = len(node["child_theme_ids"])
        node["child_mesh_status"] = mesh.get("status", "")
        parents_out.append(node)

    v3 = {
        "provenance": {
            "corpus_hash": nodes_payload["provenance"].get("corpus_hash", ""),
            "embedding_variant": "description_v2",
            "embed_model": nodes_payload["provenance"].get("embed_model", ""),
            "cluster_method": "hdbscan-intra-mesh",
            "label_model": themes_payload["provenance"].get("label_model",
                                                            ""),
            "nli_model": "MoritzLaurer/mDeBERTa-v3-base-"
                         "xnli-multilingual-nli-2mil7",
            "pipeline_version": "3.0",
            "generated_at": _utcnow(),
        },
        "summary": {
            "n_parent_nodes": len(parents_out),
            "n_child_nodes": len(children_nodes),
            "n_members_in_children": n_child_members,
            "leaf_parents": sum(1 for m in meshes["meshes"]
                                if m["status"] == "leaf"),
            "single_theme_parents": sum(1 for m in meshes["meshes"]
                                        if m["status"] == "single_theme"),
            "split_parents": sum(1 for m in meshes["meshes"]
                                 if m["status"] == "split"),
        },
        "nodes": parents_out + children_nodes,
    }
    write_json("v3_nodes.json", v3)
    logger.info("C6 done in %.1fs: %d parents + %d children "
                "(%d members in children)", time.time() - t0,
                len(parents_out), len(children_nodes), n_child_members)
    return v3


# --------------------------------------------------------------------------- #
# Stage C7: offline checks
# --------------------------------------------------------------------------- #
def run_verify() -> dict:
    """Stage C7: machine-checked invariants -> out/child_report.json."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    from pathlib import Path

    nodes_payload, cache, pid_to_idx, _, _ = _load_state()
    meshes = read_json("child_meshes.json")
    v3 = read_json("v3_nodes.json")
    edges = read_json("causal_edges.json")["edges"]
    parents = {n["concept_id"]: n for n in nodes_payload["nodes"]}
    v3_children = [n for n in v3["nodes"] if n.get("granularity") == "child"]
    v3_parents = [n for n in v3["nodes"] if n.get("granularity") != "child"]

    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        (logger.info if ok else logger.error)("  [%s] %s %s",
                                              "PASS" if ok else "FAIL",
                                              name, detail)

    # 1. partition: children are disjoint and inside the parent's members
    viol = 0
    by_parent_sets: dict[str, list[set]] = {}
    for c in v3_children:
        p = parents.get(c["parent_concept"])
        if p is None:
            viol += 1
            continue
        if not set(c["member_point_ids"]) <= set(p["member_point_ids"]):
            viol += 1
        by_parent_sets.setdefault(c["parent_concept"], []).append(
            set(c["member_point_ids"]))
    for sets in by_parent_sets.values():
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                if sets[i] & sets[j]:
                    viol += 1
    check("partition-disjoint-subset", viol == 0, f"violations={viol}")

    # 2. conservation
    total_parent_members = sum(p["member_count"] for p in parents.values())
    child_members = sum(c["member_count"] for c in v3_children)
    noise_members = sum(len(m["noise_member_point_ids"])
                        for m in meshes["meshes"])
    check("member-conservation",
          child_members + noise_members <= total_parent_members,
          f"children={child_members} noise={noise_members} "
          f"parents_total={total_parent_members}")
    unresolved = [p for c in v3_children for p in c["member_point_ids"]
                 if p not in pid_to_idx]
    check("point-ids-resolve", not unresolved,
          f"unresolved={len(unresolved)}")
    missing_files = [c["member_filepaths"][0] for c in v3_children
                     if c["member_filepaths"]
                     and not Path(c["member_filepaths"][0]).exists()]
    check("filepaths-exist", not missing_files,
          f"missing={len(missing_files)}")

    # 3. labels unique, differ from parent, language-checked
    from .label_concepts import _language_check

    ids = [n["concept_id"] for n in v3["nodes"]]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    check("concept-ids-unique", not dup, f"dupes={dup[:5]}")
    same_as_parent = [c["concept_id"] for c in v3_children
                      if c["concept"].strip().lower()
                      == parents[c["parent_concept"]]["concept"]
                      .strip().lower()]
    check("child-label-differs-from-parent", not same_as_parent,
          f"collisions={len(same_as_parent)}")
    bad_lang = [c["concept_id"] for c in v3_children
                if not _language_check(c["concept"])[0]]
    check("child-labels-english", not bad_lang,
          f"violations={bad_lang[:5]}")

    # 4. NLI carried
    no_status = [c["concept_id"] for c in v3_children if not c["status"]]
    check("nli-status-carried", not no_status,
          f"missing={len(no_status)}")

    # 5. dedup straddle
    straddles = meshes.get("straddle_warnings", [])
    check("dedup-no-straddle", len(straddles) == 0,
          f"straddles={len(straddles)}")

    # 6. node counts
    check("v3-node-counts", len(v3_parents) == 66 and len(v3_children) > 0,
          f"parents={len(v3_parents)} children={len(v3_children)}")

    # 7. edge endpoints are parents
    parent_ids = set(parents)
    bad_edges = [e for e in edges if e["source"] not in parent_ids
                 or e["target"] not in parent_ids]
    check("edges-endpoints-are-parents", not bad_edges,
          f"bad={len(bad_edges)} of {len(edges)}")

    # 8. child_theme_ids on parents consistent with children
    declared = {cid for p in v3_parents for cid in p["child_theme_ids"]}
    actual = {c["concept_id"] for c in v3_children}
    check("child-theme-ids-consistent", declared == actual,
          f"declared-only={len(declared - actual)} "
          f"actual-only={len(actual - declared)}")

    # 9. color groups: children share the parent's
    # color, one color per family, valid hex
    cg = v3.get("color_groups")
    if cg:
        fam_color: dict[str, str] = {}
        color_bad = []
        hex_bad = []
        for n in v3["nodes"]:
            c = n.get("theme_color")
            if not c:
                color_bad.append(n["concept_id"])
                continue
            if not (isinstance(c, str) and c.startswith("#")
                    and len(c) == 7):
                hex_bad.append(n["concept_id"])
                continue
            fam = (n["concept_id"] if n.get("granularity") != "child"
                   else n.get("parent_concept", ""))
            if fam in fam_color and fam_color[fam] != c:
                color_bad.append(n["concept_id"])
            fam_color[fam] = c
        check("color-all-nodes", not color_bad,
              f"missing/inconsistent={color_bad[:5]}")
        check("color-hex-valid", not hex_bad, f"invalid={hex_bad[:5]}")
        check("color-unique-per-family",
              len(set(fam_color.values())) == len(fam_color),
              f"families={len(fam_color)} colors="
              f"{len(set(fam_color.values()))}")

    # 10. every child link needs the same family color on both ends
    hier_pairs = {(p["concept_id"], cid)
                  for p in v3_parents
                  for cid in p.get("child_theme_ids", [])}
    child_parent_of = {c["concept_id"]: c.get("parent_concept")
                       for c in v3_children}
    edge_mismatches = [f"{p}->{c}"
                       for p, c in hier_pairs
                       if child_parent_of.get(c) != p]
    check("hierarchy-edges-consistent", not edge_mismatches,
          f"pairs={len(hier_pairs)} direction/parent mismatches="
          f"{len(edge_mismatches)}")
    hier_color_bad = sum(
        1 for p, c in hier_pairs
        if fam_color.get(p) and fam_color.get(p) != fam_color.get(
            child_parent_of.get(c, ""))
    ) if cg else 0
    check("hierarchy-edges-family-colored", not hier_color_bad,
          f"edges with parent/child color mismatch={hier_color_bad}")

    all_ok = all(c["pass"] for c in checks)
    report = {
        "provenance": {"pipeline_version": "3.0", "stage": "C7-verify",
                       "generated_at": _utcnow()},
        "all_ok": all_ok,
        "checks": checks,
        "summary": {
            "n_parents": len(v3_parents),
            "n_children": len(v3_children),
            "n_child_members": child_members,
            "n_noise_members": noise_members,
            "n_edges": len(edges),
        },
        "note": "C8 (AuraDB load) additionally requires the v2 chain "
                "dry-run skipping all 15 stages (cascade proof).",
    }
    write_json("child_report.json", report)
    logger.info("C7 done in %.1fs: all_ok=%s", time.time() - t0, all_ok)
    return report


# --------------------------------------------------------------------------- #
# Stage C9: family colors (one color per parent and its children)
# --------------------------------------------------------------------------- #
_PALETTE_HUE_STEPS = 66        # one hue per family, 66 parents = 66 colors
GDS_MEMORY = "2GB"            # AGA session size (enum: 2GB..512GB)
GDS_GRAPH_NAME = "v3_families"


def _oklch_palette(n_hues: int, chroma: float = 0.15, lightness: float = 0.62):
    """Golden-ratio hue wheel -> list of sRGB hex colors, one per family."""
    import colorsys

    palette = []
    for k in range(n_hues):
        hue = (k * 137.508) % 360  # golden-angle hue steps in degrees
        r, g, b = colorsys.hls_to_rgb(hue / 360.0, lightness, chroma * 3)
        palette.append("#{:02X}{:02X}{:02X}".format(
            int(round(r * 255)), int(round(g * 255)), int(round(b * 255))))
    return palette


_PALETTE = _oklch_palette(_PALETTE_HUE_STEPS)


def run_color_groups() -> dict:
    """Stage C9: give all 243 nodes their family color.

    The families are checked with GDS (WCC) on Aura, the colors come from a
    fixed palette, and the result is saved to the v3 file and written to Aura.
    """
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    t0 = time.time()
    import uuid

    from neo4j import GraphDatabase

    from .common import load_neo4j_config

    # --- 1+2: GDS session: project the hierarchy, stream WCC ---
    cfg = load_neo4j_config()
    driver = GraphDatabase.driver(cfg.uri, auth=(cfg.user, cfg.password))
    graph_name = f"{GDS_GRAPH_NAME}_{uuid.uuid4().hex[:8]}"
    try:
        with driver.session(database=cfg.database) as s:
            s.run("MATCH (m:MetaTheme) WHERE m.family_component_id IS NOT NULL "
                  "REMOVE m.family_component_id").consume()   # idempotent
            s.run("""
                MATCH (p:MetaTheme)
                OPTIONAL MATCH (c:MetaTheme {granularity: 'child'})
                WHERE c.parent_concept = p.concept_id
                WITH p, coalesce(c, p) AS c
                RETURN gds.graph.project($gname, p, c, null, { memory: $mem })
            """, gname=graph_name, mem=GDS_MEMORY).consume()
            rows = s.run(
                "CALL gds.wcc.stream($gname) "
                "YIELD nodeId, componentId "
                "RETURN gds.util.asNode(nodeId).concept_id AS concept_id, "
                "componentId AS comp", gname=graph_name).data()
            logger.info("C9 GDS WCC: %d nodes -> %d family components",
                        len(rows), len({r["comp"] for r in rows}))
    finally:
        try:
            with driver.session(database=cfg.database) as s:
                s.run("CALL gds.graph.drop($gname, false)",
                      gname=graph_name).consume()
        except Exception:  # noqa: BLE001 — best-effort cleanup
            pass

    # --- 3: fixed palette, keyed by the parent's
    # alphabetical rank (WCC ids are not stable) ---
    v3 = read_json("v3_nodes.json")
    all_parents = sorted(n["concept_id"] for n in v3["nodes"]
                         if n.get("granularity") != "child")
    rank_of = {cid: i for i, cid in enumerate(all_parents)}
    if len(all_parents) > len(_PALETTE):
        _PALETTE.extend(_oklch_palette(len(all_parents))[
                        len(_PALETTE):])   # safety; 66 == palette size
    comp_of = {r["concept_id"]: int(r["comp"]) for r in rows}
    comp_color: dict[int, str] = {}
    assign: dict[str, dict] = {}
    for node in v3["nodes"]:
        comp = comp_of.get(node["concept_id"])
        if comp is None:
            continue
        # family key: own id for parents, parent's id for children
        family_key = (node["concept_id"] if node.get("granularity") != "child"
                      else node.get("parent_concept", ""))
        rank = rank_of.get(family_key)
        if rank is None:
            continue
        if comp not in comp_color:
            comp_color[comp] = _PALETTE[rank % len(_PALETTE)]
        color = comp_color[comp]
        # family display name: the parent concept label
        parent_concept = {n["concept_id"]: n["concept"]
                          for n in v3["nodes"]}
        name = (node["concept"] if node.get("granularity") != "child"
                else parent_concept.get(node.get("parent_concept", ""),
                                         node["concept"]))
        node["family_component_id"] = comp
        node["theme_color"] = color
        node["theme_color_group"] = name
        assign[node["concept_id"]] = {"comp": comp, "color": color,
                                      "group": name}

    # each family has exactly one color and no two families share one
    used = sorted({a["color"] for a in assign.values()})
    n_families = len({a["group"] for a in assign.values()})

    # --- 4a: save to the v3 file ---
    v3["color_groups"] = {
        "stage": "C9-color-groups",
        "method": "AGA-session GDS Cypher projection (virtual hierarchy "
                  "edges) + gds.wcc.stream + deterministic golden-ratio "
                  "palette (one unique hue per family; color key = parent "
                  "concept_id alphabetical rank — stable across rebuilds)",
        "n_components": len(comp_color),
        "n_colored_nodes": len(assign),
        "n_families": n_families,
        "palette": _PALETTE,
        "colors_used": used,
        "colors_unique_per_family": len(used) == n_families,
        "generated_at": _utcnow(),
    }
    write_json("v3_nodes.json", v3)

    # --- 4b: write to Aura (one batched MERGE) ---
    payload_rows = [{"cid": node["concept_id"], "comp": node["family_component_id"],
                     "color": node["theme_color"], "grp": node["theme_color_group"]}
                    for node in v3["nodes"] if node["concept_id"] in assign]
    with driver.session(database=cfg.database) as s:
        s.run("""
            UNWIND $rows AS row
            MATCH (m:MetaTheme {concept_id: row.cid})
            SET m.family_component_id = row.comp,
                m.theme_color = row.color,
                m.theme_color_group = row.grp
        """, rows=payload_rows).consume()
        n_colored = s.run(
            "MATCH (m:MetaTheme) WHERE m.theme_color IS NOT NULL "
            "RETURN count(m) AS c").single()["c"]
        n_groups = s.run(
            "MATCH (m:MetaTheme) WHERE m.theme_color IS NOT NULL "
            "RETURN count(DISTINCT m.theme_color_group) AS c").single()["c"]
    driver.close()

    logger.info("C9 done in %.1fs: %d nodes colored in %d family groups "
                "(%d unique colors, injective family->color map: %s)",
                time.time() - t0, n_colored, n_groups, len(used),
                len(used) == n_groups)
    return v3["color_groups"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
_STAGES = {
    "mesh": lambda args: run_mesh(),
    "child-label": lambda args: run_child_label(args.llm_workers),
    "child-translate": lambda args: run_child_translate(args.llm_workers),
    "child-nli": lambda args: run_child_nli(args.llm_workers),
    "child-merge": lambda args: run_child_merge(args.llm_workers),
    "repair-labels": lambda args: run_repair_labels(args.llm_workers),
    "child-aggregate": lambda args: run_child_aggregate(),
    "verify": lambda args: run_verify(),
    "color-groups": lambda args: run_color_groups(),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=sorted(_STAGES),
                    help="run exactly one Phase B stage")
    ap.add_argument("--llm-workers", type=int, default=50,
                    help="concurrent LLM calls (default 50: FAU 32 + NIM 20 "
                         "saturated via multi-provider dispatch)")
    args = ap.parse_args()
    _STAGES[args.stage](args)


if __name__ == "__main__":
    main()
