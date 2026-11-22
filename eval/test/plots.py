"""Comparison plots for the multi-model retrieval evaluation.

Reads eval/test/results/v6/<model>.jsonl (run_eval.py on the v6 sets),
aggregates the metrics, and writes bar charts (grouped, one metric-group per
figure — models side by side) plus per-type / per-reasoning / per-set
heatmaps into eval/plots/plots_inference/. Null scores (children on
parent-only rows, answer correctness on Unbeantwortbar rows, …) are skipped
in aggregation.

Usage:
    python eval/test/plots.py                  # every <model>.jsonl present
    python eval/test/plots.py gpt-oss-120b qwen-3.8-27b
    # archived (pre-v6) runs -> separate figures
    python eval/test/plots.py --results-dir eval/test/results/archive_pre_v6 \
        --out-dir eval/plots/archive_pre_v6 deepseek-v4-flash glm-5.3-free gpt-oss-120b

A model with fewer rows than the v6 sets is labeled "(n/N)" in every
figure and in summary_table.txt, so partial runs are never mistaken for
complete ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT))

RESULTS = Path(__file__).resolve().parent / "results" / "v6"
PLOTS = REPO_ROOT / "eval" / "plots" / "plots_inference"

sys.path.insert(0, str(REPO_ROOT / "eval" / "test"))
from run_eval import MODEL_DISPLAY  # noqa: E402

# metric groups: (figure title, filename, [(metric key, axis label)])
GROUPS = [
    (
        "Retrieval pair F1 — seeds / children / evidence relations / files",
        "pair_f1_scores",
        [
            ("seeds_f1", "Seed\nconcepts F1"),
            ("children_f1", "Child\nconcepts F1"),
            ("relations_f1", "Evidence\nrelations F1"),
            ("files_f1", "Files F1\n(regex match)"),
        ],
    ),
    (
        "Precision / Recall decomposition (retrieved vs gold pairs)",
        "pair_precision_recall",
        [
            ("seeds_precision", "Seeds\nP"), ("seeds_recall", "Seeds\nR"),
            ("children_precision", "Children\nP"), ("children_recall", "Children\nR"),
            ("relations_precision", "Relations\nP"), ("relations_recall", "Relations\nR"),
            ("files_precision", "Files\nP"), ("files_recall", "Files\nR"),
        ],
    ),
    (
        "File retrieval quality (regex matching vs gold files)",
        "file_metrics",
        [
            ("files_hit_rate_at_k", "File hit-rate@k\n(binary)"),
            ("files_mrr", "File MRR"),
            ("files_f1", "File F1"),
        ],
    ),
    (
        "Chunk retrieval vs gold chunks (graded: quoted 2, topic chunks 1)",
        "chunk_metrics",
        [
            ("chunks_recall", "Chunk\nrecall"),
            ("chunks_precision", "Chunk\nprecision"),
            ("chunks_precision_graded", "Chunk precision\n(graded)"),
            ("chunks_mrr", "Chunk\nMRR"),
            ("chunks_ndcg_at_k", "Chunk\nnDCG@k"),
        ],
    ),
    (
        "Multi-hop support — gold reasoning steps covered by the retrieval",
        "hop_metrics",
        [
            ("hop_recall_chunk", "Hop recall\n(chunks)"),
            ("chain_complete_chunk", "Chain complete\n(chunks)"),
            ("hop_recall_file", "Hop recall\n(files)"),
            ("chain_complete_file", "Chain complete\n(files)"),
            ("bridge_hop_chunk", "Bridge hop\n(chunks)"),
        ],
    ),
    (
        "GraphRAG-Bench LLM metrics + Boolean accuracy (judge: fixed model)",
        "bench_metrics",
        [
            ("evidence_f1", "Evidence\nF1"),
            ("answer_correctness", "Answer\ncorrectness"),
            ("coverage", "Answer\ncoverage"),
            ("faithfulness", "Faithfulness"),
            ("context_relevance", "Context\nrelevance"),
            ("boolean_accuracy", "Boolean\naccuracy"),
        ],
    ),
    (
        "Type-specific answers and the pipeline's hard filters",
        "type_and_filter_metrics",
        [
            ("abstention_accuracy", "Abstention\n(Unbeantwortbar)"),
            ("false_abstention", "False abstention\n(answerable, ↓)"),
            ("years_cited", "Years cited\n(Zeitl. Vergleich)"),
            ("s0_exact", "S0 decades\nexact"),
            ("s0_gold_kept", "S0 gold\nkept"),
            ("s0b_names_f1", "S0b names\nF1"),
            ("s0b_gold_kept", "S0b gold\nkept"),
        ],
    ),
]

# difficulty / question-type breakdown figure config
BREAKDOWN_METRICS = ["seeds_f1", "relations_f1", "files_f1", "chunks_recall",
                     "hop_recall_chunk", "evidence_f1", "answer_correctness"]


def load_results(models: list[str],
                 results_dir: Path = RESULTS) -> dict[str, list[dict]]:
    """{model: scored records} from <results_dir>/<model>.jsonl. With no
    models given, every *.jsonl in results_dir is loaded (sorted)."""
    if not models:
        models = sorted(p.stem for p in results_dir.glob("*.jsonl"))
    out = {}
    for mk in models:
        p = results_dir / f"{mk}.jsonl"
        if not p.exists():
            continue
        recs = []
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    if "scores" in r:
                        recs.append(r)
                except Exception:  # noqa: BLE001
                    pass
        if recs:
            out[mk] = recs
    return out


def agg(recs: list[dict], key: str) -> float | None:
    vals = [r["scores"].get(key) for r in recs]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def group_by(recs: list[dict], field: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in recs:
        out.setdefault(r.get(field, "?"), []).append(r)
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="*",
                    help="model keys (<key>.jsonl); default: all present")
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    ap.add_argument("--out-dir", type=Path, default=PLOTS)
    args = ap.parse_args()
    out_dir = args.out_dir

    results = load_results(args.models, args.results_dir)
    if not results:
        print("no results found in", args.results_dir)
        return
    models = list(results.keys())
    if args.results_dir.resolve() == RESULTS.resolve():
        from v6_data import load_v6

        n_dataset = len(load_v6("all"))
    else:                       # archived runs: the largest run is complete
        n_dataset = max(len({r.get("id") for r in v}) for v in results.values())
    labels = []
    for m in models:
        n = len({r.get("id") for r in results[m]})
        lbl = MODEL_DISPLAY.get(m, m)
        labels.append(lbl if n >= n_dataset else f"{lbl} ({n}/{n_dataset})")
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.cm.tab10(np.linspace(0, 0.65, len(models)))

    # ---------------- grouped bar charts per metric group ------------- #
    for title, fname, metrics in GROUPS:
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(metrics) + 3), 5))
        x = np.arange(len(metrics))
        width = 0.8 / max(1, len(models))
        for mi, mk in enumerate(models):
            vals = [agg(results[mk], k) for k, _lbl in metrics]
            pos = x - 0.4 + width / 2 + mi * width
            bars = ax.bar(
                pos, [v if v is not None else 0 for v in vals], width * 0.92,
                label=labels[mi], color=colors[mi],
            )
            for b, v in zip(bars, vals):
                txt = "–" if v is None else f"{v:.2f}"
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    0.5 if v is None else b.get_height() + 0.015,
                    txt, ha="center", va="bottom", fontsize=7, rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _k, lbl in metrics], fontsize=9)
        ax.set_ylabel("score")
        ax.set_ylim(0, 1.18)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        out = out_dir / f"{fname}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}")

    # ---------------- difficulty & type breakdown (heatmap) ------------ #
    for field, fname in (("difficulty", "by_difficulty"),
                          ("question_type", "by_question_type"),
                          ("reasoning_type", "by_reasoning_type"),
                          ("set", "by_set")):
        metrics = BREAKDOWN_METRICS
        buckets: dict[str, dict[str, list[dict]]] = {
            mk: group_by(recs, field) for mk, recs in results.items()
        }
        all_keys = sorted({k for b in buckets.values() for k in b})
        if all_keys == ["?"]:          # field absent (pre-v6 runs)
            continue
        fig, axes = plt.subplots(
            1, len(metrics),
            figsize=(3.2 * len(metrics), 0.55 * len(all_keys) + 2.6),
            sharey=True,
        )
        for ai, metric in enumerate(metrics):
            ax = axes[ai]
            mat = []
            for mk in models:
                row = []
                for bk in all_keys:
                    v = agg(buckets[mk].get(bk, []), metric)
                    row.append(v)
                mat.append(row)
            mat = np.array([[np.nan if v is None else v for v in row]
                            for row in mat])
            im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(all_keys)))
            ax.set_xticklabels(all_keys, rotation=45, ha="right", fontsize=8)
            if ai == 0:
                ax.set_yticks(range(len(models)))
                ax.set_yticklabels(labels, fontsize=9)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    ax.text(
                        j, i, "–" if np.isnan(v) else f"{v:.2f}",
                        ha="center", va="center", fontsize=7,
                    )
            ax.set_title(metric.replace("_", "\n"), fontsize=9)
        fig.suptitle(f"Per-{field.replace('_', ' ')} breakdown", fontsize=11)
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
        out = out_dir / f"{fname}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"wrote {out}")

    # ---------------- summary table (text) ------------------------------ #
    lines = ["metric\t" + "\t".join(labels)]
    for _t, _f, metrics in GROUPS:
        for k, lbl in metrics:
            row = [f"{agg(results[mk], k):.3f}" if agg(results[mk], k) is not None else "–"
                   for mk in models]
            lines.append(f"{k}\t" + "\t".join(row))
    summary = out_dir / "summary_table.txt"
    summary.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
