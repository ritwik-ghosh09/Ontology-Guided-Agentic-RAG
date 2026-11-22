"""Bar charts of score_v6_captures.py output, aggregated by question type.

v6: gpt-oss-120b upgraded run with vs. without the Ontology (graph) lane, PNGs
in eval/test/results/v6/ontology_ablation_plots/. v7: gpt-oss-120b, qwen3.8-27b
and glm-5.3-flash side by side (all Ontology lane; the concise-Generator
captures of 2026-10-20), SVGs in eval/test/results/v7/. Reads the *.coverage.scores.csv files (retrieval,
coverage/faithfulness and evidence-relation columns) and takes answer
correctness from the plain *.scores.csv.

    .venv/bin/python eval/test/plot_v6_lanes.py [--version v6|v7] [--models gpt-oss-120b ...]

--models plots a subset of the version's runs; the files then carry the model
names as a prefix (e.g. gpt-oss-120b_answer_quality.svg).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"
VERSIONS = {
    "v6": {"out": "ontology_ablation_plots", "fmt": "png", "runs": {
        "With Ontology lane": "gpt-oss-120b_v6_upgraded",
        "Without (Layer 1 only)": "gpt-oss-120b_v6_upgraded_layer1_only"},
        "graph_series": ["With Ontology lane"],
        "answer": [("coverage", "Answer coverage"),
                   ("faithfulness", "Answer faithfulness")],
        "note": "", "footnote": ""},
    "v7": {"out": ".", "fmt": "svg", "runs": {
        "gpt-oss-120b": "gpt-oss-120b_v7", "qwen3.8-27b": "qwen3.8-27b_v7",
        "glm-5.3-flash": "glm-5.3-flash_v7"},
        "graph_series": None,
        "answer": [("answer_correctness", "Answer correctness"),
                   ("coverage", "Answer coverage"),
                   ("faithfulness", "Answer faithfulness")],
        "note": " · v7, Ontology lane",
        "footnote": ("Generator instructed to answer in 4–8 sentences, except 3 of "
                     "the 24 glm-5.3-flash answers (v7-B-7ad66a1f, v7-B-d9940106, "
                     "v7-F-10b16805), which predate the instruction.")},
}
RES = OUT = None   # set per version in main()
TYPES = ["Faktentreue", "Boolesche Logik", "Komplexes Schließen",
         "Kontextuelle Zusammenfassung", "Zeitlicher Vergleich", "Unbeantwortbar"]
ALL = "All items"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"With Ontology lane": "#2a78d6", "Without (Layer 1 only)": "#eb6834",
          "gpt-oss-120b": "#2a78d6", "qwen3.8-27b": "#eb6834", "glm-5.3-flash": "#1baf7a"}
FOOTNOTE = ""      # set per version in main()

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "svg.fonttype": "none",
})


def load(runs):
    frames = {}
    for lbl, stem in runs.items():
        df = pd.read_csv(RES / f"{stem}.coverage.scores.csv")
        plain = RES / f"{stem}.scores.csv"
        if plain.exists():
            ac = pd.read_csv(plain)
            if "answer_correctness" in ac:
                df = df.merge(ac[["id", "answer_correctness"]], on="id", how="left")
        assert set(df.question_type) <= set(TYPES), set(df.question_type) - set(TYPES)
        frames[lbl] = df
    return frames


def auto_ymax(frames, cols, series):
    """Smallest of a few round axis tops that leaves room for the value labels."""
    top = max(np.nanmax(by_type(frames[s], c, TYPES)[0]) for c in cols for s in series)
    return next(c for c in (0.4, 0.6, 0.8, 1.0, 1.1) if top * 1.08 <= c)


def by_type(df, col, types):
    """Mean per question type (NaN rows skipped) plus an all-items mean, with n used."""
    g = df.groupby("question_type")[col]
    means = [g.mean().get(t, np.nan) for t in types] + [df[col].mean()]
    ns = [int(g.count().get(t, 0)) for t in types] + [int(df[col].count())]
    return np.array(means), ns


def xlabels(ns, types):
    names = [t.replace(" ", "\n", 1).replace("Zusammenfassung", "Zusammen-\nfassung")
             for t in types] + [ALL]
    return [f"{name}\n(n={n})" for name, n in zip(names, ns)]


def panel(ax, frames, col, title, ymax, series=None):
    series = series or list(frames)
    # Drop question types with no scored item in any series (e.g. answer metrics on Unbeantwortbar)
    types = [t for t in TYPES
             if any(frames[s].loc[frames[s].question_type == t, col].notna().any() for s in series)]
    k = len(series)
    width = 0.8 / k
    x = np.arange(len(types) + 1)
    ns_ref = None
    for i, lbl in enumerate(series):
        means, ns = by_type(frames[lbl], col, types)
        ns_ref = ns_ref or ns
        pos = x + (i - (k - 1) / 2) * width
        ok = ~np.isnan(means)
        ax.bar(pos[ok], means[ok], width, color=COLORS[lbl], edgecolor=SURFACE,
               linewidth=1.5, label=lbl, zorder=3)
        for px, v in zip(pos[ok], means[ok]):
            ax.text(px, v + ymax * 0.012, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7 if k < 3 else 6, color=INK2)
        for px in pos[~ok]:
            ax.text(px, ymax * 0.012, "n/a", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axvspan(len(types) - 0.5, len(types) + 0.5, color="#f1f0ec", zorder=0)
    ax.set_xticks(x, xlabels(ns_ref, types), fontsize=7.5)
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(axis="both", length=0)
    ax.set_title(title, loc="left")


def figure(frames, panels, suptitle, fname, ymax, series=None, ncols=2):
    if ymax == "auto":
        ymax = auto_ymax(frames, [c for c, _ in panels], series or list(frames))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.6 * ncols, 3.6 * nrows), squeeze=False)
    for ax, (col, title) in zip(axes.flat, panels):
        panel(ax, frames, col, title, ymax, series)
    for ax in list(axes.flat)[len(panels):]:
        ax.remove()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if len(labels) > 1:      # a single series is named in the title instead
        fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False,
                   bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, fontweight="bold")
    bottom = 0
    if FOOTNOTE:
        fig.text(0.01, 0.005, FOOTNOTE, ha="left", va="bottom", fontsize=7.5, color=INK2)
        bottom = 0.1 / nrows
    fig.tight_layout(rect=(0, bottom, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)
    print("wrote", OUT / fname)


def main():
    global RES, OUT, FOOTNOTE
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", choices=list(VERSIONS), default="v6")
    ap.add_argument("--models", nargs="+", help="subset of the version's runs to plot")
    args = ap.parse_args()
    v = VERSIONS[args.version]
    RES = RESULTS / args.version
    OUT = RES / v["out"]
    runs = v["runs"]
    pre = ""
    if args.models:
        runs = {m: runs[m] for m in args.models}
        pre = "_".join(args.models) + "_"
    FOOTNOTE = v["footnote"] if "glm-5.3-flash" in runs or args.version == "v6" else (
        "Generator instructed to answer in 4–8 sentences." if args.version == "v7" else "")
    ext = f'{v["fmt"]}'
    frames = load(runs)
    if len(runs) == 1:
        note = " · " + next(iter(runs)) + v["note"].removeprefix(" ·")
    else:
        note = v["note"]
    graph = v["graph_series"]
    answer = v["answer"]
    figure(frames, answer, f"Answer quality by question type (answerable items only){note}",
           f"{pre}answer_quality.{ext}", 1.0, ncols=len(answer))
    figure(frames, [("files_precision", "Files · precision"), ("files_f1", "Files · F1"),
                    ("chunks_precision", "Chunks · precision"), ("chunks_f1", "Chunks · F1")],
           f"Retrieval precision and F1 by question type{note}",
           f"{pre}retrieval_precision_f1.{ext}", "auto")
    figure(frames, [("files_hit10", "Files · Hit@10"), ("files_mrr", "Files · MRR"),
                    ("chunks_hit10", "Chunks · Hit@10"), ("chunks_mrr", "Chunks · MRR")],
           f"Retrieval hit rate and MRR by question type{note}", f"{pre}retrieval_hit_mrr.{ext}", 1.1)
    figure(frames, [("evidence_precision", "Evidence relations · precision"),
                    ("evidence_f1", "Evidence relations · F1")],
           "Relational evidence by question type "
           + ("(Ontology lane only; Layer 1 walks no relations)" if graph
              else f"(2Wiki triples){note}"),
           f"{pre}evidence_relations.{ext}", 1.1, series=graph)


if __name__ == "__main__":
    main()
