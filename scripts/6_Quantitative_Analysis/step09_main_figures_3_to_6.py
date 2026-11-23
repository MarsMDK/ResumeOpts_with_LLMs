"""
step09: main-paper figures 3 to 6
=================================
Phase 6, Quantitative Analysis.   Paper items: Figs. 3, 4, 5, 6 and 7.

What it does
    Draws the main results figures from tables that earlier steps already computed; nothing
    is recomputed here. It imports step06b (raw resumes) and step07a (corrected resumes) as
    modules and uses their loaders and constants. Before plotting it checks that the k = 0
    values of the raw and the corrected data coincide (both are the original resumes) and
    stops if they do not.
        main_fig3.pdf               lexical diversity of the raw resumes, by model (1 x 3)
        main_fig4_combined.pdf      raw (a-c) over corrected (d-f): resume-job similarity,
                                    similarity to the original, within-job similarity (2 x 3)
        main_fig5_combined.pdf      raw (a, b) over corrected (c, d): top-5 disruption,
                                    by model and by prompt (2 x 2)
        main_fig_bars_<Model>.pdf   bars for one model, raw vs corrected at k = 1 and k = 10
        main_fig4_onerow.pdf, main_fig5_onerow.pdf   one-row layouts of the same panels
        fig7_v2.pdf                     Fig. 7 as in the paper (only with --fig7-v2; the full figure, with the tables it reads, is built by step12b --full)
        main_fig_summary_by_group.pdf   Fig. 7 (only with --summary-only): raw results at k = 10 by model, by prompt and by occupation,
                                    original resumes (k = 0) as a dashed line, hatching on the most extreme groups
    Lines show the pooled median with an IQR bar (error bars are 25th-75th percentiles); k = 0
    is a grey dot on the dashed baseline. Raw = filled symbols, corrected = hollow symbols.

Inputs  (relative to the repository root)
    plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv      written by step06a
    plots_output_new_data_aggr_v2/data_mtld_raw_v2.csv                   written by step06b
    plots_output_minicheck_corrected_v3/agg_cache_minicheck_corrected_v3b.npz   written by step07a
    statistics_by_group/summary_by_group.csv, extreme_groups.csv            written by step10b (Fig. 7 only)

Outputs
    main_figures_paper/*.pdf    (folder set with --outdir)

Environment
    venv "main". CPU only.

Usage  (from anywhere; the script changes to the repository root itself)
    python3 scripts/6_Quantitative_Analysis/step09_main_figures_3_to_6.py [--model Mistral-7B] [--outdir main_figures_paper] [--summary-only] [--fig7-v2]
        --model          LLM shown in the bar chart (default Mistral-7B)
        --summary-only   only the first version of Fig. 7 (run step11 and step10b first)
        --fig7-v2        only Fig. 7 as in the paper (reads statistics_by_group/ tables; step12b --full writes them and calls this function)
"""

import argparse
import importlib
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# The reference scripts use paths relative to this folder.
HERE = os.path.dirname(os.path.abspath(__file__))        # scripts/6_Quantitative_Analysis/
ROOT = os.path.dirname(os.path.dirname(HERE))            # repository root (data folders live here)
os.chdir(ROOT)
sys.path.insert(0, HERE)
RAW = importlib.import_module("step06b_raw_plot_module_and_mtld_table")
COR = importlib.import_module("step07a_corrected_metrics_and_supp_figs3to5")

MODEL_SPECS = RAW.MODEL_SPECS
PROMPT_TYPES = RAW.PROMPT_TYPES
LEGEND_LABELS = RAW.LEGEND_LABELS
METRIC_CONFIGS = RAW.METRIC_CONFIGS          # (key, ylabel, title, _) ; rows: [0:3] semantic, [3:6] lexical
MODEL_COLORS = RAW.MODEL_COLORS
PROMPT_COLORS = RAW.COLORS
MARKERS = RAW.MARKERS
XS = RAW.XS
K_MAX = RAW.K_MAX

K0_COLOR = "#4d4d4d"
BASE_KW = dict(color="gray", linestyle="--", alpha=0.8, zorder=1)
BASE_LW = 2.2

def add_disruption(agg):
    """Aggregates built from tables that hold `top5_preservation`: disruption = 1 - preservation (median, and the IQR ends swap)."""
    for entry in agg.values():
        if "top5_disruption" not in entry and "top5_preservation" in entry:
            d = entry["top5_preservation"]
            entry["top5_disruption"] = {k2: np.round(1.0 - np.asarray(d[k1], float), 12) for k2, k1 in (("med", "med"), ("lo", "hi"), ("hi", "lo"))}
    return agg



# ------------------------------------------------------------------ helpers
def _arr(d, metric, stat):
    return np.asarray(d[metric][stat], dtype=float)


def style_ax(ax, ylabel, panel, sc=1.0, xlabel=True):
    """Axis style of the reference figures, with ticks 0..K_MAX; sc scales text for narrower figures."""
    if xlabel:
        ax.set_xlabel("optimization step  $k$", fontsize=19 * sc)
    ax.set_ylabel(ylabel, fontsize=19 * sc)
    ax.set_xticks(np.arange(0, K_MAX + 1))
    ax.set_xlim(-0.5, K_MAX + 0.5)
    ax.tick_params(labelsize=18 * sc, labelbottom=True)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.05, 1.08, panel, transform=ax.transAxes, fontsize=19 * sc, fontweight="bold",
            va="bottom", ha="left", clip_on=False)


def draw_series(ax, d, metric, color, marker, label=None, hollow=False, sc=1.0):
    """One series: thin line, IQR bars and markers for k=1..10, none to the k=0 dot (hollow = corrected resumes)."""
    med, lo, hi = _arr(d, metric, "med"), _arr(d, metric, "lo"), _arr(d, metric, "hi")
    ax.plot(XS[1:], med[1:], color=color, linewidth=0.7 * sc, alpha=0.6, zorder=2)
    ax.errorbar(XS[1:], med[1:], yerr=[np.abs(med - lo)[1:], np.abs(hi - med)[1:]], fmt="none",
                ecolor=color, elinewidth=1.2 * sc, capsize=3 * sc, zorder=3)
    if hollow:
        ax.scatter(XS[1:], med[1:], marker=marker, facecolors="white", edgecolors=color,
                   linewidths=1.4 * sc, s=60 * sc ** 2, zorder=4, label=label)
    else:
        ax.scatter(XS[1:], med[1:], marker=marker, color=color, linewidths=0.8 * sc,
                   s=60 * sc ** 2, zorder=4, label=label)


def draw_baseline_k0(ax, d, metric, sc=1.0):
    """Dashed baseline (unchanged) + the single gray k=0 dot with its IQR bar."""
    med0 = _arr(d, metric, "med")[0]
    lo0, hi0 = _arr(d, metric, "lo")[0], _arr(d, metric, "hi")[0]
    ax.axhline(med0, linewidth=BASE_LW * sc, **BASE_KW)
    ax.errorbar([0], [med0], yerr=[[abs(med0 - lo0)], [abs(hi0 - med0)]], fmt="none", ecolor=K0_COLOR,
                elinewidth=1.2 * sc, capsize=3 * sc, zorder=3)
    ax.scatter([0], [med0], marker="o", color=K0_COLOR, s=60 * sc ** 2, linewidths=0.8 * sc, zorder=5)


def shared_legend(fig, labels, colors, markers, sc=1.0, y=1.14):
    handles = [Line2D([0], [0], color=c, marker=m, linewidth=0, markersize=7 * sc, label=l)
               for c, m, l in zip(colors, markers, labels)]
    handles.append(Line2D([0], [0], color="gray", linewidth=BASE_LW * sc, linestyle="--", label="baseline"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=18 * sc, frameon=False,
               bbox_to_anchor=(0.5, y))


def add_row_labels(fig, axes, labels, sc=1.0, x=0.012):
    """Rotated row labels at the far left, vertically centred on each row (call after tight_layout)."""
    fig.canvas.draw()
    for r, text in enumerate(labels):
        row = axes[r] if np.ndim(axes) > 1 else axes
        y0 = min(a.get_position().y0 for a in row)
        y1 = max(a.get_position().y1 for a in row)
        fig.text(x, (y0 + y1) / 2, text, rotation=90, va="center", ha="center", fontsize=19 * sc,
                 fontweight="bold")


def save(fig, out):
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ------------------------------------------------------------------ figures
def fig3_lexical_raw(rm, out):
    """main_fig3: RTTR, perplexity, MTLD for the raw resumes, pooled by model."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, ylabel, _, _), letter in zip(axes, METRIC_CONFIGS[3:6], "abc"):
        for color, spec, marker in zip(MODEL_COLORS, MODEL_SPECS, MARKERS):
            draw_series(ax, rm[spec["key"]], metric, color, marker, spec["label"])
        draw_baseline_k0(ax, rm[MODEL_SPECS[0]["key"]], metric)
        style_ax(ax, ylabel, f"{letter})")
    fig.tight_layout()
    shared_legend(fig, [s["label"] for s in MODEL_SPECS], MODEL_COLORS, MARKERS)
    save(fig, out)


def fig4_semantic(rm, cm, out):
    """main_fig4_combined: raw (a-c) over corrected (d-f); y-axes shared per column."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="col")
    for r, (data, hollow) in enumerate(((rm, False), (cm, True))):
        for c, (metric, ylabel, _, _) in enumerate(METRIC_CONFIGS[:3]):
            ax = axes[r, c]
            for color, spec, marker in zip(MODEL_COLORS, MODEL_SPECS, MARKERS):
                draw_series(ax, data[spec["key"]], metric, color, marker, spec["label"], hollow=hollow)
            draw_baseline_k0(ax, data[MODEL_SPECS[0]["key"]], metric)
            style_ax(ax, ylabel, f"{'abcdef'[r * 3 + c]})", xlabel=(r == 1))
    fig.tight_layout(rect=[0.045, 0, 1, 1])
    add_row_labels(fig, axes, ["Raw resumes", "Corrected resumes"])
    shared_legend(fig, [s["label"] for s in MODEL_SPECS], MODEL_COLORS, MARKERS, y=1.07)
    save(fig, out)


def fig5_top5(rm, rp, cm, cp, out):
    """main_fig5_combined: top-5 disruption; rows raw/corrected, columns by model / by prompt."""
    sc = 10 / 15                                            # keeps printed text size equal to the 15-in figures
    metric = "top5_disruption"
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)
    for r, (by_model, by_prompt, hollow) in enumerate(((rm, rp, False), (cm, cp, True))):
        ax = axes[r, 0]                                     # by model
        for color, spec, marker in zip(MODEL_COLORS, MODEL_SPECS, MARKERS):
            draw_series(ax, by_model[spec["key"]], metric, color, marker, spec["label"], hollow=hollow, sc=sc)
        draw_baseline_k0(ax, by_model[MODEL_SPECS[0]["key"]], metric, sc)
        style_ax(ax, "top-5 disruption", f"{'ac'[r]})", sc, xlabel=(r == 1))
        ax = axes[r, 1]                                     # by prompt
        for color, prompt, marker in zip(PROMPT_COLORS, PROMPT_TYPES, MARKERS):
            draw_series(ax, by_prompt[prompt], metric, color, marker, LEGEND_LABELS[prompt], hollow=hollow, sc=sc)
        draw_baseline_k0(ax, by_prompt[PROMPT_TYPES[0]], metric, sc)
        style_ax(ax, "top-5 disruption", f"{'bd'[r]})", sc, xlabel=(r == 1))
    axes[0, 0].set_ylim(-0.05, 0.85)                        # shared by all four panels; the k = 0 baseline of a disruption is 0
    for ax in axes.flat:
        ax.tick_params(labelleft=True)                      # keep y tick numbers on the right column too
    for ax in axes[0]:
        ax.legend(fontsize=14 * sc, frameon=False, loc="upper right")
    fig.tight_layout(rect=[0.05, 0, 1, 1])
    add_row_labels(fig, axes, ["Raw resumes", "Corrected resumes"], sc)
    save(fig, out)


def fig_bars(rm, cm, model_key, out):
    """Bar chart for one model: raw vs corrected at k=1 and k=10 (filled = raw, hollow = corrected)."""
    spec = next(s for s in MODEL_SPECS if s["key"] == model_key)
    color = MODEL_COLORS[MODEL_SPECS.index(spec)]
    metrics = [("cv_jd_similarity", "resume–job similarity"),
               ("within_jd_similarity", "within-job pool similarity"),
               ("top5_disruption", "top-5 disruption")]
    w, gap = 0.34, 0.02
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, ylabel), letter in zip(axes, metrics, "abc"):
        top = 0.0
        for center, k in ((0, 1), (1, 10)):
            for data, hollow, sign in ((rm, False, -1), (cm, True, 1)):
                d = data[model_key]
                med, lo, hi = _arr(d, metric, "med")[k], _arr(d, metric, "lo")[k], _arr(d, metric, "hi")[k]
                x = center + sign * (w / 2 + gap)
                ax.bar(x, med, width=w, facecolor="white" if hollow else color, edgecolor=color,
                       linewidth=2.0 if hollow else 0.8, zorder=2)
                ax.errorbar([x], [med], yerr=[[med - lo], [hi - med]], fmt="none", ecolor="#222222",
                            elinewidth=1.4, capsize=4, zorder=3)
                top = max(top, hi)
        med0 = _arr(rm[model_key], metric, "med")[0]
        ax.axhline(med0, linewidth=BASE_LW, **BASE_KW)
        ax.set_ylim(0, max(top, med0) * 1.08)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["$k = 1$", "$k = 10$"])
        ax.set_ylabel(ylabel, fontsize=19)
        ax.tick_params(labelsize=18)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.05, 1.08, f"{letter})", transform=ax.transAxes, fontsize=19, fontweight="bold",
                va="bottom", ha="left", clip_on=False)
    fig.tight_layout()
    handles = [Patch(facecolor=color, edgecolor=color, label="raw"),
               Patch(facecolor="white", edgecolor=color, linewidth=2.0, label="corrected"),
               Line2D([0], [0], color="gray", linewidth=BASE_LW, linestyle="--", label="baseline")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=18, frameon=False,
               bbox_to_anchor=(0.5, 1.12))
    fig.text(0.5, 1.135, spec["label"], ha="center", va="bottom", fontsize=20, fontweight="bold")
    save(fig, out)


# ------------------------------------------------- summary by model, prompting strategy and occupation
OCC_LABELS = {"accountant": "Accountant", "business development": "Business dev.", "human resources": "Human res.",
              "it consultant": "IT consultant", "operations manager": "Operations mgr.",
              "public relations": "Public rel.", "sales representative": "Sales rep.", "teacher": "Teacher"}
OCC_ORDER = list(OCC_LABELS)
OCC_COLOR = "#4d4d4d"


def fig_summary_by_group(summary_csv, out, sc=1.25):
    """Raw results only, one bar (k=10) per group.
    The original resumes (k=0) are identical for a fixed measure, so they appear as ONE dashed horizontal line (panels A-C);
    for top-5 disruption the baseline is 0, the origin of the axis, and is not drawn (panels D, H, I). Hatched bar = most extreme group (highest: resume-job, within-job, top-5 disruption; lowest: RTTR).
    Row 1: by model (A-D), row 2: by prompting strategy (E-H), columns RTTR, resume-job similarity, within-job pool similarity, top-5 disruption.
    Row 3 (I): top-5 disruption by occupational category. Error bars = IQR. Values: statistics_by_group/summary_by_group.csv (step10b)."""
    import pandas as pd
    from matplotlib.gridspec import GridSpec
    df = pd.read_csv(summary_csv)
    df = df[df.condition == "raw"]

    def get(factor, group, metric, k):
        r = df[(df.factor == factor) & (df.group == group) & (df.metric == metric) & (df.k == k)]
        return float(r["median"].iloc[0]), float(r["q25"].iloc[0]), float(r["q75"].iloc[0])

    metrics = [("rttr", "RTTR"), ("cv_jd_similarity", "resume–job\nsimilarity"),
               ("within_jd_similarity", "within-job\nsimilarity"), ("top5_disruption", "top-5\ndisruption")]
    prompts = list(PROMPT_TYPES)
    models = [sp["key"] for sp in MODEL_SPECS]
    fig = plt.figure(figsize=(15, 13.6))   # printed at 7.2 in wide (about 6.8 in tall): fonts are about 0.48 x their size in points
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1, 1, 1], hspace=1.0, wspace=0.7, right=0.99)

    # hatched bars = the most extreme group (lowest: RTTR; highest: similarities and top-5 disruption) and the groups not significantly different from it
    # (paired Wilcoxon across the 10 samples, p >= 0.05); table written by step10b
    ext = pd.read_csv(os.path.join(os.path.dirname(summary_csv), "extreme_groups.csv"))

    def panel(ax, factor, groups, colors, labels, metric, rotation):
        meds, his = [], []
        hatched = set(ext[(ext.factor == factor) & (ext.metric == metric) & ext.hatched].group)
        for gi, (g, color) in enumerate(zip(groups, colors)):
            med, lo, hi = get(factor, g, metric, 10)
            ax.bar(gi, med, width=0.62, facecolor=color, edgecolor=color, linewidth=0.8, zorder=2)
            ax.errorbar([gi], [med], yerr=[[med - lo], [hi - med]], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=3)
            if g in hatched:
                ax.bar(gi, med, width=0.62, fill=False, hatch="///", edgecolor="white", linewidth=0, zorder=2.5)
            meds.append(med); his.append(hi)
        top = max(his)
        base = {get(factor, g, metric, 0)[0] for g in groups}
        assert max(base) - min(base) < 1e-9, "k=0 differs across groups: a single baseline line would be wrong"
        b = base.pop()
        if metric != "top5_disruption":                     # top-5 disruption: the baseline (=0) is the axis origin
            ax.axhline(b, linewidth=BASE_LW, **{**BASE_KW, "zorder": 1})
            top = max(top, b)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, rotation=rotation, ha="right", rotation_mode="anchor", fontsize=15 * sc)
        ax.set_ylim(0, top * 1.1)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=15 * sc)

    row_axes = []
    for r, (factor, groups, colors, labels, rot) in enumerate([
            ("model", models, list(MODEL_COLORS[:3]), [sp["label"] for sp in MODEL_SPECS], 25),
            ("prompt", prompts, list(PROMPT_COLORS), [LEGEND_LABELS[p] for p in prompts], 40)]):
        axs = []
        for c, (metric, ylabel) in enumerate(metrics):
            ax = fig.add_subplot(gs[r, c])
            panel(ax, factor, groups, colors, labels, metric, rot)
            ax.set_ylabel(ylabel, fontsize=16 * sc)
            ax.text(-0.02, 1.1, "ABCDEFGH"[r * 4 + c] + ")", transform=ax.transAxes, fontsize=18 * sc, fontweight="bold",
                    va="bottom", ha="right")
            axs.append(ax)
        row_axes.append(axs)
    ax = fig.add_subplot(gs[2, :])
    panel(ax, "occupation", OCC_ORDER, [OCC_COLOR] * len(OCC_ORDER), [OCC_LABELS[o] for o in OCC_ORDER], "top5_disruption", 20)
    ax.set_ylabel("top-5 disruption", fontsize=16 * sc)
    ax.set_title("I)  By occupational category", loc="left", fontsize=17 * sc, fontweight="bold", pad=10)
    fig.canvas.draw()
    for axs, text in zip(row_axes, ("By model", "By prompting strategy")):
        fig.text(0.075, axs[0].get_position().y1 + 0.05, text, fontsize=17 * sc, fontweight="bold", va="bottom")
    handles = [Line2D([0], [0], color="gray", linestyle="--", linewidth=BASE_LW, label="baseline ($k=0$)"),
               Patch(facecolor="#555555", edgecolor="#555555", label="after ten steps ($k=10$)"),
               Patch(facecolor="#555555", edgecolor="white", hatch="///", label="most extreme groups")]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=13 * sc, frameon=False, bbox_to_anchor=(1.0, 1.01))
    save(fig, out)


def fig7_v2(summary_csv, out, sc=1.25):
    """Fig. 7, version 2: top-5 disruption only, raw (filled) vs corrected (hollow) at k=10, as in the bar chart of Fig. 6.
    Row 1: by model (A) and by prompting strategy (B), medians and IQR over the pooled units of statistics_by_group/summary_by_group.csv
    (40 values per model, 30 per prompting strategy). Hatched bars: most extreme group (highest median) and groups not significantly different from it, with raw and corrected resumes tested separately (extreme_groups_fig7_v2.csv, step10b). Row 2 (C): by occupational category: medians and IQR over the 10 per-dataset values, each averaged over the 3 models, the 4 prompting
    strategies and the job pool of the occupation (summary_by_group.csv). The baseline (k=0) is 0, the origin of the axis."""
    import pandas as pd
    from matplotlib.gridspec import GridSpec
    sm = pd.read_csv(summary_csv)
    sm = sm[(sm.metric == "top5_disruption") & (sm.k == 10)]
    def stats(factor, group, cond):
        r = sm[(sm.condition == cond) & (sm.factor == factor) & (sm.group == group)]
        return float(r["median"].iloc[0]), float(r["q25"].iloc[0]), float(r["q75"].iloc[0])

    ext = pd.read_csv(os.path.join(os.path.dirname(summary_csv), "extreme_groups_fig7_v2.csv"))   # step10b: raw and corrected tested separately
    w, gap = 0.36, 0.02

    def panel(ax, factor, groups, colors, labels, rotation):
        for gi, (g, color) in enumerate(zip(groups, colors)):
            for hollow, cond, sign in ((False, "raw", -1), (True, "corrected", 1)):
                med, lo, hi = stats(factor, g, cond)
                x = gi + sign * (w / 2 + gap)
                ax.bar(x, med, width=w, facecolor="white" if hollow else color, edgecolor=color,
                       linewidth=2.0 if hollow else 0.8, zorder=2)
                ax.errorbar([x], [med], yerr=[[med - lo], [hi - med]], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3, zorder=3)
                if g in set(ext[(ext.condition == cond) & (ext.factor == factor) & ext.hatched].group):
                    ax.bar(x, med, width=w, fill=False, hatch="///", edgecolor=color if hollow else "white", linewidth=0, zorder=2.5)
        ax.set_xlim(-0.7, len(groups) - 0.3)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center", rotation_mode="anchor", fontsize=15 * sc)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("top-5 disruption", fontsize=16 * sc)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=15 * sc)

    prompts = list(PROMPT_TYPES)
    models = [sp["key"] for sp in MODEL_SPECS]
    fig = plt.figure(figsize=(15, 9.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[3, 4], hspace=0.8, wspace=0.28, right=0.99)
    axA = fig.add_subplot(gs[0, 0])
    panel(axA, "model", models, list(MODEL_COLORS[:3]), [sp["label"] for sp in MODEL_SPECS], 0)
    axA.set_title("A)  By model", loc="left", fontsize=17 * sc, fontweight="bold", pad=10)
    axB = fig.add_subplot(gs[0, 1])
    panel(axB, "prompt", prompts, list(PROMPT_COLORS), [LEGEND_LABELS[p] for p in prompts], 0)
    axB.set_title("B)  By prompting strategy", loc="left", fontsize=17 * sc, fontweight="bold", pad=10)
    axC = fig.add_subplot(gs[1, :])
    panel(axC, "occupation", OCC_ORDER, [OCC_COLOR] * len(OCC_ORDER), [OCC_LABELS[o] for o in OCC_ORDER], 20)
    axC.set_title("C)  By occupational category", loc="left", fontsize=17 * sc, fontweight="bold", pad=10)
    handles = [Patch(facecolor="#555555", edgecolor="#555555", label="raw"),
               Patch(facecolor="white", edgecolor="#555555", linewidth=2.0, label="corrected"),
               Patch(facecolor="#bbbbbb", edgecolor="white", hatch="///", label="most extreme groups")]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=14 * sc, frameon=False, bbox_to_anchor=(1.0, 1.02))
    save(fig, out)


# ------------------------------------------------- one-row versions (raw + corrected overlaid)
def _overlay(ax, rd, cd, entries, metric, sc=1.0):
    """Raw (filled) and corrected (hollow) series of every entry in the SAME axes; one baseline + k=0 dot."""
    for color, marker, key, label in entries:
        draw_series(ax, rd[key], metric, color, marker, label, hollow=False, sc=sc)
        draw_series(ax, cd[key], metric, color, marker, None, hollow=True, sc=sc)
    draw_baseline_k0(ax, rd[entries[0][2]], metric, sc)


def _kind_handles(sc=1.0):
    """Legend keys that say what filled / hollow / dashed mean."""
    return [Line2D([0], [0], marker="o", color="black", markerfacecolor="black", markeredgecolor="black",
                   linewidth=0, markersize=7 * sc, label="raw"),
            Line2D([0], [0], marker="o", color="black", markerfacecolor="white", markeredgecolor="black",
                   markeredgewidth=1.4 * sc, linewidth=0, markersize=7 * sc, label="corrected"),
            Line2D([0], [0], color="gray", linewidth=BASE_LW * sc, linestyle="--", label="baseline")]


def fig4_onerow(rm, cm, out):
    """One row (1x3): semantic metrics, raw (filled) and corrected (hollow) overlaid, by model."""
    entries = [(c, m, s["key"], s["label"]) for c, m, s in zip(MODEL_COLORS, MARKERS, MODEL_SPECS)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, ylabel, _, _), letter in zip(axes, METRIC_CONFIGS[:3], "abc"):
        _overlay(ax, rm, cm, entries, metric)
        style_ax(ax, ylabel, f"{letter})")
    fig.tight_layout()
    handles = [Line2D([0], [0], color=c, marker=m, linewidth=0, markersize=7, label=s["label"])
               for c, m, s in zip(MODEL_COLORS, MARKERS, MODEL_SPECS)] + _kind_handles()
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=17, frameon=False,
               bbox_to_anchor=(0.5, 1.14))
    save(fig, out)


def fig5_onerow(rm, rp, cm, cp, out):
    """One row (1x2): top-5 disruption by model | by prompt, raw (filled) and corrected (hollow) overlaid."""
    sc = 10 / 15
    metric = "top5_disruption"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    _overlay(axes[0], rm, cm, [(c, m, s["key"], s["label"]) for c, m, s in zip(MODEL_COLORS, MARKERS, MODEL_SPECS)],
             metric, sc)
    _overlay(axes[1], rp, cp, [(c, m, p, LEGEND_LABELS[p]) for c, m, p in zip(PROMPT_COLORS, MARKERS, PROMPT_TYPES)],
             metric, sc)
    for ax, letter in zip(axes, "ab"):
        style_ax(ax, "top-5 disruption", f"{letter})", sc)
        ax.tick_params(labelleft=True)
        n_keys = len(ax.get_legend_handles_labels()[0])      # 3 models | 4 prompts: one row, one column per entry
        ax.legend(fontsize=14 * sc, frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="center",
                  bbox_to_anchor=(0.5, 0.92), ncol=n_keys, columnspacing=1.0, handletextpad=0.2)
    axes[0].set_ylim(-0.05, 1.0)
    fig.tight_layout()
    fig.legend(handles=_kind_handles(sc), loc="upper center", ncol=3, fontsize=18 * sc, frameon=False,
               bbox_to_anchor=(0.5, 1.07))
    save(fig, out)


# ------------------------------------------------------------------ checks + main
def check_baselines(rm, cm):
    """Raw and corrected k=0 values must coincide (both are the original resumes); stop otherwise."""
    for spec in MODEL_SPECS:
        for metric in ("cv_jd_similarity", "within_jd_similarity", "cos_to_original", "top5_disruption",
                       "rttr", "perplexity", "mtld"):
            a, b = _arr(rm[spec["key"]], metric, "med")[0], _arr(cm[spec["key"]], metric, "med")[0]
            if not np.isclose(a, b, atol=1e-6):
                sys.exit(f"STOP: k=0 baseline differs for {spec['key']}/{metric}: raw={a:.6f} corrected={b:.6f}")
    print("  k=0 baselines coincide between raw and corrected data: OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Mistral-7B", choices=[s["key"] for s in MODEL_SPECS])
    ap.add_argument("--outdir", default="main_figures_paper")
    ap.add_argument("--fig7-v2", action="store_true", help="only Fig. 7 version 2 (top-5 disruption, raw vs corrected; needs step10b output, panel C from step12b)")
    ap.add_argument("--summary-only", action="store_true",
                    help="only Fig. 7 (needs statistics_by_group/ from step10b)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if args.fig7_v2:
        fig7_v2(os.path.join("statistics_by_group", "summary_by_group.csv"), os.path.join(args.outdir, "fig7_v2.pdf"))
        return
    if args.summary_only:
        fig_summary_by_group(os.path.join("statistics_by_group", "summary_by_group.csv"),
                             os.path.join(args.outdir, "main_fig_summary_by_group.pdf"))
        return

    print("Loading aggregated data ...")
    _, _, rm, rp = RAW.load_agg_from_csv(RAW.CSV_SOURCE)        # IQR aggregates: by model, by prompt
    _, _, cm, cp = COR.load_agg_cache(COR.AGG_CACHE_PATH)
    rm, rp, cm, cp = (add_disruption(x) for x in (rm, rp, cm, cp))
    check_baselines(rm, cm)

    print("Saving figures ...")
    fig3_lexical_raw(rm, os.path.join(args.outdir, "main_fig3.pdf"))
    fig4_semantic(rm, cm, os.path.join(args.outdir, "main_fig4_combined.pdf"))
    fig5_top5(rm, rp, cm, cp, os.path.join(args.outdir, "main_fig5_combined.pdf"))
    fig_bars(rm, cm, args.model, os.path.join(args.outdir, f"main_fig_bars_{args.model.split('-')[0]}.pdf"))
    fig4_onerow(rm, cm, os.path.join(args.outdir, "main_fig4_onerow.pdf"))
    fig5_onerow(rm, rp, cm, cp, os.path.join(args.outdir, "main_fig5_onerow.pdf"))


if __name__ == "__main__":
    main()
