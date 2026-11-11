"""
suppfig6_7: SI Figs. 6 and 7, core statistics by prompt with top-5 disruption
=============================================================================
Phase 6, Quantitative Analysis.   Paper items: SI Fig. 6 (raw resumes) and SI Fig. 7 (grounding-corrected resumes).

What it does
    Draws the 2 x 3 panels "core statistics pooled by prompting strategy" (median line and IQR band over the 12 model x dataset units of each prompt)
    from the tables of step06a and step07a, without recomputing anything. The last panel shows top-5 DISRUPTION = 1 - top-5 preservation (rounded to
    12 decimals), the fraction of the k = 0 top-5 candidates no longer in the top 5. The pooling helper is the one of the original script.

Inputs  (relative to the repository root)
    plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv                      written by step06a
    plots_output_minicheck_corrected_v3/data_core_metrics_minicheck_corrected.csv       written by step07a

Outputs
    supp_figs_top5_disruption/supp_fig6.pdf, supp_fig7.pdf

Environment
    venv "main". CPU only, runs in seconds.

Usage  (from anywhere; the script changes to the repository root itself)
    python3 scripts/6_Quantitative_Analysis/suppfig6_7_core_stats_by_prompt.py
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))            # repository root (data folders live here)
os.chdir(ROOT)
sys.path.insert(0, HERE)
OUT = "supp_figs_top5_disruption"
os.makedirs(OUT, exist_ok=True)


def all_results_from_csv(path, keys):
    """all_results[model_key][prompt][dataset_id] = {metric: array over k}, as built by the original scripts."""
    df = pd.read_csv(path)
    df["top5_disruption"] = (1.0 - df["top5_preservation"]).round(12)
    res = {}
    for (mk, prompt, d), g in df.groupby(["model_key", "prompt", "dataset_id"]):
        g = g.sort_values("k")
        res.setdefault(mk, {}).setdefault(prompt, {})[int(d)] = {m: g[m].to_numpy(float) for m in keys}
    return res


PANELS = [("cos_to_original", "Sim. to original CV", True), ("cv_jd_similarity", "CV\u2013JD sim.", False), ("within_jd_similarity", "Within-JD sim.", False),
          ("rttr", "RTTR", False), ("perplexity", "PP", False), ("top5_disruption", "Top-5 disruption", False)]
PROMPTS = ["instruction_based", "role_based", "structured_format", "cot_reasoning"]
LABELS = {"instruction_based": "Instruction", "role_based": "Role", "structured_format": "Structured", "cot_reasoning": "CoT"}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def draw(modname, csv_path, out_name):
    """2 x 3 panel, median (line) and IQR band over the 12 (model, dataset) units of each prompt; style of the SI figures of the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mod = importlib.import_module(modname)           # only for the pooling helper of the original script
    keys = [m for m, _, _ in PANELS]
    res = all_results_from_csv(csv_path, keys)
    ks = np.arange(0, 11)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True)
    for ax, (metric, ylabel, excl0) in zip(axes.ravel(), PANELS):
        for color, prompt in zip(COLORS, PROMPTS):
            vecs = [np.asarray(res[mk][prompt][d][metric]) for mk in res for d in res[mk][prompt]]
            med, lo, hi = mod._pool_iqr(vecs)
            x, med, lo, hi = (ks[1:], med[1:], lo[1:], hi[1:]) if excl0 else (ks, med, lo, hi)
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, med, color=color, marker="o", markersize=4, linewidth=1.4, label=LABELS[prompt])
        ax.set_ylabel(ylabel, fontsize=15)
        ax.set_xticks([0, 1, 5, 10])
        ax.tick_params(labelsize=13)
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Augmentation step  $k$", fontsize=15)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=14, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, out_name), bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(OUT, out_name))


if __name__ == "__main__":
    draw("step06a_raw_metrics_table_and_supp_fig6", "plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv", "supp_fig6.pdf")
    draw("step07b_corrected_metrics_legacy_supp_fig7", "plots_output_minicheck_corrected_v3/data_core_metrics_minicheck_corrected.csv", "supp_fig7.pdf")
