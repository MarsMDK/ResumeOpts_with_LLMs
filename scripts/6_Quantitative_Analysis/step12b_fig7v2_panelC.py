"""
step12b_fig7v2_panelC.py
========================
Panel C of Fig. 7 version 2 on its own: top-5 disruption at k = 10 by occupational category, raw (filled) vs corrected (hollow), ALL three models.
Unit: for each occupation, the mean over the 4 prompting strategies inside each (model, dataset) -> 3 models x 10 datasets = 30 values per occupation.
Bar = median of the 30 values, error bar = interquartile range (25th-75th percentile), as in the other panels of the paper figure.
Hatching: reference = highest median (ties broken by the mean); two-sided Mann-Whitney U on the 120 stacked job-pool values of each occupation
(3 models x 4 prompts x 10 datasets), Holm over the comparisons with the reference, raw and corrected tested separately; hatched = reference and
groups with Holm-adjusted p >= 0.05.
Input: plots_output_by_occupation/data_core_metrics_by_occupation_{raw,corrected}.csv (step11).  Output: --outdir (default Agents_HAI_in_Recruitment/figures_fig7v2_panelC)
Usage (from the project root):  python3 scripts/6_Quantitative_Analysis/step12b_fig7v2_panelC.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step09_main_figures_3_to_6 as F   # noqa: E402  (changes directory to the project root)
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

OCC = "plots_output_by_occupation"


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def build():
    rows = []
    for cond in ("raw", "corrected"):
        d = pd.read_csv(os.path.join(OCC, f"data_core_metrics_by_occupation_{cond}.csv"))
        if "top5_disruption" not in d.columns:
            d["top5_disruption"] = (1.0 - d["top5_preservation"]).round(12)
        d = d[d.k == 10]
        units, pools = {}, {}
        for g in sorted(d.occupation.unique()):
            sub = d[d.occupation == g]
            units[g] = sub.groupby(["model_key", "dataset_id"])["top5_disruption"].mean().to_numpy(float)    # mean over the 4 prompts
            pools[g] = sub["top5_disruption"].to_numpy(float)
            assert len(units[g]) == 30 and len(pools[g]) == 120
        ref = max(units, key=lambda g: (np.median(units[g]), units[g].mean()))
        others = [g for g in units if g != ref]
        ps = [float(mannwhitneyu(pools[ref], pools[g], alternative="two-sided").pvalue) for g in others]
        adj = dict(zip(others, holm(np.array(ps))))
        for g in units:
            u = units[g]
            rows.append(dict(condition=cond, group=g, n_units=len(u), median=float(np.median(u)), q25=float(np.percentile(u, 25)),
                             q75=float(np.percentile(u, 75)), reference=(g == ref), p_holm=np.nan if g == ref else float(adj[g]),
                             hatched=bool(g == ref or adj[g] >= 0.05)))
    return pd.DataFrame(rows)


def full_figure(outdir):
    """Whole Fig. 7 v2: panels A and B as in the paper (median and IQR over 40 values per model / 30 per prompt, hatching from the stacked pool tests of
    step10b), panel C from build() above. Tables are written to statistics_by_group_fig7v2_final/ (summary_by_group.csv, extreme_groups_fig7_v2.csv)."""
    out_stats = "statistics_by_group_fig7v2_final"
    os.makedirs(out_stats, exist_ok=True)
    summ = pd.read_csv(os.path.join("statistics_by_group", "summary_by_group.csv"))
    ext = pd.read_csv(os.path.join("statistics_by_group", "extreme_groups_fig7_v2.csv"))
    t = build()
    summ = summ[summ.factor != "occupation"]
    ext = ext[ext.factor != "occupation"]
    add_s = pd.DataFrame([dict(condition=r.condition, factor="occupation", group=r.group, metric="top5_disruption", k=10, n=r.n_units,
                               median=r["median"], q25=r.q25, q75=r.q75) for _, r in t.iterrows()])
    add_e = pd.DataFrame([dict(condition=r.condition, factor="occupation", group=r.group, bar_median=r["median"], reference=r.reference,
                               test="Mann-Whitney U (unpaired), 120 stacked pools", n_pairs=np.nan, median_diff_vs_reference=np.nan,
                               p_vs_reference=np.nan, p_holm=r.p_holm, hatched=r.hatched) for _, r in t.iterrows()])
    pd.concat([summ, add_s], ignore_index=True).to_csv(os.path.join(out_stats, "summary_by_group.csv"), index=False)
    pd.concat([ext, add_e], ignore_index=True).to_csv(os.path.join(out_stats, "extreme_groups_fig7_v2.csv"), index=False)
    os.makedirs(outdir, exist_ok=True)
    F.fig7_v2(os.path.join(out_stats, "summary_by_group.csv"), os.path.join(outdir, "fig7_v2.pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="whole Fig. 7 v2 (panels A, B as in the paper, panel C as defined here) instead of panel C alone")
    ap.add_argument("--outdir", default=os.path.join("Agents_HAI_in_Recruitment", "figures_fig7v2_panelC"))
    args = ap.parse_args()
    if args.full:
        full_figure(args.outdir if args.outdir != os.path.join("Agents_HAI_in_Recruitment", "figures_fig7v2_panelC") else os.path.join("Agents_HAI_in_Recruitment", "figures_fig7v2_final"))
        return
    os.makedirs(args.outdir, exist_ok=True)
    t = build()
    t.to_csv(os.path.join(args.outdir, "panelC_table.csv"), index=False)
    sc, w, gap = 1.25, 0.36, 0.02
    fig, ax = plt.subplots(figsize=(15, 4.7))
    color = F.OCC_COLOR
    for gi, g in enumerate(F.OCC_ORDER):
        for cond, hollow, sign in (("raw", False, -1), ("corrected", True, 1)):
            r = t[(t.condition == cond) & (t.group == g)].iloc[0]
            x = gi + sign * (w / 2 + gap)
            ax.bar(x, r["median"], width=w, facecolor="white" if hollow else color, edgecolor=color, linewidth=2.0 if hollow else 0.8, zorder=2)
            ax.errorbar([x], [r["median"]], yerr=[[r["median"] - r.q25], [r.q75 - r["median"]]], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3, zorder=3)
            if r.hatched:
                ax.bar(x, r["median"], width=w, fill=False, hatch="///", edgecolor=color if hollow else "white", linewidth=0, zorder=2.5)
    ax.set_xlim(-0.7, len(F.OCC_ORDER) - 0.3)
    ax.set_xticks(range(len(F.OCC_ORDER)))
    ax.set_xticklabels([F.OCC_LABELS[o] for o in F.OCC_ORDER], rotation=20, ha="right", rotation_mode="anchor", fontsize=15 * sc)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("top-5 disruption", fontsize=16 * sc)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=15 * sc)
    ax.set_title("C)  By occupational category", loc="left", fontsize=17 * sc, fontweight="bold", pad=10)
    handles = [Patch(facecolor="#555555", edgecolor="#555555", label="raw"),
               Patch(facecolor="white", edgecolor="#555555", linewidth=2.0, label="corrected"),
               Patch(facecolor="#bbbbbb", edgecolor="white", hatch="///", label="most extreme groups")]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=14 * sc, frameon=False, bbox_to_anchor=(1.0, 1.02))
    out = os.path.join(args.outdir, "fig7v2_panelC.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=110)
    print("  Saved:", out)


if __name__ == "__main__":
    main()
