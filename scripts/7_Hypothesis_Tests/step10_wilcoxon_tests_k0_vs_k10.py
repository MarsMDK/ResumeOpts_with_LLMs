"""
step10: Wilcoxon signed-rank tests, k = 0 vs k = 10
===================================================
Phase 7, Hypothesis Tests.   Paper items: every "p < 0.05" statement (98 tests, 3 not significant).

What it does
    Two-sided Wilcoxon signed-rank tests comparing the original resumes (k = 0) with the
    resumes after 10 rewrites (k = 10) for 7 metrics (rttr, perplexity, mtld, cv_jd_similarity,
    cos_to_original, within_jd_similarity, top5_disruption), in two conditions
    (raw and corrected resumes) and for each pooled group:
        by model    the 3 LLMs, each averaged over the 4 prompts
        by prompt   the 4 prompts, each averaged over the 3 LLMs
    The 10 independently sampled datasets are the paired observations. With n = 10 pairs
    the smallest attainable two-sided p-value is 2 / 2**10 = 0.00195. alpha = 0.05.
    Tests are skipped (p = NaN) when fewer than 2 pairs are available or k = 0 and k = 10 are identical.

Inputs  (relative to the repository root)
    plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv           written by step06a
    plots_output_new_data_aggr_v2/data_mtld_raw_v2.csv                        written by step06b
    plots_output_minicheck_corrected_v3/data_core_metrics_minicheck_corrected.csv   written by step07a

Outputs  (in the repository root)
    statistical_tests_final_results.csv     one row per test
    statistical_tests_final_report.md       summary of the tests

Environment
    venv "main". CPU only, runs in seconds.

Usage  (from anywhere)
    python3 scripts/7_Hypothesis_Tests/step10_wilcoxon_tests_k0_vs_k10.py
"""

import os
import numpy as np
import pandas as pd
# Differences are rounded to 9 decimals before ranking so that exactly tied differences stay tied (floating-point noise would otherwise
# break ties and make the p-value depend on the sign convention of the measure).
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root
RAW_CSV = os.path.join(HERE, "plots_output_new_data_aggr_v2", "data_core_metrics_aggr_raw_v2.csv")
MTLD_CSV = os.path.join(HERE, "plots_output_new_data_aggr_v2", "data_mtld_raw_v2.csv")
COR_CSV = os.path.join(HERE, "plots_output_minicheck_corrected_v3", "data_core_metrics_minicheck_corrected.csv")

METRICS = ["rttr", "perplexity", "mtld", "cv_jd_similarity", "cos_to_original",
           "within_jd_similarity", "top5_disruption"]
ALPHA = 0.05



def _with_disruption(df):
    """Tables written before the top-5 measure was renamed hold `top5_preservation`; disruption = 1 - preservation."""
    if "top5_disruption" not in df.columns and "top5_preservation" in df.columns:
        df = df.copy()
        df["top5_disruption"] = (1.0 - df["top5_preservation"]).round(12)   # rounding keeps exact ties exact
    return df

def load():
    raw = _with_disruption(pd.read_csv(RAW_CSV))
    mtld = pd.read_csv(MTLD_CSV)[["model_key", "prompt", "dataset_id", "k", "mtld"]]
    raw = raw.merge(mtld, on=["model_key", "prompt", "dataset_id", "k"], how="left")
    cor = _with_disruption(pd.read_csv(COR_CSV))
    return {"raw": raw, "corrected": cor}


def run(data):
    rows = []
    for condition, df in data.items():
        for factor, label in (("model_key", "by_model"), ("prompt", "by_prompt")):
            for group in sorted(df[factor].unique()):
                sub = df[df[factor] == group]
                for metric in METRICS:
                    g = sub.groupby(["dataset_id", "k"])[metric].mean().unstack("k")
                    a, b = g[0].to_numpy(float), g[10].to_numpy(float)
                    ok = ~(np.isnan(a) | np.isnan(b))
                    a, b = a[ok], b[ok]
                    if len(a) < 2 or np.allclose(a, b):
                        p, w = np.nan, np.nan
                    else:
                        res = wilcoxon(np.round(np.asarray(a, float) - np.asarray(b, float), 9), alternative="two-sided")
                        p, w = float(res.pvalue), float(res.statistic)
                    rows.append(dict(
                        condition=condition, pooling=label, group=group, metric=metric, n_pairs=int(len(a)),
                        median_k0=float(np.median(a)) if len(a) else np.nan,
                        median_k10=float(np.median(b)) if len(b) else np.nan,
                        pct_change=float((np.median(b) / np.median(a) - 1) * 100) if len(a) and np.median(a) else np.nan,
                        statistic=w, p_value=p, significant=bool(p < ALPHA) if p == p else False))
    return pd.DataFrame(rows)


def report(res, path):
    lines = ["# Wilcoxon signed-rank tests, k = 0 vs k = 10 (final data)", "",
             "Paired over the 10 independently sampled datasets, two-sided, alpha = 0.05. "
             "With 10 pairs the smallest attainable p-value is 0.00195.", ""]
    for (condition, pooling), sub in res.groupby(["condition", "pooling"]):
        lines += [f"## {condition}, {pooling}", "",
                  "| group | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
        for group, g in sub.groupby("group"):
            cells = []
            for m in METRICS:
                r = g[g.metric == m].iloc[0]
                cells.append("n/a" if r.p_value != r.p_value else f"{r.p_value:.4f}{'' if r.significant else ' (ns)'}")
            lines.append(f"| {group} | " + " | ".join(cells) + " |")
        lines.append("")
    ns = res[(~res.significant)]
    lines += ["## Non-significant cases", ""]
    lines += [f"- {r.condition}, {r.pooling}, {r.group}, {r.metric}: p = {r.p_value:.4f}" for r in ns.itertuples()] or ["- none"]
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    res = run(load())
    res.to_csv(os.path.join(HERE, "statistical_tests_final_results.csv"), index=False)
    report(res, os.path.join(HERE, "statistical_tests_final_report.md"))
    print(f"{len(res)} tests written; non-significant: {(~res.significant).sum()}")
    for r in res[~res.significant].itertuples():
        print(f"  ns: {r.condition} {r.pooling} {r.group} {r.metric} p={r.p_value:.4f}")
