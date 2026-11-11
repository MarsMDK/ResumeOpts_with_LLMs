"""
step10c: Wilcoxon signed-rank tests, k = 0 vs k = 10, on stacked observations
=============================================================================
Phase 7, Hypothesis Tests.   Paper items: the "p < 0.05" statements (by model, by prompt, by occupation; 210 tests, 5 not significant), SI Table S6.

What it does
    Two-sided Wilcoxon signed-rank tests comparing the original resumes (k = 0) with the resumes after 10 rewrites (k = 10) on ALL stacked
    paired observations (dependence between observations is ignored). step10 does the same comparison on 10 per-dataset means.
        per-CV measures (rttr, perplexity, mtld, cv_jd_similarity, cos_to_original): one pair per CV (cos_to_original is 1 at k = 0)
        pool-level measures (within_jd_similarity, top5_disruption): one pair per job pool (occupation in a dataset)
        groups: by model (4 prompts x 1600 CVs = 6400 pairs, 320 pools), by prompt (3 models x 1600 = 4800, 240 pools),
                by occupation (12 model-prompt cells x 200 CVs = 2400, 120 pools); conditions: raw and corrected resumes.
    Differences that are exactly zero are dropped by the test. alpha = 0.05.

Inputs  (relative to the repository root)
    plots_output_by_occupation/data_per_cv_k0_k10_{raw,corrected}.csv                    written by step11 --per-cv
    plots_output_by_occupation/data_core_metrics_by_occupation_{raw,corrected}.csv       written by step11

Outputs  (in statistics_by_group/)
    wilcoxon_stacked_k0_vs_k10.csv   one row per test: n_pairs, n_nonzero, median_k0, median_k10, median_diff, statistic, p_value, significant
    wilcoxon_stacked_k0_vs_k10.md    summary and the non-significant cases

Environment
    venv "main". CPU only, runs in seconds.

Usage  (from anywhere; the script changes to the repository root itself)
    python3 scripts/7_Hypothesis_Tests/step10c_wilcoxon_tests_stacked.py
"""
import os

import numpy as np
import pandas as pd
# Differences are rounded to 9 decimals before ranking so that exactly tied differences stay tied (floating-point noise would otherwise
# break ties and make the p-value depend on the sign convention of the measure).
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
os.chdir(ROOT)
OCC = "plots_output_by_occupation"
OUT = "statistics_by_group"
ALPHA = 0.05
CV_METRICS = ["rttr", "perplexity", "mtld", "cv_jd_similarity", "cos_to_original"]
POOL_METRICS = ["within_jd_similarity", "top5_disruption"]
GROUPINGS = [("by_model", "model_key"), ("by_prompt", "prompt"), ("by_occupation", "occupation")]

def _with_disruption(df):
    """Tables written before the top-5 measure was renamed hold `top5_preservation`; disruption = 1 - preservation."""
    if "top5_disruption" not in df.columns and "top5_preservation" in df.columns:
        df = df.copy()
        df["top5_disruption"] = (1.0 - df["top5_preservation"]).round(12)   # rounding keeps exact ties exact
    return df



def pairs_per_cv(cv, metric):
    a = np.ones(len(cv)) if metric == "cos_to_original" else cv[f"{metric}_k0"].to_numpy(float)
    return a, cv[f"{metric}_k10"].to_numpy(float)


def pairs_pool(pool, metric):
    keys = ["model_key", "prompt", "dataset_id", "occupation"]
    k0 = pool[pool.k == 0].set_index(keys)[metric]
    k10 = pool[pool.k == 10].set_index(keys)[metric]
    j = pd.concat([k0.rename("k0"), k10.rename("k10")], axis=1).dropna()
    return j["k0"].to_numpy(float), j["k10"].to_numpy(float)


def run():
    rows = []
    for condition in ("raw", "corrected"):
        cv = pd.read_csv(os.path.join(OCC, f"data_per_cv_k0_k10_{condition}.csv"))
        pool = _with_disruption(pd.read_csv(os.path.join(OCC, f"data_core_metrics_by_occupation_{condition}.csv")))
        if condition == "corrected":     # same CVs in the same rows as the raw table
            raw = pd.read_csv(os.path.join(OCC, "data_per_cv_k0_k10_raw.csv"))
            keys = ["model_key", "prompt", "dataset_id", "row_idx"]
            a, b = cv.set_index(keys), raw.set_index(keys)
            # a few corrected files store the original text with different invisible formatting (resume_id differs for 2.25% of the rows),
            # but the k = 0 values are identical, so the rows are the same CVs
            assert (a["occupation"] == b["occupation"]).all()
            for m in ("rttr_k0", "perplexity_k0", "mtld_k0", "cv_jd_similarity_k0"):
                assert np.allclose(a[m], b[m], atol=1e-5), f"raw and corrected rows are not aligned ({m})"
        for label, col in GROUPINGS:
            for group in sorted(cv[col].unique()):
                for metric in CV_METRICS + POOL_METRICS:
                    if metric in CV_METRICS:
                        a, b = pairs_per_cv(cv[cv[col] == group], metric)
                        unit = "CV"
                    else:
                        a, b = pairs_pool(pool[pool[col] == group], metric)
                        unit = "pool"
                    ok = ~(np.isnan(a) | np.isnan(b))
                    a, b = a[ok], b[ok]
                    nz = int((a != b).sum())
                    if nz < 2:
                        stat, p = np.nan, np.nan
                    else:
                        res = wilcoxon(np.round(np.asarray(a, float) - np.asarray(b, float), 9), alternative="two-sided")
                        stat, p = float(res.statistic), float(res.pvalue)
                    rows.append(dict(condition=condition, grouping=label, group=group, metric=metric, unit=unit, n_pairs=len(a), n_nonzero=nz,
                                     median_k0=float(np.median(a)), median_k10=float(np.median(b)), median_diff=float(np.median(b - a)),
                                     statistic=stat, p_value=p, significant=bool(p < ALPHA) if p == p else False))
    return pd.DataFrame(rows)


def report(res, path):
    lines = ["# Wilcoxon signed-rank tests, k = 0 vs k = 10, stacked observations", "",
             "Two-sided, alpha = 0.05, all paired observations stacked (dependence ignored). Per-CV measures: one pair per CV; pool-level measures "
             "(within-job similarity, top-5 disruption): one pair per job pool.", "",
             f"Tests: {len(res)}; not significant: {int((~res.significant).sum())}.", ""]
    ns = res[~res.significant]
    lines += ["## Non-significant cases", ""]
    lines += [f"- {r.condition}, {r.grouping}, {r.group}, {r.metric}: n = {r.n_pairs}, median diff = {r.median_diff:+.4f}, p = {r.p_value:.4g}" for r in ns.itertuples()] or ["- none"]
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res = run()
    res.to_csv(os.path.join(OUT, "wilcoxon_stacked_k0_vs_k10.csv"), index=False)
    report(res, os.path.join(OUT, "wilcoxon_stacked_k0_vs_k10.md"))
    print(f"{len(res)} tests written to {OUT}/; not significant: {int((~res.significant).sum())}")
    for r in res[~res.significant].itertuples():
        print(f"  ns: {r.condition} {r.grouping} {r.group} {r.metric} (n={r.n_pairs}, nonzero={r.n_nonzero}) median diff={r.median_diff:+.4f} p={r.p_value:.4g}")
