"""
step10b: statistics by model, prompting strategy and occupational category
==========================================================================
Phase 7, Hypothesis Tests.   Paper items: Fig. 7 (values and hatching), SI Table S6, the per-group numbers in the Results.

What it does
    Summarises the raw and corrected results by group and tests which groups are as extreme as the most extreme one.
        summary_by_group.csv      median, q25, q75 at k = 0, 1, 10 for every metric, by model, by prompt and by occupation. A "unit" is one
                                  (prompt, sample) or (model, sample) value after averaging over the other factors, so medians and IQRs match
                                  the main-text figures (model: units (prompt, sample) averaged over occupations; prompt: units (model, sample)
                                  averaged over occupations; occupation: units (prompt, sample) averaged over the 3 LLMs)
        tests_by_occupation.csv   Wilcoxon k = 0 vs k = 10 on the 10 per-sample means, per occupation, raw and corrected (first version; the stacked
                                  version is in step10c)
        unsupported_by_group.csv  unsupported rate U_k at k = 1 and 10 by group (tau = 0.5)
        ranges_by_group.csv       range of the median % change across the groups of each factor
        extreme_groups.csv        panels of Fig. 7: the group with the lowest (rttr) or highest (similarities, top-5 disruption) median at k = 10 and the groups
                                  NOT significantly different from it. The tests use ALL stacked observations (dependence ignored): paired two-sided
                                  Wilcoxon on 6400 (model comparisons) or 4800 (prompt comparisons) CV pairs for rttr and cv_jd_similarity, on 320 or 240
                                  job-pool pairs for within_jd_similarity and top5_disruption; Mann-Whitney U on 120 pool values per occupation for the
                                  occupation panel. Holm over the comparisons "extreme group vs each other group" in the panel; hatched = Holm p >= 0.05.
        extreme_groups_per_sample.csv   the same rule on the 10 per-sample means (first version, kept for comparison)

Inputs  (relative to the repository root)
    plots_output_by_occupation/data_core_metrics_by_occupation_{raw,corrected}.csv      written by step11
    plots_output_by_occupation/data_per_cv_k0_k10_raw.csv                               written by step11 --per-cv
    minicheck_factuality_0p5/{model}/{prompt}/factuality_dNN.csv                        written by step03
    The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_N.csv                               written by step01

Outputs  (in statistics_by_group/)
    summary_by_group.csv, tests_by_occupation.csv, unsupported_by_group.csv, ranges_by_group.csv, extreme_groups.csv, extreme_groups_per_sample.csv

Environment
    venv "main". CPU only, about 30 seconds.

Usage  (from anywhere; the script changes to the repository root itself)
    python3 scripts/7_Hypothesis_Tests/step10b_tests_and_summary_by_group.py
"""
import os

import numpy as np
import pandas as pd
# Differences are rounded to 9 decimals before ranking so that exactly tied differences stay tied (floating-point noise would otherwise
# break ties and make the p-value depend on the sign convention of the measure).
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
os.chdir(ROOT)
OUT = "statistics_by_group"
METRICS = ["rttr", "perplexity", "mtld", "cos_to_original", "cv_jd_similarity", "within_jd_similarity", "top5_disruption"]
OCC_FILES = {"raw": "plots_output_by_occupation/data_core_metrics_by_occupation_raw.csv",
             "corrected": "plots_output_by_occupation/data_core_metrics_by_occupation_corrected.csv"}
FACTORS = {"model": "model_key", "prompt": "prompt", "occupation": "occupation"}

def _with_disruption(df):
    """Tables written before the top-5 measure was renamed hold `top5_preservation`; disruption = 1 - preservation."""
    if "top5_disruption" not in df.columns and "top5_preservation" in df.columns:
        df = df.copy()
        df["top5_disruption"] = (1.0 - df["top5_preservation"]).round(12)   # rounding keeps exact ties exact
    return df



def load_occupation():
    return {c: _with_disruption(pd.read_csv(p)) for c, p in OCC_FILES.items()}


def pooled_summary(df, condition):
    """median / q25 / q75 per (factor, group, metric, k).
    Units: model -> (prompt, sample) averaged over occupations (40 per group); prompt -> (model, sample) averaged over occupations
    (30 per group), i.e. the units behind the main-text figures; occupation -> one value per sample, averaged over the 3 models and the 4 prompts (10 per group), so that the spread is the spread across samples only."""
    rows = []
    unit_cols = {"model": ["model_key", "prompt", "dataset_id", "k"],
                 "prompt": ["model_key", "prompt", "dataset_id", "k"],
                 "occupation": ["occupation", "dataset_id", "k"]}
    for factor, col in FACTORS.items():
        base = df.groupby(unit_cols[factor], as_index=False)[METRICS].mean()
        for group, sub in base.groupby(col):
            for metric in METRICS:
                for k in (0, 1, 10):
                    v = sub.loc[sub.k == k, metric].to_numpy(float)
                    rows.append(dict(condition=condition, factor=factor, group=group, metric=metric, k=k,
                                     n=len(v), median=np.median(v), q25=np.percentile(v, 25), q75=np.percentile(v, 75)))
    return rows


def per_sample(df, col, group, metric, k):
    """One value per sample: mean over the other factors inside the sample."""
    s = df[(df[col] == group) & (df.k == k)]
    return s.groupby("dataset_id")[metric].mean().sort_index().to_numpy(float)


def unsupported_by_group():
    """U_k by model / prompt / occupation. A unit is the mean unsupported rate over the rows of one (model, prompt, sample, occupation)
    cell; units are then averaged over the other factors as in pooled_summary (occupations for model and prompt, models and prompts for occupation)."""
    occ_of = {d: pd.read_csv(os.path.join("The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs", f"all_job_titles_sample_{d}.csv"))["normalized_job_title"].to_numpy()
              for d in range(1, 11)}
    rows = []
    for model in ("Llama3-8B", "Mistral-7B", "Qwen-2.5-7B"):
        for prompt in ("instruction_based", "role_based", "structured_format", "cot_reasoning"):
            for d in range(1, 11):
                f = pd.read_csv(os.path.join("minicheck_factuality_0p5", model, prompt, f"factuality_d{d:02d}.csv"))
                f["occupation"] = occ_of[d][f["row_idx"].to_numpy()]
                u = f.groupby(["occupation", "k"])["unsupported_rate"].mean().reset_index()
                u.insert(0, "dataset_id", d); u.insert(0, "prompt", prompt); u.insert(0, "model_key", model)
                rows.append(u)
    u = pd.concat(rows, ignore_index=True)
    out = []
    unit_cols = {"model": ["model_key", "prompt", "dataset_id", "k"], "prompt": ["model_key", "prompt", "dataset_id", "k"],
                 "occupation": ["occupation", "dataset_id", "k"]}
    for factor, col in FACTORS.items():
        base = u.groupby(unit_cols[factor], as_index=False)["unsupported_rate"].mean()
        for group, sub in base.groupby(col):
            for k in (1, 10):
                v = sub.loc[sub.k == k, "unsupported_rate"].to_numpy(float)
                out.append(dict(factor=factor, group=group, k=k, n=len(v), median=np.median(v),
                                q25=np.percentile(v, 25), q75=np.percentile(v, 75)))
    return pd.DataFrame(out)


def extreme_groups_per_sample():
    """Which groups are as extreme as the most extreme one (bars of the by-group summary figure, k=10, raw).
    Reference = group with the lowest (rttr) or highest (similarities, top5_disruption) median bar; ties on the bar are broken by the per-sample mean.
    Test: paired two-sided Wilcoxon over the 10 samples on per-sample means (other factors averaged inside each sample)."""
    raw = _with_disruption(pd.read_csv(OCC_FILES["raw"]))
    raw = raw[raw.k == 10]
    summ = pd.read_csv(os.path.join(OUT, "summary_by_group.csv"))
    summ = summ[(summ.condition == "raw") & (summ.k == 10)]
    panels = [(f, m, mode) for f in ("model", "prompt")
              for m, mode in (("rttr", "min"), ("cv_jd_similarity", "max"), ("within_jd_similarity", "max"), ("top5_disruption", "max"))]
    panels.append(("occupation", "top5_disruption", "max"))
    rows = []
    for factor, metric, mode in panels:
        col = FACTORS[factor]
        v = raw.groupby([col, "dataset_id"])[metric].mean().unstack(col)
        bar = summ[(summ.factor == factor) & (summ.metric == metric)].set_index("group")["median"]
        target = bar.min() if mode == "min" else bar.max()
        tied = [g for g in bar.index if abs(bar[g] - target) < 1e-9]
        ref = (min if mode == "min" else max)(tied, key=lambda g: v[g].mean())
        for g in v.columns:
            p = np.nan if g == ref else float(wilcoxon(np.round(np.asarray(v[ref], float) - np.asarray(v[g], float), 9), alternative="two-sided").pvalue)
            rows.append(dict(factor=factor, metric=metric, mode=mode, group=g, bar_median=float(bar[g]), reference=(g == ref),
                             p_vs_reference=p, hatched=bool(g == ref or p >= 0.05)))
    return pd.DataFrame(rows)


def _holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def extreme_groups():
    """Same hatching rule as extreme_groups_per_sample, but the tests use ALL stacked observations (dependence ignored):
    - per-CV measures (rttr, cv_jd_similarity), from data_per_cv_k0_k10_raw.csv: model comparisons pair the same CV and prompt across models
      (6400 pairs), prompt comparisons pair the same CV and model across prompts (4800 pairs); paired two-sided Wilcoxon;
    - pool-level measures (within_jd_similarity, top5_disruption), from the by-occupation table: model comparisons pair the same pool and
      prompt (320 pairs), prompt comparisons the same pool and model (240 pairs); paired two-sided Wilcoxon;
    - occupations are not paired (different CVs and postings): two-sided Mann-Whitney U on the 120 pool values (3 models x 4 prompts x 10
      datasets) of each occupation.
    Reference = group with the lowest (rttr) or highest (similarities, top5_disruption) median bar at k = 10 (summary_by_group.csv); Holm over the
    comparisons "reference vs each other group" inside the panel; hatched = the reference and the groups with Holm-adjusted p >= 0.05."""
    cv = pd.read_csv(os.path.join("plots_output_by_occupation", "data_per_cv_k0_k10_raw.csv"))
    pool = _with_disruption(pd.read_csv(OCC_FILES["raw"]))
    pool = pool[pool.k == 10]
    summ = pd.read_csv(os.path.join(OUT, "summary_by_group.csv"))
    summ = summ[(summ.condition == "raw") & (summ.k == 10)]
    panels = [(f, m, mode) for f in ("model", "prompt")
              for m, mode in (("rttr", "min"), ("cv_jd_similarity", "max"), ("within_jd_similarity", "max"), ("top5_disruption", "max"))]
    panels.append(("occupation", "top5_disruption", "max"))
    rows = []
    for factor, metric, mode in panels:
        col = FACTORS[factor]
        bar = summ[(summ.factor == factor) & (summ.metric == metric)].set_index("group")["median"]
        target = bar.min() if mode == "min" else bar.max()
        tied = [g for g in bar.index if abs(bar[g] - target) < 1e-9]
        if factor == "occupation":
            v = {g: pool.loc[pool.occupation == g, metric].to_numpy(float) for g in bar.index}
            ref = (min if mode == "min" else max)(tied, key=lambda g: v[g].mean())
            unit, test = "pool", "Mann-Whitney U (unpaired)"
        else:
            if metric in ("rttr", "cv_jd_similarity"):
                d = cv.rename(columns={f"{metric}_k10": "value"})
                other = "prompt" if factor == "model" else "model_key"
                keys = [other, "dataset_id", "row_idx"]
                unit = "CV"
            else:
                d = pool.rename(columns={metric: "value"})
                other = "prompt" if factor == "model" else "model_key"
                keys = [other, "dataset_id", "occupation"]
                unit = "pool"
            wide = d.pivot_table(index=keys, columns=col, values="value", aggfunc="first")
            if unit == "CV":                              # same CV in the same row for every model / prompt
                rid = d.pivot_table(index=keys, columns=col, values="resume_id", aggfunc="first")
                assert (rid.nunique(axis=1) == 1).all(), "rows are not aligned across groups"
            wide = wide.dropna()
            v = {g: wide[g].to_numpy(float) for g in wide.columns}
            ref = (min if mode == "min" else max)(tied, key=lambda g: v[g].mean())
            test = "Wilcoxon signed-rank (paired)"
        others = [g for g in v if g != ref]
        ps, ns, diffs = [], [], []
        for g in others:
            if factor == "occupation":
                p = float(mannwhitneyu(v[ref], v[g], alternative="two-sided").pvalue)
                n = len(v[ref]) + len(v[g]); diff = float(np.median(v[ref]) - np.median(v[g]))
            else:
                p = float(wilcoxon(np.round(np.asarray(v[ref], float) - np.asarray(v[g], float), 9), alternative="two-sided").pvalue)
                n = len(v[ref]); diff = float(np.median(v[ref] - v[g]))
            ps.append(p); ns.append(n); diffs.append(diff)
        adj = _holm(ps)
        rows.append(dict(factor=factor, metric=metric, mode=mode, group=ref, bar_median=float(bar[ref]), reference=True, unit=unit, test=test,
                         n_pairs=np.nan, median_diff_vs_reference=np.nan, p_vs_reference=np.nan, p_holm=np.nan, hatched=True))
        for g, p, a, n, diff in zip(others, ps, adj, ns, diffs):
            rows.append(dict(factor=factor, metric=metric, mode=mode, group=g, bar_median=float(bar[g]), reference=False, unit=unit, test=test,
                             n_pairs=n, median_diff_vs_reference=diff, p_vs_reference=p, p_holm=float(a), hatched=bool(a >= 0.05)))
    return pd.DataFrame(rows)


def extreme_groups_fig7_v2():
    """Hatching of Fig. 7 version 2 (top-5 disruption at k = 10): raw resumes and corrected resumes are tested SEPARATELY (groups are compared within raw and,
    independently, within corrected). Observations: job pools of the by-occupation tables (stacked, dependence ignored).
    - by model: model comparisons pair the same pool and prompt (320 pairs); by prompt: the same pool and model (240 pairs); paired two-sided Wilcoxon;
    - by occupation: 3 models x 4 prompts x 10 datasets = 120 pool values per occupation, two-sided Mann-Whitney U (unpaired); the bar (median of the 10 per-sample values averaged over models and prompts) comes from summary_by_group.csv.
    Reference = group with the highest median bar (ties broken by the mean of the observations); Holm over the comparisons reference vs each other group
    within the panel and condition; hatched = reference and groups with Holm-adjusted p >= 0.05. Bar medians come from summary_by_group.csv."""
    summ = pd.read_csv(os.path.join(OUT, "summary_by_group.csv"))
    rows = []
    for condition in ("raw", "corrected"):
        pool = _with_disruption(pd.read_csv(OCC_FILES[condition]))
        pool = pool[pool.k == 10]
        for factor in ("model", "prompt", "occupation"):
            col = FACTORS[factor]
            if factor == "occupation":
                v = {g: pool.loc[pool.occupation == g, "top5_disruption"].to_numpy(float) for g in sorted(pool.occupation.unique())}
                s_ = summ[(summ.condition == condition) & (summ.factor == factor) & (summ.metric == "top5_disruption") & (summ.k == 10)].set_index("group")["median"]
                bar = {g: float(s_[g]) for g in v}
                test, unit = "Mann-Whitney U (unpaired)", "pool"
            else:
                other = "prompt" if factor == "model" else "model_key"
                wide = pool.pivot_table(index=[other, "dataset_id", "occupation"], columns=col, values="top5_disruption", aggfunc="first").dropna()
                v = {g: wide[g].to_numpy(float) for g in wide.columns}
                s_ = summ[(summ.condition == condition) & (summ.factor == factor) & (summ.metric == "top5_disruption") & (summ.k == 10)].set_index("group")["median"]
                bar = {g: float(s_[g]) for g in v}
                test, unit = "Wilcoxon signed-rank (paired)", "pool"
            target = max(bar.values())
            tied = [g for g in bar if abs(bar[g] - target) < 1e-9]
            ref = max(tied, key=lambda g: v[g].mean())
            others = [g for g in v if g != ref]
            ps, ns, diffs = [], [], []
            for g in others:
                if factor == "occupation":
                    p = float(mannwhitneyu(v[ref], v[g], alternative="two-sided").pvalue); n = len(v[ref]) + len(v[g])
                    diff = float(np.median(v[ref]) - np.median(v[g]))
                else:
                    p = float(wilcoxon(np.round(v[ref] - v[g], 9), alternative="two-sided").pvalue); n = len(v[ref]); diff = float(np.median(v[ref] - v[g]))
                ps.append(p); ns.append(n); diffs.append(diff)
            adj = _holm(ps)
            rows.append(dict(condition=condition, factor=factor, group=ref, bar_median=bar[ref], reference=True, test=test, n_pairs=np.nan,
                             median_diff_vs_reference=np.nan, p_vs_reference=np.nan, p_holm=np.nan, hatched=True))
            for g, p, a, n, d in zip(others, ps, adj, ns, diffs):
                rows.append(dict(condition=condition, factor=factor, group=g, bar_median=bar[g], reference=False, test=test, n_pairs=n,
                                 median_diff_vs_reference=d, p_vs_reference=p, p_holm=float(a), hatched=bool(a >= 0.05)))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    unsupported_by_group().to_csv(os.path.join(OUT, "unsupported_by_group.csv"), index=False)
    occ = load_occupation()
    summary, tests, het = [], [], []
    for condition, df in occ.items():
        summary += pooled_summary(df, condition)
        for group in sorted(df.occupation.unique()):
            for metric in METRICS:
                a, b = per_sample(df, "occupation", group, metric, 0), per_sample(df, "occupation", group, metric, 10)
                p = float(wilcoxon(np.round(np.asarray(a, float) - np.asarray(b, float), 9), alternative="two-sided").pvalue) if not np.allclose(a, b) else np.nan
                tests.append(dict(condition=condition, group=group, metric=metric, n_pairs=len(a),
                                  median_k0=np.median(a), median_k10=np.median(b),
                                  pct_change=(np.median(b) / np.median(a) - 1) * 100, p_value=p, significant=bool(p < 0.05)))
        for factor, col in FACTORS.items():
            groups = sorted(df[col].unique())
            for metric in METRICS:
                pct = {g: (np.median(per_sample(df, col, g, metric, 10)) / np.median(per_sample(df, col, g, metric, 0)) - 1) * 100
                       for g in groups}
                lo_g, hi_g = min(pct, key=pct.get), max(pct, key=pct.get)
                het.append(dict(condition=condition, factor=factor, metric=metric, n_groups=len(groups),
                                min_pct_change=pct[lo_g], min_group=lo_g, max_pct_change=pct[hi_g], max_group=hi_g,
                                range_pct_points=pct[hi_g] - pct[lo_g]))
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "summary_by_group.csv"), index=False)
    extreme_groups_per_sample().to_csv(os.path.join(OUT, "extreme_groups_per_sample.csv"), index=False)
    extreme_groups().to_csv(os.path.join(OUT, "extreme_groups.csv"), index=False)
    extreme_groups_fig7_v2().to_csv(os.path.join(OUT, "extreme_groups_fig7_v2.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(OUT, "tests_by_occupation.csv"), index=False)
    pd.DataFrame(het).to_csv(os.path.join(OUT, "ranges_by_group.csv"), index=False)
    t = pd.DataFrame(tests)
    print(f"summary_by_group.csv, tests_by_occupation.csv ({len(t)} tests, {int((~t.significant).sum())} not significant), ranges_by_group.csv written to {OUT}/")


if __name__ == "__main__":
    main()
