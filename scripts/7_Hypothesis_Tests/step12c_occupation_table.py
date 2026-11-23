"""
step12c_occupation_table.py
===========================
Results by occupational category on the units of Fig. 7: for every category, dataset and model, the value is averaged over the four prompting
strategies, so each category has 3 models x 10 datasets = 30 values per step k. Every number is the MEDIAN of those 30 values; the percentage change
is median(k = 10) / median(k = 0) - 1. Raw and grounding-corrected resumes.

Inputs
    plots_output_by_occupation/data_core_metrics_by_occupation_{raw,corrected}.csv   (step11; one row per model, prompt, dataset, occupation, k)
    minicheck_factuality_0p5/<model>/<prompt>/factuality_dNN.csv                     (step03; unsupported rate tau = 0.5; row_idx indexes the rows of
    The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_N.csv, which gives the occupation of each resume)
Outputs (folder statistics_by_group/)
    occupation_table_30units.csv      condition, occupation, metric, median_k0, median_k1, median_k10, pct_change_k10 (the seven core metrics)
    occupation_unsupported_30units.csv  occupation, U_1, U_10 (median over the 30 values; same units, averaged over the prompts)
    occupation_ranges_30units.csv     for every metric and condition: smallest and largest pct_change_k10 and the occupations that give them
                                       (the ranges quoted in the Results); the same for U_1, U_10 and for top-5 disruption at k = 1, 10
    tableS6_rows.tex                  the eight rows of SI Table S6
Usage (from the project root):  python3 scripts/7_Hypothesis_Tests/step12c_occupation_table.py
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
os.chdir(ROOT)
OCC = "plots_output_by_occupation"
OUT = "statistics_by_group"
SAMPLES_DIR = "The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs"
METRICS = ["rttr", "perplexity", "mtld", "cos_to_original", "cv_jd_similarity", "within_jd_similarity", "top5_disruption"]
NAMES = {"accountant": "Accountant", "business development": "Business Development", "human resources": "Human Resources",
         "it consultant": "IT Consultant", "operations manager": "Operations Manager", "public relations": "Public Relations",
         "sales representative": "Sales Representative", "teacher": "Teacher"}
MODELS = ("Llama3-8B", "Mistral-7B", "Qwen-2.5-7B")
PROMPTS = ("instruction_based", "role_based", "structured_format", "cot_reasoning")


def load(condition):
    d = pd.read_csv(os.path.join(OCC, f"data_core_metrics_by_occupation_{condition}.csv"))
    if "top5_disruption" not in d.columns:
        d["top5_disruption"] = (1.0 - d["top5_preservation"]).round(12)
    return d[d.k.isin([0, 1, 10])]


def core_table():
    rows = []
    for cond in ("raw", "corrected"):
        d = load(cond)
        for occ, s in d.groupby("occupation"):
            u = s.groupby(["model_key", "dataset_id", "k"])[METRICS].mean().reset_index()        # mean over the 4 prompting strategies
            for m in METRICS:
                med = {k: float(np.median(u[u.k == k][m])) for k in (0, 1, 10)}
                assert len(u[u.k == 10]) == 30
                rows.append(dict(condition=cond, occupation=occ, metric=m, median_k0=med[0], median_k1=med[1], median_k10=med[10],
                                 pct_change_k10=(med[10] / med[0] - 1) * 100 if med[0] else np.nan))
    return pd.DataFrame(rows)


def unsupported_table():
    occ_of = {d: pd.read_csv(os.path.join(SAMPLES_DIR, f"all_job_titles_sample_{d}.csv"))["normalized_job_title"].to_numpy() for d in range(1, 11)}
    parts = []
    for model in MODELS:
        for prompt in PROMPTS:
            for d in range(1, 11):
                f = pd.read_csv(os.path.join("minicheck_factuality_0p5", model, prompt, f"factuality_d{d:02d}.csv"))
                f["occupation"] = occ_of[d][f["row_idx"].to_numpy()]
                u = f.groupby(["occupation", "k"])["unsupported_rate"].mean().reset_index()
                u.insert(0, "dataset_id", d); u.insert(0, "prompt", prompt); u.insert(0, "model_key", model)
                parts.append(u)
    u = pd.concat(parts, ignore_index=True)
    u = u.groupby(["occupation", "model_key", "dataset_id", "k"], as_index=False)["unsupported_rate"].mean()       # mean over the prompts
    t = u[u.k.isin([1, 10])].groupby(["occupation", "k"])["unsupported_rate"].median().unstack()
    t.columns = ["U_1", "U_10"]
    return t.reset_index()


def signed(x):
    return "0.0" if abs(x) < 0.05 else ("$+$" if x >= 0 else "$-$") + f"{abs(x):.1f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    core, uns = core_table(), unsupported_table()
    core.to_csv(os.path.join(OUT, "occupation_table_30units.csv"), index=False)
    uns.to_csv(os.path.join(OUT, "occupation_unsupported_30units.csv"), index=False)
    rng = []
    for cond in ("raw", "corrected"):
        for m in METRICS:
            x = core[(core.condition == cond) & (core.metric == m)].set_index("occupation")
            if m != "top5_disruption":                      # the baseline of top-5 disruption is 0: no percentage change
                rng.append(dict(condition=cond, quantity=f"{m} pct_change_k10", min=x.pct_change_k10.min(), min_occupation=x.pct_change_k10.idxmin(),
                                max=x.pct_change_k10.max(), max_occupation=x.pct_change_k10.idxmax()))
            else:
                for k in ("median_k1", "median_k10"):
                    rng.append(dict(condition=cond, quantity=f"top5_disruption {k}", min=x[k].min(), min_occupation=x[k].idxmin(),
                                    max=x[k].max(), max_occupation=x[k].idxmax()))
    for col in ("U_1", "U_10"):
        x = uns.set_index("occupation")[col]
        rng.append(dict(condition="raw", quantity=col, min=x.min(), min_occupation=x.idxmin(), max=x.max(), max_occupation=x.idxmax()))
    pd.DataFrame(rng).to_csv(os.path.join(OUT, "occupation_ranges_30units.csv"), index=False)
    lines = []
    for occ in NAMES:
        g = lambda c, m, col="pct_change_k10": float(core[(core.condition == c) & (core.occupation == occ) & (core.metric == m)][col].iloc[0])
        cells = [signed(g("raw", "rttr")), signed(g("corrected", "rttr")), signed(g("raw", "cv_jd_similarity")), signed(g("corrected", "cv_jd_similarity")),
                 signed(g("raw", "within_jd_similarity")), signed(g("corrected", "within_jd_similarity")),
                 f"{g('raw', 'top5_disruption', 'median_k10'):.3f}", f"{g('corrected', 'top5_disruption', 'median_k10'):.3f}",
                 f"{float(uns[uns.occupation == occ].U_10.iloc[0]):.3f}"]
        lines.append(NAMES[occ] + " & " + " & ".join(cells) + " \\\\")
    open(os.path.join(OUT, "tableS6_rows.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"written to {OUT}/: occupation_table_30units.csv, occupation_unsupported_30units.csv, occupation_ranges_30units.csv, tableS6_rows.tex")


if __name__ == "__main__":
    main()
