"""
suppstats: dataset summary and token lengths (SI table)
=======================================================
Independent of the pipeline (needs the output of phase 1).   Paper item: the dataset-statistics
table in the Supplement (Table tab:token-stats).

What it does
    Summarises the 10 sampled datasets (10 samples x 160 resume-job pairs): pairs, unique
    resumes, unique job descriptions, categories and resumes per job description for each sample,
    and the length distribution of resumes and job descriptions. Lengths are counted in
    whitespace-separated words (consistent with the RTTR and perplexity metrics); std is the
    sample standard deviation (ddof = 1).

Inputs  (relative to the repository root)
    The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_{1..10}.csv
        written by phase 1

Outputs  (default folder supp_stats_final/, set with --outdir)
    stats_dataset_summary.csv    one row per sample
    stats_token_lengths.csv      mean, median, std, p25, p75, p95, max, min, n (pooled)

Environment
    venv "main" (pandas, NumPy). CPU only.

Usage  (from anywhere)
    python3 scripts/Figures_and_dataset_summaries/suppstats_dataset_token_lengths.py [--outdir DIR]
"""

import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs")


def words(text):
    return len(str(text).split())


def stats(x):
    a = np.asarray(x, float)
    return dict(mean=a.mean(), median=np.median(a), std=a.std(ddof=1), p25=np.percentile(a, 25),
                p75=np.percentile(a, 75), p95=np.percentile(a, 95), max=a.max(), min=a.min(), n=len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(ROOT, "supp_stats_final"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rows, cv_len, jd_len = [], [], []
    for d in range(1, 11):
        df = pd.read_csv(os.path.join(DATA_DIR, f"all_job_titles_sample_{d}.csv"))
        rows.append(dict(dataset=d, n_pairs=len(df), n_unique_cvs=df["cv_id"].nunique(),
                         n_unique_jds=df["job_id"].nunique(), n_categories=df["normalized_job_title"].nunique(),
                         avg_cvs_per_jd=len(df) / df["job_id"].nunique()))
        cv_len += df["Resume"].map(words).tolist()
        jd_len += df["Job Description"].map(words).tolist()
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "stats_dataset_summary.csv"), index=False)
    tok = pd.DataFrame([dict(corpus="CV (original)", **stats(cv_len)), dict(corpus="Job Description", **stats(jd_len))])
    tok.to_csv(os.path.join(args.outdir, "stats_token_lengths.csv"), index=False)
    print(tok.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
