"""
step02b: add the dataset_id column to the rewritten resumes
===========================================================
Phase 2, Iterative rewriting (glue between phases 2 and 3). Paper item: none (bookkeeping).

What it does
    step02 stacks the 10 samples in order (1..10) and does not save the sample number.
    This script restores it as the first column, dataset_id, of every cv_iter_*.csv. The
    row order of each output file equals the order of the stacked source files, and the
    script checks this row by row (Resume and Job Description) before writing anything.

Inputs  (relative to the repository root)
    The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_{1..10}.csv
    augmented_cvs_aggregated/**/cv_iter_*.csv                              written by step02

Outputs
    The same cv_iter_*.csv files, rewritten in place with dataset_id as column 0.
    Files that already have dataset_id are left unchanged.

Environment
    venv "main". CPU only.

Usage  (from the repository root, once, after step02 and before step03)
    python3 scripts/2_Iterative_rewriting/step02b_patch_dataset_id.py
"""

import os
import glob
import pandas as pd

SOURCE_DIR   = "The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs"
OUTPUT_DIR   = "augmented_cvs_aggregated"

# ── Build reference: df_all as Z6 produced it ──────────────────────────────
print("Loading source data...")
dfs = []
for i in range(1, 11):
    path = os.path.join(SOURCE_DIR, f"all_job_titles_sample_{i}.csv")
    df_i = pd.read_csv(path)
    df_i["dataset_id"] = i
    dfs.append(df_i)

df_ref = pd.concat(dfs, ignore_index=True)
ref_resume = df_ref["Resume"].str.strip().values
ref_jd     = df_ref["Job Description"].str.strip().values
ref_did    = df_ref["dataset_id"].values

print(f"Reference: {len(df_ref)} rows, dataset_ids 1–10 ({df_ref['dataset_id'].value_counts().sort_index().to_dict()})")

# ── Patch all cv_iter_*.csv files ──────────────────────────────────────────
csv_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "**", "cv_iter_*.csv"), recursive=True))
print(f"\nFound {len(csv_files)} CSV files to check.\n")

patched = 0
skipped = 0
errors  = 0

for fpath in csv_files:
    df = pd.read_csv(fpath)

    if "dataset_id" in df.columns:
        print(f"  SKIP  {fpath}  (dataset_id already present)")
        skipped += 1
        continue

    if len(df) != len(df_ref):
        print(f"  ERROR {fpath}  (row count {len(df)} ≠ {len(df_ref)})")
        errors += 1
        continue

    # Verify alignment
    resume_ok = (df["Resume"].str.strip().values == ref_resume).all()
    jd_ok     = (df["Job Description"].str.strip().values == ref_jd).all()
    if not resume_ok or not jd_ok:
        print(f"  ERROR {fpath}  (row-position mismatch: Resume={resume_ok}, JD={jd_ok})")
        errors += 1
        continue

    # Insert dataset_id as first column
    df.insert(0, "dataset_id", ref_did)
    df.to_csv(fpath, index=False)
    print(f"  PATCH {fpath}")
    patched += 1

print(f"\nDone. Patched: {patched} | Skipped: {skipped} | Errors: {errors}")
