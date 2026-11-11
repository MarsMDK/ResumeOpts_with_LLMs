"""
step11: core metrics by occupational category, and per-CV values
================================================================
Phase 6, Quantitative Analysis.   Paper items: Fig. 7 (by occupation), SI Table S6, the by-occupation numbers in the Results, and the stacked tests of step10b / step10c.

What it does
    Default mode: computes the seven core metrics (rttr, perplexity, mtld, cos_to_original, cv_jd_similarity,
    within_jd_similarity, top5_disruption) for k = 0..10 one job pool at a time, for the raw resumes and for the
    grounding-corrected resumes. Each sample holds 8 pools of 20 resumes and each pool has one fixed job description,
    so a pool is one occupational category. The metric functions are the ones of step06b (raw) and step07a (corrected),
    called on one pool, so the definitions are identical to the existing tables. At the end of each condition the mean
    over the 8 occupations is compared with the existing table (step06a / step07a) for every (model, prompt, sample, k)
    cell; differences are about 1e-7 for the similarities and 1e-14 for the lexical metrics.
    --per-cv mode: writes the per-CV values at k = 0 and k = 10 (no averaging), one row per (model, prompt, dataset, CV):
    rttr, perplexity, mtld, cv_jd_similarity (k = 0 and k = 10) and cos_to_original (k = 10), plus the occupation and a
    resume_id (hash of the original text). The mean over the 160 CVs of a (model, prompt, dataset) reproduces the existing
    tables (same check, same tolerances).

Inputs  (relative to the repository root)
    augmented_cvs_aggregated/{prompt}/{model}/cv_iter_10.csv           written by step02
    minicheck_corrected_0p5/{prompt}/{model}/cv_iter_10_dNN.csv        written by step04
    The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_N.csv              written by step01 (occupation of each job description)
    global_embedding_cache_BAAI_bge-m3_aggr_v2.npz                     written by step05a
    global_embedding_cache_BAAI_bge-m3_minicheck_corrected.npz         written by step05b
    plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv, plots_output_new_data_aggr_v2/data_mtld_raw_v2.csv,
    plots_output_minicheck_corrected_v3/data_core_metrics_minicheck_corrected.csv   (only for the checks)

Outputs  (in plots_output_by_occupation/)
    data_core_metrics_by_occupation_{raw,corrected}.csv       columns: cv_type, model, model_key, prompt, prompt_label, dataset_id, occupation, k, <7 metrics>
    data_per_cv_k0_k10_{raw,corrected}.csv                    (--per-cv)

Environment
    venv "main". CPU only. Default mode about 6 minutes per condition; --per-cv about 3 to 4 minutes per condition.

Usage  (from anywhere; the script changes to the repository root itself)
    python3 scripts/6_Quantitative_Analysis/step11_metrics_by_occupation.py [--only raw|corrected] [--quick] [--no-check]
    python3 scripts/6_Quantitative_Analysis/step11_metrics_by_occupation.py --per-cv [--only raw|corrected]
        --quick   one model, one prompt, one sample (smoke test of the default mode)
"""
import argparse
import importlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))            # repository root (data folders live here)
os.chdir(ROOT)
sys.path.insert(0, HERE)
RAW = importlib.import_module("step06b_raw_plot_module_and_mtld_table")
COR = importlib.import_module("step07a_corrected_metrics_and_supp_figs3to5")

OUT_DIR = "plots_output_by_occupation"
SAMPLES_DIR = "The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs"
METRICS = ["cos_to_original", "cv_jd_similarity", "within_jd_similarity", "rttr", "perplexity", "mtld", "top5_disruption"]
OCCUPATIONS = ["accountant", "business development", "human resources", "it consultant",
               "operations manager", "public relations", "sales representative", "teacher"]
EXISTING = {"raw": "plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv",
            "corrected": "plots_output_minicheck_corrected_v3/data_core_metrics_minicheck_corrected.csv"}



def _with_disruption(df):
    """Tables written before the top-5 measure was renamed hold `top5_preservation`; disruption = 1 - preservation."""
    if "top5_disruption" not in df.columns and "top5_preservation" in df.columns:
        df = df.copy()
        df["top5_disruption"] = (1.0 - df["top5_preservation"]).round(12)   # rounding keeps exact ties exact
    return df

def occupation_of_jd(dataset_id: int) -> dict:
    """Job description text -> occupation, from the sample file (one fixed job per occupation)."""
    t = pd.read_csv(os.path.join(SAMPLES_DIR, f"all_job_titles_sample_{dataset_id}.csv"))
    m = t.groupby("Job Description")["normalized_job_title"].agg(lambda s: set(s))
    assert all(len(v) == 1 for v in m.values), f"sample {dataset_id}: a job description maps to several occupations"
    return {jd: next(iter(v)) for jd, v in m.items()}


def pool_metrics(df, aug_map, get_embs, mod, jd2occ, dataset_id):
    """Yield (occupation, metrics dict) for every job pool of one (model, prompt, sample) table."""
    df = df.copy()
    df["_occ"] = df["Job Description"].map(jd2occ)
    assert df["_occ"].notna().all(), f"sample {dataset_id}: unmapped job description"
    for occ in OCCUPATIONS:
        sub = df[df["_occ"] == occ].reset_index(drop=True)
        assert len(sub) == 20, f"sample {dataset_id} {occ}: {len(sub)} resumes"
        met = mod.compute_metrics(sub.drop(columns="_occ"), aug_map, get_embs)
        met["top5_disruption"] = np.round(1.0 - np.asarray(met["top5_preservation"], float), 12)      # the stored measure is the disruption
        yield occ, met


def run(condition, quick=False):
    mod = RAW if condition == "raw" else COR
    cache = ("global_embedding_cache_BAAI_bge-m3_aggr_v2.npz" if condition == "raw"
             else "global_embedding_cache_BAAI_bge-m3_minicheck_corrected.npz")
    get_embs = mod.build_get_embs(cache)
    rows = []
    models = mod.MODEL_SPECS[:1] if quick else mod.MODEL_SPECS
    prompts = mod.PROMPT_TYPES[:1] if quick else mod.PROMPT_TYPES
    ids = [1] if quick else mod.DATASET_IDS
    jd2occ = {d: occupation_of_jd(d) for d in ids}
    for spec in models:
        mk, fz = spec["key"], spec["fuzzy"]
        for prompt in prompts:
            if condition == "raw":
                path = mod.resolve_iter10_path(prompt, mod.RAW_CV_BASE_DIRS, mk)
                full = mod.ensure_text_cols(pd.read_csv(path))
            for d in ids:
                if condition == "raw":
                    df = full[full["dataset_id"] == d].reset_index(drop=True)
                else:
                    df = mod.ensure_text_cols(pd.read_csv(mod.resolve_corrected_path(prompt, mk, d)))
                aug_map = mod.detect_augmented_columns(df, mk, fz, K=mod.K_MAX)
                assert len(aug_map) == mod.K_MAX, f"{condition}|{mk}|{prompt}|d{d}: missing k columns"
                for col in aug_map.values():
                    df[col] = df[col].fillna("").astype(str).map(mod.remove_llm_comments)
                df["Resume"] = df["Resume"].map(mod.remove_llm_comments)
                for occ, met in pool_metrics(df, aug_map, get_embs, mod, jd2occ[d], d):
                    for i, k in enumerate(mod.KS):
                        row = dict(cv_type=condition, model=spec["label"], model_key=mk, prompt=prompt,
                                   prompt_label=mod.LEGEND_LABELS[prompt], dataset_id=d, occupation=occ, k=k)
                        for m in METRICS:
                            row[m] = float(met[m][i])
                        rows.append(row)
                print(f"  {condition}|{mk}|{prompt}|d{d:02d} done", flush=True)
    return pd.DataFrame(rows)


def check(condition, df):
    """Mean over occupations vs existing table, per (model, prompt, sample, k)."""
    ex = _with_disruption(pd.read_csv(EXISTING[condition]))
    keys = ["model_key", "prompt", "dataset_id", "k"]
    agg = df.groupby(keys)[[m for m in METRICS if m in ex.columns]].mean().reset_index()
    mg = agg.merge(ex[keys + [m for m in METRICS if m in ex.columns]], on=keys, suffixes=("_occ", "_old"))
    print(f"[{condition}] compared {len(mg)} (model, prompt, sample, k) cells")
    for m in [m for m in METRICS if m in ex.columns]:
        diff = (mg[m + "_occ"] - mg[m + "_old"]).abs()
        print(f"  {m:22s} max |diff| = {diff.max():.3e}   mean |diff| = {diff.mean():.3e}")


def per_cv_values(condition="raw"):
    """Per-CV values at k = 0 and k = 10 (no averaging): one row per (model, prompt, dataset, CV), raw or grounding-corrected resumes."""
    import hashlib
    mod = RAW if condition == "raw" else COR
    cache = ("global_embedding_cache_BAAI_bge-m3_aggr_v2.npz" if condition == "raw"
             else "global_embedding_cache_BAAI_bge-m3_minicheck_corrected.npz")
    get_embs = mod.build_get_embs(cache)
    jd2occ = {d: occupation_of_jd(d) for d in mod.DATASET_IDS}
    rows = []
    for spec in mod.MODEL_SPECS:
        mk, fz = spec["key"], spec["fuzzy"]
        for prompt in mod.PROMPT_TYPES:
            if condition == "raw":
                full = mod.ensure_text_cols(pd.read_csv(mod.resolve_iter10_path(prompt, mod.RAW_CV_BASE_DIRS, mk)))
            for d in mod.DATASET_IDS:
                if condition == "raw":
                    df = full[full["dataset_id"] == d].reset_index(drop=True)
                else:
                    df = mod.ensure_text_cols(pd.read_csv(mod.resolve_corrected_path(prompt, mk, d)))
                aug_map = mod.detect_augmented_columns(df, mk, fz, K=mod.K_MAX)
                col10 = aug_map[10]
                df[col10] = df[col10].fillna("").astype(str).map(mod.remove_llm_comments)
                df["Resume"] = df["Resume"].map(mod.remove_llm_comments)
                assert len(df) == 160
                e0, ek, jd = get_embs(df["Resume"].tolist()), get_embs(df[col10].tolist()), get_embs(df["Job Description"].tolist())
                t0, t10 = df["Resume"].tolist(), df[col10].tolist()
                rows.append(pd.DataFrame({
                    "model_key": mk, "prompt": prompt, "dataset_id": d, "row_idx": range(len(df)),
                    "occupation": df["Job Description"].map(jd2occ[d]).to_numpy(),
                    "resume_id": [hashlib.sha1(t.encode("utf-8", errors="replace")).hexdigest()[:12] for t in t0],
                    "rttr_k0": [mod.compute_rttr(t) for t in t0], "rttr_k10": [mod.compute_rttr(t) for t in t10],
                    "perplexity_k0": [mod.compute_perplexity(t) for t in t0], "perplexity_k10": [mod.compute_perplexity(t) for t in t10],
                    "mtld_k0": [mod.compute_mtld(t) for t in t0], "mtld_k10": [mod.compute_mtld(t) for t in t10],
                    "cv_jd_similarity_k0": (e0 * jd).sum(axis=1), "cv_jd_similarity_k10": (ek * jd).sum(axis=1),
                    "cos_to_original_k10": (e0 * ek).sum(axis=1)}))
            print(f"  per-CV {condition}|{mk}|{prompt} done", flush=True)
    return pd.concat(rows, ignore_index=True)


def check_per_cv(df, condition="raw"):
    """Mean over the 160 CVs of a (model, prompt, dataset) vs the existing per-dataset tables (k = 0 and k = 10)."""
    ex = _with_disruption(pd.read_csv(EXISTING[condition]))
    if condition == "raw":
        ex = ex.merge(pd.read_csv("plots_output_new_data_aggr_v2/data_mtld_raw_v2.csv")[["model_key", "prompt", "dataset_id", "k", "mtld"]],
                      on=["model_key", "prompt", "dataset_id", "k"], how="left")
    keys = ["model_key", "prompt", "dataset_id"]
    g = df.groupby(keys).mean(numeric_only=True).reset_index()
    for metric in ("rttr", "perplexity", "mtld", "cv_jd_similarity", "cos_to_original"):
        for k in (0, 10):
            col = f"{metric}_k{k}"
            if col not in g.columns or metric not in ex.columns:
                continue
            e = ex[ex.k == k][keys + [metric]]
            m = g[keys + [col]].merge(e, on=keys)
            print(f"  per-CV check {condition} {metric:18s} k={k:2d}: {len(m)} cells, max |mean(per-CV) - table| = {(m[col] - m[metric]).abs().max():.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["raw", "corrected"])
    ap.add_argument("--quick", action="store_true", help="one model, one prompt, one sample (smoke test)")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--per-cv", action="store_true", help="only write the per-CV values of the raw resumes at k=0 and k=10")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.per_cv:
        for condition in ([args.only] if args.only else ["raw", "corrected"]):
            df = per_cv_values(condition)
            out = os.path.join(OUT_DIR, f"data_per_cv_k0_k10_{condition}.csv")
            df.to_csv(out, index=False)
            print(f"Saved {out} ({len(df):,} rows)")
            check_per_cv(df, condition)
        return
    for condition in ([args.only] if args.only else ["raw", "corrected"]):
        df = run(condition, quick=args.quick)
        out = os.path.join(OUT_DIR, f"data_core_metrics_by_occupation_{condition}{'_quick' if args.quick else ''}.csv")
        df.to_csv(out, index=False)
        print(f"Saved {out} ({len(df):,} rows)")
        if not args.no_check:
            check(condition, df)


if __name__ == "__main__":
    main()
