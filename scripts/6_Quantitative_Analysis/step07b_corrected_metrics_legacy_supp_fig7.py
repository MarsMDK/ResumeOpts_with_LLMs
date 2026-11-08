"""
step07b: corrected-resume metrics, earlier plotting style
=========================================================
Phase 6, Quantitative Analysis.   Paper item: SI Fig. 7 (assigned from the file's lineage;
the figure itself was not regenerated and compared when the repository was prepared).

What it does
    Earlier version of step07a: the same six metrics for the corrected resumes, drawn as
    core-statistics and percent-change panels by model and by prompt, in a 2.5-97.5 percentile
    version and an IQR version. It has no aggregate cache.

Inputs  (relative to the repository root)
    minicheck_corrected_0p5/{prompt}/{model_key}/cv_iter_10_d{dd}.csv        written by step04
    global_embedding_cache_BAAI_bge-m3_minicheck_corrected.npz               written by step05b

Outputs  (in plots_output_minicheck_corrected/)
    data_core_metrics_minicheck_corrected.csv, agg_core_metrics_minicheck_corrected.csv
    fig1_ ... fig4_ (and fig1_iqr_ ... fig4_iqr_) corrected-resume panels, 8 figures

Environment
    venv "main". CPU only.

Usage  (from the repository root, after step05b)
    python3 scripts/6_Quantitative_Analysis/step07b_corrected_metrics_legacy_supp_fig7.py

Notes
    Writes to a folder different from step07a (plots_output_minicheck_corrected/, without _v3),
    so the two scripts do not overwrite each other.
"""

import os
import re
import glob
import hashlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_LLM_META_RE = re.compile(
    r"^(as you can see|i('ve| have) (also |re)?(removed|reorganized|rewritten|updated|highlighted|added|changed|modified|tailored|adjusted)|"
    r"note that|please note|in this (revised|updated|rewritten)|i hope this|feel free to|"
    r"let me know|this (revised|updated|rewritten|version)|the (above|following) (cv|resume))",
    re.IGNORECASE,
)

# ── OUTPUT DIRECTORY ──────────────────────────────────────────────────────────
OUT_DIR = "plots_output_minicheck_corrected"
os.makedirs(OUT_DIR, exist_ok=True)

# ── SHARED CONFIG ─────────────────────────────────────────────────────────────
EMB_MODEL_NAME = "BAAI/bge-m3"
CORRECTED_DIR  = "minicheck_corrected_0p5"

MODEL_SPECS = [
    dict(key="Llama3-8B",   fuzzy="llama",   label="Llama 3 8B"),
    dict(key="Mistral-7B",  fuzzy="mistral", label="Mistral 7B"),
    dict(key="Qwen-2.5-7B", fuzzy="qwen",    label="Qwen 2.5 7B"),
]

PROMPT_TYPES = ["instruction_based", "role_based", "structured_format", "cot_reasoning"]
LEGEND_LABELS = {
    "instruction_based": "Instruction",
    "role_based":        "Role",
    "structured_format": "Structured",
    "cot_reasoning":     "CoT",
}
DATASET_IDS = list(range(1, 11))
K_MAX = 10
KS    = list(range(0, K_MAX + 1))
XS    = np.array(KS)
XTICKS = np.array([0, 1, 5, 10])  # shared x-tick positions for all panels

COLORS       = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]   # one per prompt
MODEL_COLORS = ["#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]   # one per model

METRIC_KEYS = [
    "cos_to_original",
    "cv_jd_similarity",
    "within_jd_similarity",
    "rttr",
    "perplexity",
    "top5_preservation",
]

METRIC_CONFIGS = [
    # (metric_key,            ylabel,                    panel_title,                       exclude_k0)
    ("cos_to_original",      "Sim. to original CV",     "Similarity to original CV",       True ),
    ("cv_jd_similarity",     "CV\u2013JD sim.",         "CV\u2013JD similarity",           False),
    ("within_jd_similarity", "Within-JD sim.",          "Within-JD similarity",            False),
    ("rttr",                 "RTTR",                    "Lexical diversity \u2013 RTTR",   False),
    ("perplexity",           "PP",                      "Lexical diversity \u2013 PP",     False),
    ("top5_preservation",    "Top-5 preservation",      "Top-5 preservation",              False),
]

USE_WITHIN_JD_PAIR_SAMPLING = False
MAX_PAIRS_PER_JD            = 10_000
STRICT_REQUIRE_ALL_K        = True

# ── GENERAL HELPERS ───────────────────────────────────────────────────────────

def remove_llm_comments(text: str) -> str:
    lines = str(text or "").split("\n")
    out = []
    for line in lines:
        ll = line.strip().lower()
        if ll.startswith(("here is", "here's", "this is", "below is")):
            continue
        if ll.startswith("note:") or ll.startswith("comment:"):
            break
        if _LLM_META_RE.match(line.strip()):
            continue
        out.append(line)
    return " ".join(out).strip()


def resolve_corrected_path(prompt: str, model_key: str, dataset_id: int) -> str:
    """Find the per-dataset corrected CSV for (prompt, model_key, dataset_id).
    Structure: minicheck_corrected_0p5/{prompt}/{model_key}/cv_iter_10_d{dd}.csv
    """
    p = os.path.join(CORRECTED_DIR, prompt, model_key, f"cv_iter_10_d{dataset_id:02d}.csv")
    if os.path.exists(p):
        return p
    mk = model_key.lower()
    pattern = os.path.join(CORRECTED_DIR, "**", f"cv_iter_10_d{dataset_id:02d}.csv")
    for p in glob.glob(pattern, recursive=True):
        s = p.lower()
        if prompt.lower() in s and mk in s:
            return p
    return ""


def detect_augmented_columns(df: pd.DataFrame, model_key_hint: str, fuzzy_hint: str, K: int = 10) -> dict:
    cols       = list(df.columns)
    cols_lower = {c: c.lower() for c in cols}
    mapping    = {}

    for k in range(1, K + 1):
        cand = f"Resume_Augmented_{model_key_hint}_k{k}"
        if cand in df.columns:
            mapping[k] = cand
    if len(mapping) == K:
        return mapping

    if fuzzy_hint:
        for k in range(1, K + 1):
            if k in mapping:
                continue
            candidates = [
                c for c in cols
                if re.match(r"^Resume_Augmented_.*_k%d$" % k, c) and (fuzzy_hint in cols_lower[c])
            ]
            if len(candidates) == 1:
                mapping[k] = candidates[0]
    if len(mapping) == K:
        return mapping

    for k in range(1, K + 1):
        if k not in mapping:
            cand = f"Resume_Augmented_k{k}"
            if cand in df.columns:
                mapping[k] = cand
    return mapping


def ensure_text_cols(df):
    df = df.copy()
    for col in ["Resume", "Job Description"]:
        if col not in df.columns:
            raise KeyError(f"Missing required column: '{col}'")
        df[col] = df[col].fillna("").astype(str)
    return df


def compute_rttr(text: str) -> float:
    tokens = re.findall(r"\w+", str(text).lower())
    n = len(tokens)
    return np.nan if n == 0 else len(set(tokens)) / (n ** 0.5)


def compute_perplexity(text: str) -> float:
    tokens = re.findall(r"\w+", str(text).lower())
    n = len(tokens)
    if n == 0:
        return np.nan
    counts = np.array(list(pd.Series(tokens).value_counts()), dtype=float)
    probs  = counts / n
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, None)))
    return float(np.exp(entropy))


def avg_over_unique(values: np.ndarray, resumes: np.ndarray) -> float:
    tmp = pd.DataFrame({"r": resumes, "v": values})
    return float(tmp.groupby("r")["v"].mean().mean())


def within_jd_sim(emb: np.ndarray, df: pd.DataFrame,
                   sampled: bool = False, max_pairs: int = 10_000) -> float:
    rng  = np.random.default_rng(0)
    vals = []
    for _, grp in df.groupby("Job Description"):
        idx = grp.index.to_numpy()
        n   = idx.size
        if n < 2:
            continue
        e = emb[idx]
        if not sampled:
            sim = e @ e.T
            iu  = np.triu_indices(sim.shape[0], k=1)
            vals.append(float(sim[iu].mean()))
        else:
            m  = min(max_pairs, n * (n - 1) // 2)
            ii = rng.integers(0, n, size=m * 2)
            jj = rng.integers(0, n, size=m * 2)
            mask = ii != jj
            ii, jj = ii[mask][:m], jj[mask][:m]
            vals.append(float(np.sum(emb[idx[ii]] * emb[idx[jj]], axis=1).mean()))
    return np.nan if not vals else float(np.mean(vals))


def _pool(vecs):
    if not vecs:
        nan = np.full(len(KS), np.nan)
        return nan, nan, nan
    stack = np.stack(vecs, axis=0)
    return (
        np.nanpercentile(stack, 50.0, axis=0),
        np.nanpercentile(stack,  2.5, axis=0),
        np.nanpercentile(stack, 97.5, axis=0),
    )


def _pool_iqr(vecs):
    """Same as _pool but band = 25th–75th percentile (IQR)."""
    if not vecs:
        nan = np.full(len(KS), np.nan)
        return nan, nan, nan
    stack = np.stack(vecs, axis=0)
    return (
        np.nanpercentile(stack, 50.0, axis=0),
        np.nanpercentile(stack, 25.0, axis=0),
        np.nanpercentile(stack, 75.0, axis=0),
    )


# ── EMBEDDING CACHE LOADER ────────────────────────────────────────────────────

def build_get_embs(cache_path: str):
    """Load an .npz embedding cache and return a get_embs() closure."""
    assert os.path.exists(cache_path), f"Cache not found: {cache_path}"
    _data  = np.load(cache_path, allow_pickle=False)
    _cache = {str(k): v for k, v in zip(_data["keys"], _data["values"])}
    del _data
    _sample = next(iter(_cache.values()))
    dim = _sample.shape[0]
    print(f"  Cache loaded: {len(_cache):,} embeddings  dim={dim}  ({cache_path})")

    def get_embs(texts: list) -> np.ndarray:
        out, missing = [], []
        for t in texts:
            if not t.strip():
                out.append(np.zeros(dim, dtype=np.float32))
                continue
            h = hashlib.sha1(t.encode("utf-8", errors="replace")).hexdigest()
            if h in _cache:
                out.append(_cache[h])
            else:
                missing.append(t[:80])
        if missing:
            raise KeyError(f"{len(missing)} texts not found in cache. "
                           f"First missing: {missing[0]!r}")
        return np.stack(out).astype(np.float32)

    return get_embs


# ── METRIC COMPUTATION ────────────────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame, aug_map: dict, get_embs) -> dict:
    df      = ensure_text_cols(df)
    jd_emb  = get_embs(df["Job Description"].tolist())
    e0      = get_embs(df["Resume"].tolist())
    resumes = df["Resume"].values

    def E(k):
        if k == 0:
            return e0
        col = aug_map.get(k)
        return get_embs(df[col].tolist()) if col is not None else None

    # (1) Cosine sim to original CV
    cos_orig = np.full(len(KS), np.nan)
    cos_orig[0] = 1.0
    for i, k in enumerate(KS[1:], 1):
        ek = E(k)
        if ek is not None:
            cos_orig[i] = avg_over_unique(np.sum(e0 * ek, axis=1), resumes)

    # (2) Within-JD similarity
    within_jd = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        ek = E(k)
        if ek is not None:
            within_jd[i] = within_jd_sim(
                ek, df, sampled=USE_WITHIN_JD_PAIR_SAMPLING, max_pairs=MAX_PAIRS_PER_JD)

    # (3) CV–JD similarity
    cv_jd = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        ek = E(k)
        if ek is not None:
            cv_jd[i] = avg_over_unique(np.sum(ek * jd_emb, axis=1), resumes)

    # (4) Lexical diversity
    rttr       = np.full(len(KS), np.nan)
    perplexity = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        texts = df["Resume"].tolist() if k == 0 else (
            df[aug_map[k]].tolist() if k in aug_map else None)
        if texts is None:
            continue
        rttr[i]       = avg_over_unique(np.array([compute_rttr(t)       for t in texts]), resumes)
        perplexity[i] = avg_over_unique(np.array([compute_perplexity(t) for t in texts]), resumes)

    # (5) Top-5 preservation
    def _topk_preservation(topk: int) -> np.ndarray:
        per_jd = []
        for _, grp in df.groupby("Job Description"):
            if len(grp) < topk:
                continue
            idx   = grp.index.to_numpy()
            sims0 = np.sum(e0[idx] * jd_emb[idx], axis=1)
            top0  = set(np.argsort(-sims0)[:topk])
            vec = []
            for k in KS:
                ek = E(k)
                if ek is None:
                    vec.append(np.nan); continue
                sims    = np.sum(ek[idx] * jd_emb[idx], axis=1)
                top_now = set(np.argsort(-sims)[:topk])
                vec.append(len(top0 & top_now) / float(topk))
            per_jd.append(vec)
        if not per_jd:
            return np.full(len(KS), np.nan)
        return np.nanmean(np.array(per_jd, dtype=float), axis=0)

    return {
        "cos_to_original":      cos_orig,
        "cv_jd_similarity":     cv_jd,
        "within_jd_similarity": within_jd,
        "rttr":                 rttr,
        "perplexity":           perplexity,
        "top5_preservation":    _topk_preservation(5),
    }


# ── DATA PIPELINE FOR CORE-STATS PLOTS ───────────────────────────────────────

def load_and_compute(get_embs, label=""):
    """Load per-dataset corrected CSVs, compute metrics for each (model, prompt, dataset_id)."""
    print(f"\n=== Loading data [{label}] ===")
    all_results = {}
    for spec in MODEL_SPECS:
        mk, fz = spec["key"], spec["fuzzy"]
        all_results[mk] = {p: {} for p in PROMPT_TYPES}
        skipped = []
        for prompt in PROMPT_TYPES:
            for d in DATASET_IDS:
                path = resolve_corrected_path(prompt, mk, d)
                if not path:
                    skipped.append((prompt, d, "no CSV"))
                    continue
                try:
                    df = pd.read_csv(path)
                    df = ensure_text_cols(df)
                    aug_map = detect_augmented_columns(df, mk, fz, K=K_MAX)
                    if STRICT_REQUIRE_ALL_K and len(aug_map) < K_MAX:
                        missing_ks = sorted(set(range(1, K_MAX + 1)) - set(aug_map.keys()))
                        print(f"    SKIP  {mk}|{prompt}|d{d:02d}: missing k cols {missing_ks}")
                        skipped.append((prompt, d, "missing k"))
                        continue
                    for col in aug_map.values():
                        df[col] = df[col].fillna("").astype(str).map(remove_llm_comments)
                    df["Resume"] = df["Resume"].map(remove_llm_comments)
                    all_results[mk][prompt][d] = compute_metrics(df, aug_map, get_embs)
                except Exception as e:
                    print(f"    ERROR {mk}|{prompt}|d{d:02d}: {e}")
                    skipped.append((prompt, d, "load error"))

        print(f"  {spec['label']:30s}  skipped={len(skipped)}")
    return all_results


def aggregate_pooled(all_results):
    """
    Returns:
      agg_by_model[model_key][metric]  – pooled over prompts × datasets
      agg_by_prompt[prompt][metric]    – pooled over models  × datasets
    """
    agg_by_model = {}
    for spec in MODEL_SPECS:
        mk = spec["key"]
        agg_by_model[mk] = {}
        for metric in METRIC_KEYS:
            vecs = [
                np.asarray(all_results[mk][prompt][d][metric])
                for prompt in PROMPT_TYPES
                for d in all_results[mk][prompt]
            ]
            med, lo, hi = _pool(vecs)
            agg_by_model[mk][metric] = {"med": med, "lo": lo, "hi": hi}

    agg_by_prompt = {}
    for prompt in PROMPT_TYPES:
        agg_by_prompt[prompt] = {}
        for metric in METRIC_KEYS:
            vecs = [
                np.asarray(all_results[spec["key"]][prompt][d][metric])
                for spec in MODEL_SPECS
                for d in all_results[spec["key"]][prompt]
            ]
            med, lo, hi = _pool(vecs)
            agg_by_prompt[prompt][metric] = {"med": med, "lo": lo, "hi": hi}

    return agg_by_model, agg_by_prompt


def aggregate_pooled_iqr(all_results):
    """Same as aggregate_pooled but uses 25th–75th percentile band."""
    agg_by_model = {}
    for spec in MODEL_SPECS:
        mk = spec["key"]
        agg_by_model[mk] = {}
        for metric in METRIC_KEYS:
            vecs = [
                np.asarray(all_results[mk][prompt][d][metric])
                for prompt in PROMPT_TYPES
                for d in all_results[mk][prompt]
            ]
            med, lo, hi = _pool_iqr(vecs)
            agg_by_model[mk][metric] = {"med": med, "lo": lo, "hi": hi}

    agg_by_prompt = {}
    for prompt in PROMPT_TYPES:
        agg_by_prompt[prompt] = {}
        for metric in METRIC_KEYS:
            vecs = [
                np.asarray(all_results[spec["key"]][prompt][d][metric])
                for spec in MODEL_SPECS
                for d in all_results[spec["key"]][prompt]
            ]
            med, lo, hi = _pool_iqr(vecs)
            agg_by_prompt[prompt][metric] = {"med": med, "lo": lo, "hi": hi}

    return agg_by_model, agg_by_prompt



# ── PLOT HELPERS ──────────────────────────────────────────────────────────────

def _draw_band(ax, xs, med, lo, hi, color, label):
    ax.plot(xs, med, marker="o", color=color, label=label,
            linewidth=1.8, markersize=5, zorder=3)
    m = np.isfinite(lo) & np.isfinite(hi)
    if m.any():
        ax.fill_between(xs[m], lo[m], hi[m], alpha=0.15, color=color, zorder=2)


def _style_ax(ax, ylabel, show_xlabel=False):
    if show_xlabel:
        ax.set_xlabel("Augmentation step  $k$", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_xticks(XTICKS)
    ax.tick_params(labelsize=18)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_shared_legend(fig, labels, colors):
    """Single legend row centred at the bottom of the figure, outside the panels."""
    handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8, markersize=5, label=l)
        for c, l in zip(colors, labels)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(labels),
        fontsize=18,
        frameon=True,
        bbox_to_anchor=(0.5, -0.06),
    )


def plot_core_stats_panel(agg_entries, labels, colors, suptitle, out_path):
    """Draw a 2×3 panel of core statistics metrics with a single shared legend."""
    n_metrics = len(METRIC_CONFIGS)
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 8), sharex=True)
    axes_flat = axes.flatten()

    for col_idx, (ax, (metric_key, ylabel, subtitle, excl_k0)) in enumerate(
            zip(axes_flat, METRIC_CONFIGS)):
        _xs = XS[1:] if excl_k0 else XS
        for color, label, d in zip(colors, labels, agg_entries):
            med = d[metric_key]["med"]
            lo  = d[metric_key]["lo"]
            hi  = d[metric_key]["hi"]
            if excl_k0:
                med, lo, hi = med[1:], lo[1:], hi[1:]
            _draw_band(ax, _xs, med, lo, hi, color, label)
        row = col_idx // n_cols
        show_x = (row == n_rows - 1)
        _style_ax(ax, ylabel, show_xlabel=show_x)

    for ax in axes_flat[n_metrics:]:
        ax.set_visible(False)

    fig.tight_layout()
    _add_shared_legend(fig, labels, colors)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── PERCENTAGE-CHANGE HELPERS AND PLOT ───────────────────────────────────────

# Panel-level y-labels for the % change figures (all share the same unit).
METRIC_CONFIGS_PCT = [
    # (metric_key,            ylabel,                   panel_title,                       exclude_k0)
    ("cos_to_original",      "% change from k=0",      "Similarity to original CV",       True ),
    ("cv_jd_similarity",     "% change from k=0",      "CV\u2013JD similarity",           False),
    ("within_jd_similarity", "% change from k=0",      "Within-JD similarity",            False),
    ("rttr",                 "% change from k=0",      "Lexical diversity \u2013 RTTR",   False),
    ("perplexity",           "% change from k=0",      "Lexical diversity \u2013 PP",     False),
    ("top5_preservation",    "% change from k=0",      "Top-5 preservation",              False),
]


def _to_pct_change(d: dict) -> dict:
    """
    Convert an {med, lo, hi} dict (shape len(KS)) to percentage change
    relative to the k=0 value.

    For cos_to_original the k=0 entry is always 1.0 (by construction), so
    the percentage change is well-defined even though the panel starts at k=1.
    For all other metrics the k=0 entry is the empirical baseline.

    Returns a new dict with the same keys; the k=0 entry is set to 0.0.
    """
    out = {}
    for key in ("med", "lo", "hi"):
        arr  = np.array(d[key], dtype=float)
        base = arr[0]   # k=0 value
        if np.isfinite(base) and base != 0.0:
            pct = (arr - base) / np.abs(base) * 100.0
        else:
            pct = np.full_like(arr, np.nan)
            pct[0] = 0.0
        out[key] = pct
    return out


def _convert_agg_to_pct(agg_entries: list) -> list:
    """Apply _to_pct_change to every metric in every entry of agg_entries."""
    return [
        {metric: _to_pct_change(entry[metric]) for metric in METRIC_KEYS}
        for entry in agg_entries
    ]


def plot_pct_change_panel(agg_entries, labels, colors, suptitle, out_path):
    """
    Draw a 2×3 panel identical in structure to plot_core_stats_panel but
    showing percentage change from the k=0 baseline instead of absolute values.
    A horizontal dashed line at y=0 marks the baseline.
    """
    pct_entries = _convert_agg_to_pct(agg_entries)

    n_metrics = len(METRIC_CONFIGS_PCT)
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 8), sharex=True)
    axes_flat = axes.flatten()

    for col_idx, (ax, (metric_key, ylabel, subtitle, excl_k0)) in enumerate(
            zip(axes_flat, METRIC_CONFIGS_PCT)):
        _xs = XS[1:] if excl_k0 else XS
        for color, label, d in zip(colors, labels, pct_entries):
            med = d[metric_key]["med"]
            lo  = d[metric_key]["lo"]
            hi  = d[metric_key]["hi"]
            if excl_k0:
                med, lo, hi = med[1:], lo[1:], hi[1:]
            _draw_band(ax, _xs, med, lo, hi, color, label)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", zorder=1)
        row = col_idx // n_cols
        show_x = (row == n_rows - 1)
        _style_ax(ax, ylabel, show_xlabel=show_x)

    for ax in axes_flat[n_metrics:]:
        ax.set_visible(False)

    fig.tight_layout()
    _add_shared_legend(fig, labels, colors)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── CSV EXPORT ────────────────────────────────────────────────────────────────

def save_core_metrics_csv(all_results, cv_type: str, out_path: str):
    """
    Save the full per-(model, prompt, dataset, k) metric table.

    Columns: cv_type | model | prompt | dataset_id | k | <metric> ...

    One row per (model, prompt, dataset_id, k).  Each metric column contains
    the scalar value computed for that combination.  This is the raw
    distribution needed for statistical tests across datasets at each k.
    """
    rows = []
    for spec in MODEL_SPECS:
        mk = spec["key"]
        for prompt in PROMPT_TYPES:
            for d, metrics in all_results[mk][prompt].items():
                for i, k in enumerate(KS):
                    row = dict(
                        cv_type=cv_type,
                        model=spec["label"],
                        model_key=mk,
                        prompt=prompt,
                        prompt_label=LEGEND_LABELS[prompt],
                        dataset_id=d,
                        k=k,
                    )
                    for metric in METRIC_KEYS:
                        row[metric] = float(metrics[metric][i])
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(df):,} rows)")


def save_aggregated_csv(all_results, cv_type: str, out_path: str):
    """
    Save the aggregated (median + p2.5 + p97.5) table pooled two ways:
      - pooled_by = 'model'  : one entry per (model, k, metric), band over prompts × datasets
      - pooled_by = 'prompt' : one entry per (prompt, k, metric), band over models  × datasets

    Columns: cv_type | pooled_by | group | group_label | k | metric | median | p025 | p975
    """
    rows = []

    # pool by model
    for spec in MODEL_SPECS:
        mk = spec["key"]
        for metric in METRIC_KEYS:
            vecs = [
                np.asarray(all_results[mk][prompt][d][metric])
                for prompt in PROMPT_TYPES
                for d in all_results[mk][prompt]
            ]
            med, lo, hi = _pool(vecs)
            for i, k in enumerate(KS):
                rows.append(dict(
                    cv_type=cv_type,
                    pooled_by="model",
                    group=mk,
                    group_label=spec["label"],
                    k=k,
                    metric=metric,
                    median=float(med[i]),
                    p025=float(lo[i]),
                    p975=float(hi[i]),
                ))

    # pool by prompt
    for prompt in PROMPT_TYPES:
        for metric in METRIC_KEYS:
            vecs = [
                np.asarray(all_results[spec["key"]][prompt][d][metric])
                for spec in MODEL_SPECS
                for d in all_results[spec["key"]][prompt]
            ]
            med, lo, hi = _pool(vecs)
            for i, k in enumerate(KS):
                rows.append(dict(
                    cv_type=cv_type,
                    pooled_by="prompt",
                    group=prompt,
                    group_label=LEGEND_LABELS[prompt],
                    k=k,
                    metric=metric,
                    median=float(med[i]),
                    p025=float(lo[i]),
                    p975=float(hi[i]),
                ))

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(df):,} rows)")



# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Load embedding cache ───────────────────────────────────────────────
    print("Loading embedding cache...")
    cache_path = f"global_embedding_cache_{EMB_MODEL_NAME.replace('/', '_')}_minicheck_corrected.npz"
    get_embs   = build_get_embs(cache_path)

    # ── 2. Corrected CVs: compute metrics ────────────────────────────────────
    all_results = load_and_compute(get_embs=get_embs, label="minicheck_corrected")
    agg_by_model,     agg_by_prompt     = aggregate_pooled(all_results)
    agg_by_model_iqr, agg_by_prompt_iqr = aggregate_pooled_iqr(all_results)

    # ── 3. Save CSVs ─────────────────────────────────────────────────────────
    print("\n=== Saving CSVs ===")

    save_core_metrics_csv(
        all_results, cv_type="minicheck_corrected",
        out_path=os.path.join(OUT_DIR, "data_core_metrics_minicheck_corrected.csv"),
    )
    save_aggregated_csv(
        all_results, cv_type="minicheck_corrected",
        out_path=os.path.join(OUT_DIR, "agg_core_metrics_minicheck_corrected.csv"),
    )

    # ── 4. Save figures (p2.5–97.5 band) ────────────────────────────────────
    print("\n=== Saving figures ===")

    plot_core_stats_panel(
        agg_entries=[agg_by_model[spec["key"]] for spec in MODEL_SPECS],
        labels=[spec["label"] for spec in MODEL_SPECS],
        colors=MODEL_COLORS[:len(MODEL_SPECS)],
        suptitle=(
            "Core statistics \u2013 MiniCheck-corrected CVs, pooled by model\n"
            "median  |  band = 2.5th\u201397.5th percentile  (pooled over prompts \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig1_core_stats_by_model_corrected.pdf"),
    )

    plot_core_stats_panel(
        agg_entries=[agg_by_prompt[p] for p in PROMPT_TYPES],
        labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
        colors=COLORS[:len(PROMPT_TYPES)],
        suptitle=(
            "Core statistics \u2013 MiniCheck-corrected CVs, pooled by prompt\n"
            "median  |  band = 2.5th\u201397.5th percentile  (pooled over models \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig2_core_stats_by_prompt_corrected.pdf"),
    )

    plot_pct_change_panel(
        agg_entries=[agg_by_model[spec["key"]] for spec in MODEL_SPECS],
        labels=[spec["label"] for spec in MODEL_SPECS],
        colors=MODEL_COLORS[:len(MODEL_SPECS)],
        suptitle=(
            "% change from baseline \u2013 MiniCheck-corrected CVs, pooled by model\n"
            "median  |  band = 2.5th\u201397.5th percentile  (pooled over prompts \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig3_pct_change_by_model_corrected.pdf"),
    )

    plot_pct_change_panel(
        agg_entries=[agg_by_prompt[p] for p in PROMPT_TYPES],
        labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
        colors=COLORS[:len(PROMPT_TYPES)],
        suptitle=(
            "% change from baseline \u2013 MiniCheck-corrected CVs, pooled by prompt\n"
            "median  |  band = 2.5th\u201397.5th percentile  (pooled over models \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig4_pct_change_by_prompt_corrected.pdf"),
    )

    # ── 5. IQR-band variants (25th-75th percentile) ───────────────────────────
    print("\n=== Saving IQR-band figures ===")

    plot_core_stats_panel(
        agg_entries=[agg_by_model_iqr[spec["key"]] for spec in MODEL_SPECS],
        labels=[spec["label"] for spec in MODEL_SPECS],
        colors=MODEL_COLORS[:len(MODEL_SPECS)],
        suptitle=(
            "Core statistics \u2013 MiniCheck-corrected CVs, pooled by model\n"
            "median  |  band = 25th\u201375th percentile  (pooled over prompts \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig1_iqr_core_stats_by_model_corrected.pdf"),
    )

    plot_core_stats_panel(
        agg_entries=[agg_by_prompt_iqr[p] for p in PROMPT_TYPES],
        labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
        colors=COLORS[:len(PROMPT_TYPES)],
        suptitle=(
            "Core statistics \u2013 MiniCheck-corrected CVs, pooled by prompt\n"
            "median  |  band = 25th\u201375th percentile  (pooled over models \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig2_iqr_core_stats_by_prompt_corrected.pdf"),
    )

    plot_pct_change_panel(
        agg_entries=[agg_by_model_iqr[spec["key"]] for spec in MODEL_SPECS],
        labels=[spec["label"] for spec in MODEL_SPECS],
        colors=MODEL_COLORS[:len(MODEL_SPECS)],
        suptitle=(
            "% change from baseline \u2013 MiniCheck-corrected CVs, pooled by model\n"
            "median  |  band = 25th\u201375th percentile  (pooled over prompts \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig3_iqr_pct_change_by_model_corrected.pdf"),
    )

    plot_pct_change_panel(
        agg_entries=[agg_by_prompt_iqr[p] for p in PROMPT_TYPES],
        labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
        colors=COLORS[:len(PROMPT_TYPES)],
        suptitle=(
            "% change from baseline \u2013 MiniCheck-corrected CVs, pooled by prompt\n"
            "median  |  band = 25th\u201375th percentile  (pooled over models \u00d7 datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig4_iqr_pct_change_by_prompt_corrected.pdf"),
    )

    print(f"\nDone. 8 figures and 2 CSVs saved to ./{OUT_DIR}/")



if __name__ == "__main__":
    main()
