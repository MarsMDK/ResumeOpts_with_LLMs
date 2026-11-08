"""
step07a: metrics table for the corrected resumes
================================================
Phase 6, Quantitative Analysis.   Paper items: the corrected-resume curves of Figs. 4-6 and
SI Figs. 3-5. Its aggregate cache and metric table are read by step09 and step10.

What it does
    Same six metrics as step06a (cos_to_original, cv_jd_similarity, within_jd_similarity, rttr,
    perplexity, top5_preservation) computed on the resumes after Grounding Intervention, with
    BGE-M3 embeddings. Pooled as the median with a 2.5-97.5 percentile band and an IQR band,
    by LLM (over prompts x samples) and by prompt (over LLMs x samples). k = 0 is the original resume, so the k = 0 values
    coincide with the raw ones (step09 checks this).

Inputs  (relative to the repository root)
    minicheck_corrected_0p5/{prompt}/{model_key}/cv_iter_10_d{dd}.csv        written by step04
    global_embedding_cache_BAAI_bge-m3_minicheck_corrected.npz               written by step05b

Outputs  (in plots_output_minicheck_corrected_v3/)
    data_core_metrics_minicheck_corrected.csv          one row per (model, prompt, sample, k)
    agg_core_metrics_minicheck_corrected.csv           pooled medians and bands
    agg_cache_minicheck_corrected_v3b.npz              aggregate cache read by step09
    fig1_ ... fig4_ core-statistics and percent-change panels, by model and by prompt, in a
    2.5-97.5 percentile version and an IQR version (the SI Figs. 3-5 candidates), plus the
    top-5 preservation figures

Environment
    venv "main". CPU only.

Usage  (from the repository root, after step05b)
    python3 scripts/6_Quantitative_Analysis/step07a_corrected_metrics_and_supp_figs3to5.py

Notes
    If agg_cache_minicheck_corrected_v3b.npz already exists, it is loaded instead of recomputing
    the metrics (delete it to force a recomputation).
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
OUT_DIR = "plots_output_minicheck_corrected_v3"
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
XTICKS = np.arange(1, K_MAX + 1)   # x-tick labels 1..10

COLORS       = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]   # one per prompt
MODEL_COLORS = ["#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]   # one per model
MARKERS      = ["o", "s", "^", "D"]                            # one per series

METRIC_KEYS = [
    "cos_to_original",
    "cv_jd_similarity",
    "within_jd_similarity",
    "rttr",
    "perplexity",
    "mtld",
    "top5_preservation",
]

METRIC_CONFIGS = [
    # (metric_key,            ylabel,                          panel_title,                       exclude_k0)
    ("cv_jd_similarity",     "resume–job similarity",    "CV–JD similarity",           False),
    ("cos_to_original",      "sim. to original resume",       "Similarity to original CV",       False),
    ("within_jd_similarity", "within-job pool similarity",    "Within-JD similarity",            False),
    ("rttr",                 "RTTR",                          "Lexical diversity – RTTR",   False),
    ("perplexity",           "Unigram Perplexity",            "Lexical diversity – PP",     False),
    ("mtld",                 "MTLD",                          "Lexical diversity – MTLD",   False),
]

METRIC_CONFIGS_PCT = [
    # (metric_key,            ylabel,                   panel_title,                       exclude_k0)
    ("cv_jd_similarity",     "% change from baseline", "CV–JD similarity",           False),
    ("cos_to_original",      "% change from baseline", "similarity to original CV",       False),
    ("within_jd_similarity", "% change from baseline", "within-JD similarity",            False),
    ("rttr",                 "% change from baseline", "Lexical diversity – RTTR",   False),
    ("perplexity",           "% change from baseline", "Lexical diversity – PP",     False),
    ("mtld",                 "% change from baseline", "Lexical diversity – MTLD",   False),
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
    """Find the per-dataset corrected CSV for (prompt, model_key, dataset_id)."""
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


def compute_mtld(text: str, threshold: float = 0.72) -> float:
    tokens = re.findall(r"\w+", str(text).lower())
    if len(tokens) == 0:
        return np.nan

    def _mtld_pass(toks):
        factors = 0.0
        types = set()
        token_count = 0
        for t in toks:
            types.add(t)
            token_count += 1
            ttr = len(types) / token_count
            if ttr <= threshold:
                factors += 1.0
                types = set()
                token_count = 0
        if token_count > 0:
            ttr = len(types) / token_count
            factors += (1.0 - ttr) / (1.0 - threshold)
        return len(toks) / factors if factors > 0 else np.nan

    forward  = _mtld_pass(tokens)
    backward = _mtld_pass(tokens[::-1])
    if np.isnan(forward) or np.isnan(backward):
        return np.nan
    return (forward + backward) / 2.0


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

    cos_orig = np.full(len(KS), np.nan)
    cos_orig[0] = 1.0
    for i, k in enumerate(KS[1:], 1):
        ek = E(k)
        if ek is not None:
            cos_orig[i] = avg_over_unique(np.sum(e0 * ek, axis=1), resumes)

    within_jd = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        ek = E(k)
        if ek is not None:
            within_jd[i] = within_jd_sim(
                ek, df, sampled=USE_WITHIN_JD_PAIR_SAMPLING, max_pairs=MAX_PAIRS_PER_JD)

    cv_jd = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        ek = E(k)
        if ek is not None:
            cv_jd[i] = avg_over_unique(np.sum(ek * jd_emb, axis=1), resumes)

    rttr       = np.full(len(KS), np.nan)
    perplexity = np.full(len(KS), np.nan)
    mtld       = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        texts = df["Resume"].tolist() if k == 0 else (
            df[aug_map[k]].tolist() if k in aug_map else None)
        if texts is None:
            continue
        rttr[i]       = avg_over_unique(np.array([compute_rttr(t)       for t in texts]), resumes)
        perplexity[i] = avg_over_unique(np.array([compute_perplexity(t) for t in texts]), resumes)
        mtld[i]       = avg_over_unique(np.array([compute_mtld(t)       for t in texts]), resumes)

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
        "mtld":                 mtld,
        "top5_preservation":    _topk_preservation(5),
    }


# ── DATA PIPELINE ─────────────────────────────────────────────────────────────

def load_and_compute(get_embs, label=""):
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


# ── AGGREGATION CACHE ─────────────────────────────────────────────────────────

AGG_CACHE_PATH = os.path.join(OUT_DIR, "agg_cache_minicheck_corrected_v3b.npz")


def save_agg_cache(agg_by_model, agg_by_prompt, agg_by_model_iqr, agg_by_prompt_iqr, path):
    arrays = {}
    for mk, mdata in agg_by_model.items():
        for metric, d in mdata.items():
            for stat in ("med", "lo", "hi"):
                arrays[f"model|{mk}|{metric}|{stat}"] = d[stat]
    for prompt, pdata in agg_by_prompt.items():
        for metric, d in pdata.items():
            for stat in ("med", "lo", "hi"):
                arrays[f"prompt|{prompt}|{metric}|{stat}"] = d[stat]
    for mk, mdata in agg_by_model_iqr.items():
        for metric, d in mdata.items():
            for stat in ("med", "lo", "hi"):
                arrays[f"iqr_model|{mk}|{metric}|{stat}"] = d[stat]
    for prompt, pdata in agg_by_prompt_iqr.items():
        for metric, d in pdata.items():
            for stat in ("med", "lo", "hi"):
                arrays[f"iqr_prompt|{prompt}|{metric}|{stat}"] = d[stat]
    np.savez(path, **arrays)
    print(f"  Aggregation cache saved: {path}")


def load_agg_cache(path):
    data = np.load(path)
    agg_by_model, agg_by_prompt = {}, {}
    agg_by_model_iqr, agg_by_prompt_iqr = {}, {}
    for key in data.files:
        parts = key.split("|")
        prefix, group, metric, stat = parts[0], parts[1], parts[2], parts[3]
        if prefix == "model":
            agg_by_model.setdefault(group, {}).setdefault(metric, {})[stat] = data[key]
        elif prefix == "prompt":
            agg_by_prompt.setdefault(group, {}).setdefault(metric, {})[stat] = data[key]
        elif prefix == "iqr_model":
            agg_by_model_iqr.setdefault(group, {}).setdefault(metric, {})[stat] = data[key]
        elif prefix == "iqr_prompt":
            agg_by_prompt_iqr.setdefault(group, {}).setdefault(metric, {})[stat] = data[key]
    print(f"  Aggregation cache loaded: {path}")
    return agg_by_model, agg_by_prompt, agg_by_model_iqr, agg_by_prompt_iqr


# ── PLOT HELPERS ──────────────────────────────────────────────────────────────

def _draw_dots_errbar(ax, xs, med, lo, hi, color, label, marker="o"):
    yerr_lo = np.abs(med - lo)
    yerr_hi = np.abs(hi - med)
    ax.plot(xs, med, color=color, linewidth=0.7, zorder=2, alpha=0.6)
    ax.errorbar(
        xs, med,
        yerr=[yerr_lo, yerr_hi],
        fmt="none",
        ecolor=color, elinewidth=1.2, capsize=3, zorder=3,
    )
    ax.scatter(xs, med, marker=marker, color=color, label=label,
               s=60, zorder=4, linewidths=0.8)


def _style_ax(ax, ylabel, show_xlabel=False, panel_label=None):
    if show_xlabel:
        ax.set_xlabel("optimization step  $k$", fontsize=19)
    ax.set_ylabel(ylabel, fontsize=19)
    ax.set_xticks(XTICKS)
    ax.tick_params(labelsize=18, labelbottom=True)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if panel_label is not None:
        ax.text(-0.05, 1.08, panel_label, transform=ax.transAxes,
                fontsize=19, fontweight="bold", va="bottom", ha="left",
                clip_on=False)


def _add_shared_legend(fig, labels, colors, markers=None):
    if markers is None:
        markers = ["o"] * len(labels)
    handles = [
        plt.Line2D([0], [0], color=c, marker=m, linewidth=0, markersize=7, label=l)
        for c, m, l in zip(colors, markers, labels)
    ]
    handles.append(
        plt.Line2D([0], [0], color="gray", linewidth=1.2, linestyle="--", label="baseline")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=18,
        frameon=False,
        bbox_to_anchor=(0.5, 1.14),
    )


def plot_core_stats_panel(agg_entries, labels, colors, suptitle, out_path,
                          markers=None, row=None):
    """Draw a 1×3 (row=0 or row=1) or 2×3 (row=None) panel of core statistics."""
    if markers is None:
        markers = MARKERS[:len(labels)]

    configs = METRIC_CONFIGS if row is None else METRIC_CONFIGS[row * 3: row * 3 + 3]
    n_cols = 3
    n_rows = 1 if row is not None else 2
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(15, 4 if row is not None else 8),
                             sharex=False)
    axes_flat = np.array(axes).flatten()

    panel_labels = [f"{'abcdef'[i]})" for i in range(len(configs))]
    for ax, (metric_key, ylabel, subtitle, excl_k0), plabel in zip(axes_flat, configs, panel_labels):
        baseline_drawn = False
        for color, label, marker, d in zip(colors, labels, markers, agg_entries):
            med = d[metric_key]["med"]
            lo  = d[metric_key]["lo"]
            hi  = d[metric_key]["hi"]
            if np.isfinite(med[0]):
                ax.axhline(med[0], color="gray", linewidth=1.2, linestyle="--",
                           alpha=0.8, zorder=1)
                baseline_drawn = True
            _draw_dots_errbar(ax, XS[1:], med[1:], lo[1:], hi[1:], color, label, marker)
        ax.set_xlim(XS[1] - 0.5, XS[-1] + 0.5)
        _style_ax(ax, ylabel, show_xlabel=True, panel_label=plabel)

    fig.tight_layout()
    _add_shared_legend(fig, labels, colors, markers)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── PERCENTAGE-CHANGE PLOT ────────────────────────────────────────────────────

def _to_pct_change(d: dict) -> dict:
    out = {}
    for key in ("med", "lo", "hi"):
        arr  = np.array(d[key], dtype=float)
        base = arr[0]
        if np.isfinite(base) and base != 0.0:
            pct = (arr - base) / np.abs(base) * 100.0
        else:
            pct = np.full_like(arr, np.nan)
            pct[0] = 0.0
        out[key] = pct
    return out


def _convert_agg_to_pct(agg_entries: list) -> list:
    return [
        {metric: _to_pct_change(entry[metric]) for metric in METRIC_KEYS}
        for entry in agg_entries
    ]


def plot_pct_change_panel(agg_entries, labels, colors, suptitle, out_path,
                          markers=None, row=None):
    """Draw a 1×3 (row=0 or row=1) or 2×3 (row=None) panel of % change from baseline."""
    if markers is None:
        markers = MARKERS[:len(labels)]
    pct_entries = _convert_agg_to_pct(agg_entries)

    configs = METRIC_CONFIGS_PCT if row is None else METRIC_CONFIGS_PCT[row * 3: row * 3 + 3]
    n_cols = 3
    n_rows = 1 if row is not None else 2
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(15, 4 if row is not None else 8),
                             sharex=False)
    axes_flat = np.array(axes).flatten()

    panel_labels = [f"{'abcdef'[i]})" for i in range(len(configs))]
    for ax, (metric_key, ylabel, subtitle, excl_k0), plabel in zip(axes_flat, configs, panel_labels):
        for color, label, marker, d in zip(colors, labels, markers, pct_entries):
            med = d[metric_key]["med"]
            lo  = d[metric_key]["lo"]
            hi  = d[metric_key]["hi"]
            _draw_dots_errbar(ax, XS[1:], med[1:], lo[1:], hi[1:], color, label, marker)
        ax.axhline(0, color="gray", linewidth=1.2, linestyle="--", zorder=1)
        ax.set_xlim(XS[1] - 0.5, XS[-1] + 0.5)
        _style_ax(ax, ylabel, show_xlabel=True, panel_label=plabel)

    fig.tight_layout()
    _add_shared_legend(fig, labels, colors, markers)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── CSV EXPORT ────────────────────────────────────────────────────────────────

def save_core_metrics_csv(all_results, cv_type: str, out_path: str):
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
    rows = []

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


def plot_top5_standalone(agg_by_model, agg_by_prompt, out_path):
    """2×1 figure: top = top-5 preservation pooled by model, bottom = pooled by prompt."""
    fig, (ax_m, ax_p) = plt.subplots(2, 1, figsize=(5, 8), sharex=False)

    # top panel – by model
    baseline_drawn = False
    for color, spec, marker in zip(MODEL_COLORS[:len(MODEL_SPECS)], MODEL_SPECS, MARKERS):
        d   = agg_by_model[spec["key"]]["top5_preservation"]
        med, lo, hi = d["med"], d["lo"], d["hi"]
        if np.isfinite(med[0]) and not baseline_drawn:
            ax_m.axhline(med[0], color="gray", linewidth=1.2, linestyle="--", alpha=0.8, zorder=1)
            baseline_drawn = True
        _draw_dots_errbar(ax_m, XS[1:], med[1:], lo[1:], hi[1:], color, spec["label"], marker)
    ax_m.set_xlim(XS[1] - 0.5, XS[-1] + 0.5)
    _style_ax(ax_m, "top-5 preservation", show_xlabel=True, panel_label="a)")
    ax_m.legend(fontsize=14, frameon=False, loc='upper right')

    # bottom panel – by prompt
    baseline_drawn = False
    for color, prompt, marker in zip(COLORS[:len(PROMPT_TYPES)], PROMPT_TYPES, MARKERS):
        d   = agg_by_prompt[prompt]["top5_preservation"]
        med, lo, hi = d["med"], d["lo"], d["hi"]
        if np.isfinite(med[0]) and not baseline_drawn:
            ax_p.axhline(med[0], color="gray", linewidth=1.2, linestyle="--", alpha=0.8, zorder=1)
            baseline_drawn = True
        _draw_dots_errbar(ax_p, XS[1:], med[1:], lo[1:], hi[1:], color, LEGEND_LABELS[prompt], marker)
    ax_p.set_xlim(XS[1] - 0.5, XS[-1] + 0.5)
    _style_ax(ax_p, "top-5 preservation", show_xlabel=True, panel_label="b)")
    ax_p.legend(fontsize=14, frameon=False, loc='upper right')

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Try loading aggregation cache; recompute if absent ─────────────────
    if os.path.exists(AGG_CACHE_PATH):
        print(f"Loading aggregation cache from {AGG_CACHE_PATH} ...")
        agg_by_model, agg_by_prompt, agg_by_model_iqr, agg_by_prompt_iqr = \
            load_agg_cache(AGG_CACHE_PATH)
        all_results = None  # CSVs already saved on first run
    else:
        print("Loading embedding cache...")
        cache_path = f"global_embedding_cache_{EMB_MODEL_NAME.replace('/', '_')}_minicheck_corrected.npz"
        get_embs   = build_get_embs(cache_path)

        all_results = load_and_compute(get_embs=get_embs, label="minicheck_corrected")
        agg_by_model,     agg_by_prompt     = aggregate_pooled(all_results)
        agg_by_model_iqr, agg_by_prompt_iqr = aggregate_pooled_iqr(all_results)

        save_agg_cache(agg_by_model, agg_by_prompt,
                       agg_by_model_iqr, agg_by_prompt_iqr,
                       AGG_CACHE_PATH)

    # ── 2. Save CSVs (only when raw results are available) ────────────────────
    if all_results is not None:
        print("\n=== Saving CSVs ===")
        save_core_metrics_csv(
            all_results, cv_type="minicheck_corrected",
            out_path=os.path.join(OUT_DIR, "data_core_metrics_minicheck_corrected.csv"),
        )
        save_aggregated_csv(
            all_results, cv_type="minicheck_corrected",
            out_path=os.path.join(OUT_DIR, "agg_core_metrics_minicheck_corrected.csv"),
        )

    # ── 3. Save figures (p2.5–97.5 band) ─────────────────────────────────────
    print("\n=== Saving figures (95-CI band) ===")

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_model[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig1_core_stats_by_model_corrected_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_prompt[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig2_core_stats_by_prompt_corrected_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_model[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig3_pct_change_by_model_corrected_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_prompt[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig4_pct_change_by_prompt_corrected_{_suffix}.pdf"),
            row=_row,
        )

    # Top-5 standalone (1×2: by model | by prompt)
    plot_top5_standalone(
        agg_by_model, agg_by_prompt,
        out_path=os.path.join(OUT_DIR, "fig_top5_preservation_corrected.pdf"),
    )

    # ── 4. IQR-band variants (25th–75th percentile) ───────────────────────────
    print("\n=== Saving IQR-band figures ===")

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_model_iqr[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig1_iqr_core_stats_by_model_corrected_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_prompt_iqr[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig2_iqr_core_stats_by_prompt_corrected_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_model_iqr[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig3_iqr_pct_change_by_model_corrected_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_prompt_iqr[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig4_iqr_pct_change_by_prompt_corrected_{_suffix}.pdf"),
            row=_row,
        )

    # Top-5 standalone IQR variant
    plot_top5_standalone(
        agg_by_model_iqr, agg_by_prompt_iqr,
        out_path=os.path.join(OUT_DIR, "fig_top5_iqr_preservation_corrected.pdf"),
    )

    print(f"\nDone. Figures and CSVs saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
