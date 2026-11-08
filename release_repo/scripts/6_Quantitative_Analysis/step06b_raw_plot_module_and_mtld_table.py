"""
step06b: shared metric/plot module and the MTLD table
=====================================================
Phase 6, Quantitative Analysis.   Paper items: MTLD (Fig. 3 and the tests in step10); it is also
the module that step09 imports to read the raw results and draw Figs. 3-6.

What it does
    Version of step06a with the x-axis 1..10 and extra functions. Used in two ways:
      * imported by step09, which calls load_agg_from_csv() and the constants defined here
        (MODEL_SPECS, METRIC_CONFIGS, colours, CSV_SOURCE, ...);
      * run as a script, it first writes the MTLD table, then reloads the metrics of step06a
        from CSV and draws the raw-resume figures.
    MTLD (measure of textual lexical diversity, threshold 0.72) is computed on the original
    resumes (k = 0) and on every rewrite, averaged over unique resumes per (model, prompt, sample, k).

Inputs  (relative to the repository root)
    augmented_cvs_aggregated/{prompt}/{model_key}/cv_iter_10.csv        written by step02 + step02b
    global_embedding_cache_BAAI_bge-m3_aggr_v2.npz                       written by step05a
    plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv      written by step06a

Outputs
    plots_output_new_data_aggr_v2/data_mtld_raw_v2.csv    MTLD per (model, prompt, sample, k);
                                                          read by step09 and step10
    plots_output_new_data_aggr_v3/                        raw-resume figures (fig*_v3*.pdf)

Environment
    venv "main". CPU only.

Usage  (from the repository root, after step06a)
    python3 scripts/6_Quantitative_Analysis/step06b_raw_plot_module_and_mtld_table.py

Notes
    Run it as a script once so that data_mtld_raw_v2.csv exists before step09 and step10.
    Importing the module creates an empty folder plots_output_new_data_aggr_v3/.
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
# matplotlib.rcParams["font.family"] = "Arial"

_LLM_META_RE = re.compile(
    r"^(as you can see|i('ve| have) (also |re)?(removed|reorganized|rewritten|updated|highlighted|added|changed|modified|tailored|adjusted)|"
    r"note that|please note|in this (revised|updated|rewritten)|i hope this|feel free to|"
    r"let me know|this (revised|updated|rewritten|version)|the (above|following) (cv|resume))",
    re.IGNORECASE,
)

# ── OUTPUT DIRECTORY ──────────────────────────────────────────────────────────
OUT_DIR = "plots_output_new_data_aggr_v3"
os.makedirs(OUT_DIR, exist_ok=True)

# ── SHARED CONFIG ─────────────────────────────────────────────────────────────
EMB_MODEL_NAME = "BAAI/bge-m3"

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
XTICKS = np.arange(1, K_MAX + 1)  # x-tick labels 1..10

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
    ("cv_jd_similarity",     "resume\u2013job similarity",    "CV\u2013JD similarity",           False),
    ("cos_to_original",      "sim. to original resume",       "Similarity to original CV",       False),
    ("within_jd_similarity", "within-job pool similarity",    "Within-JD similarity",            False),
    ("rttr",                 "RTTR",                          "Lexical diversity \u2013 RTTR",   False),
    ("perplexity",           "Unigram Perplexity",            "Lexical diversity \u2013 PP",     False),
    ("mtld",                 "MTLD",                          "Lexical diversity \u2013 MTLD",   False),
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


def resolve_iter10_path(prompt: str, base_dirs, model_key: str) -> str:
    """Find the single aggregated cv_iter_10.csv for (prompt, model_key).
    Structure: {base_dir}/{prompt}/{model_key}/cv_iter_10.csv
    The file contains all dataset_ids as rows in a 'dataset_id' column.
    """
    for bd in base_dirs:
        p = os.path.join(bd, prompt, model_key, "cv_iter_10.csv")
        if os.path.exists(p):
            return p
    mk = str(model_key).lower()
    for bd in base_dirs:
        for p in glob.glob(os.path.join(bd, "**", "cv_iter_10.csv"), recursive=True):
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
    mtld       = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        texts = df["Resume"].tolist() if k == 0 else (
            df[aug_map[k]].tolist() if k in aug_map else None)
        if texts is None:
            continue
        rttr[i]       = avg_over_unique(np.array([compute_rttr(t)       for t in texts]), resumes)
        perplexity[i] = avg_over_unique(np.array([compute_perplexity(t) for t in texts]), resumes)
        mtld[i]       = avg_over_unique(np.array([compute_mtld(t)       for t in texts]), resumes)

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
        "mtld":                 mtld,
        "top5_preservation":    _topk_preservation(5),
    }


# ── DATA PIPELINE FOR CORE-STATS PLOTS ───────────────────────────────────────

def load_and_compute(base_dirs, get_embs, label=""):
    """Load aggregated CSVs (one per prompt×model), compute metrics per dataset_id."""
    print(f"\n=== Loading data [{label}] ===")
    all_results = {}
    for spec in MODEL_SPECS:
        mk, fz = spec["key"], spec["fuzzy"]
        all_results[mk] = {p: {} for p in PROMPT_TYPES}
        skipped = []
        for prompt in PROMPT_TYPES:
            path = resolve_iter10_path(prompt, base_dirs, mk)
            if not path:
                for d in DATASET_IDS:
                    skipped.append((prompt, d, "no CSV"))
                continue

            try:
                df_full = pd.read_csv(path)
                df_full = ensure_text_cols(df_full)
                aug_map = detect_augmented_columns(df_full, mk, fz, K=K_MAX)
                if STRICT_REQUIRE_ALL_K and len(aug_map) < K_MAX:
                    missing_ks = sorted(set(range(1, K_MAX + 1)) - set(aug_map.keys()))
                    print(f"    SKIP  {mk}|{prompt}: missing k cols {missing_ks}")
                    for d in DATASET_IDS:
                        skipped.append((prompt, d, "missing k"))
                    continue
                for col in aug_map.values():
                    df_full[col] = df_full[col].fillna("").astype(str).map(remove_llm_comments)
                df_full["Resume"] = df_full["Resume"].map(remove_llm_comments)
            except Exception as e:
                print(f"    ERROR loading {path}: {e}")
                for d in DATASET_IDS:
                    skipped.append((prompt, d, "load error"))
                continue

            for d in DATASET_IDS:
                if "dataset_id" in df_full.columns:
                    df = df_full[df_full["dataset_id"] == d].reset_index(drop=True)
                    if len(df) == 0:
                        skipped.append((prompt, d, "dataset_id not found")); continue
                else:
                    df = df_full  # no dataset_id column: treat whole file as one dataset
                all_results[mk][prompt][d] = compute_metrics(df, aug_map, get_embs)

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
    """Single legend row at the top of the figure, no box, with a Baseline entry."""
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
    """Draw a 1×3 or 2×3 panel of core statistics metrics.

    If row is 0 or 1, only that row's metrics are plotted (1×3 figure).
    If row is None, all 6 metrics are plotted (2×3 figure).
    """
    if markers is None:
        markers = MARKERS[:len(labels)]

    configs = METRIC_CONFIGS
    if row is not None:
        configs = METRIC_CONFIGS[row * 3 : row * 3 + 3]

    n_cols = 3
    n_rows = 1 if row is not None else 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 if row is not None else 8),
                             sharex=False)
    axes_flat = np.array(axes).flatten()

    panel_labels = [f"{'abcdef'[i]})" for i in range(len(configs))]
    for ax, (metric_key, ylabel, subtitle, excl_k0), plabel in zip(axes_flat, configs, panel_labels):
        baseline_drawn = False
        for color, label, marker, d in zip(colors, labels, markers, agg_entries):
            med = d[metric_key]["med"]
            lo  = d[metric_key]["lo"]
            hi  = d[metric_key]["hi"]
            if np.isfinite(med[0]) and not baseline_drawn:
                ax.axhline(med[0], color="gray", linewidth=1.2, linestyle="--",
                           alpha=0.8, zorder=1)
                baseline_drawn = True
            elif np.isfinite(med[0]):
                ax.axhline(med[0], color="gray", linewidth=1.2, linestyle="--",
                           alpha=0.8, zorder=1)
            _draw_dots_errbar(ax, XS[1:], med[1:], lo[1:], hi[1:], color, label, marker)
        ax.set_xlim(XS[1] - 0.5, XS[-1] + 0.5)
        _style_ax(ax, ylabel, show_xlabel=True, panel_label=plabel)

    fig.tight_layout()
    _add_shared_legend(fig, labels, colors, markers)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── PERCENTAGE-CHANGE HELPERS AND PLOT ───────────────────────────────────────

# Panel-level y-labels for the % change figures (all share the same unit).
METRIC_CONFIGS_PCT = [
    # (metric_key,            ylabel,                   panel_title,                       exclude_k0)
    ("cv_jd_similarity",     "% change from baseline", "CV\u2013JD similarity",           False),
    ("cos_to_original",      "% change from baseline", "similarity to original CV",       False),
    ("within_jd_similarity", "% change from baseline", "within-JD similarity",            False),
    ("rttr",                 "% change from baseline", "Lexical diversity \u2013 RTTR",   False),
    ("perplexity",           "% change from baseline", "Lexical diversity \u2013 PP",     False),
    ("mtld",                 "% change from baseline", "Lexical diversity \u2013 MTLD",   False),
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


def plot_pct_change_panel(agg_entries, labels, colors, suptitle, out_path,
                          markers=None, row=None):
    """
    Draw a 1×3 or 2×3 panel showing % change from baseline.
    If row is 0 or 1, only that row's metrics are plotted (1×3 figure).
    """
    if markers is None:
        markers = MARKERS[:len(labels)]
    pct_entries = _convert_agg_to_pct(agg_entries)

    configs = METRIC_CONFIGS_PCT
    if row is not None:
        configs = METRIC_CONFIGS_PCT[row * 3 : row * 3 + 3]

    n_cols = 3
    n_rows = 1 if row is not None else 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 if row is not None else 8),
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



# ── AGGREGATION CACHE ────────────────────────────────────────────────────────

AGG_CACHE_PATH = os.path.join(OUT_DIR, "agg_cache_v3.npz")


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


# ── CSV LOADER ────────────────────────────────────────────────────────────────

CSV_SOURCE      = "plots_output_new_data_aggr_v2/data_core_metrics_aggr_raw_v2.csv"
MTLD_CSV_SOURCE = "plots_output_new_data_aggr_v2/data_mtld_raw_v2.csv"
RAW_CV_BASE_DIRS = ["augmented_cvs_aggregated"]


def load_agg_from_csv(path: str):
    """
    Read the per-(model, prompt, dataset_id, k) CSV and recompute both the
    95%-CI aggregation (2.5th–97.5th) and IQR aggregation (25th–75th),
    pooled by model and by prompt.

    Returns: agg_by_model, agg_by_prompt, agg_by_model_iqr, agg_by_prompt_iqr
    Each is a dict  group_key -> metric -> {"med": array, "lo": array, "hi": array}
    where the arrays have length len(KS) (k = 0..K_MAX).
    """
    df = pd.read_csv(path)
    print(f"  Loaded {len(df):,} rows from {path}")

    if os.path.exists(MTLD_CSV_SOURCE):
        df_mtld = pd.read_csv(MTLD_CSV_SOURCE)
        df = df.merge(
            df_mtld[["model_key", "prompt", "dataset_id", "k", "mtld"]],
            on=["model_key", "prompt", "dataset_id", "k"],
            how="left",
        )
        print(f"  Merged MTLD from {MTLD_CSV_SOURCE}")
    else:
        df["mtld"] = np.nan
        print(f"  WARNING: {MTLD_CSV_SOURCE} not found — MTLD will be NaN. "
              f"Run generate_mtld_csv() to compute it.")

    def _agg(sub, pct_lo, pct_hi):
        result = {}
        for metric in METRIC_KEYS:
            if metric not in sub.columns:
                nan = np.full(len(KS), np.nan)
                result[metric] = {"med": nan, "lo": nan, "hi": nan}
                continue
            stacked = np.stack([
                sub[sub["k"] == k][metric].values
                for k in KS
            ], axis=1)          # shape (n_samples, len(KS))
            med = np.nanpercentile(stacked, 50.0, axis=0)
            lo  = np.nanpercentile(stacked, pct_lo, axis=0)
            hi  = np.nanpercentile(stacked, pct_hi, axis=0)
            result[metric] = {"med": med, "lo": lo, "hi": hi}
        return result

    agg_by_model,     agg_by_prompt     = {}, {}
    agg_by_model_iqr, agg_by_prompt_iqr = {}, {}

    for spec in MODEL_SPECS:
        mk  = spec["key"]
        sub = df[df["model_key"] == mk]
        agg_by_model[mk]     = _agg(sub, 2.5,  97.5)
        agg_by_model_iqr[mk] = _agg(sub, 25.0, 75.0)

    for prompt in PROMPT_TYPES:
        sub = df[df["prompt"] == prompt]
        agg_by_prompt[prompt]     = _agg(sub, 2.5,  97.5)
        agg_by_prompt_iqr[prompt] = _agg(sub, 25.0, 75.0)

    return agg_by_model, agg_by_prompt, agg_by_model_iqr, agg_by_prompt_iqr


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
    ax_p.legend(fontsize=14, frameon=False , loc='upper right')

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")



def generate_mtld_csv(out_path: str = MTLD_CSV_SOURCE):
    """Compute MTLD from raw augmented CV files and save to out_path."""
    print(f"\n=== Generating MTLD CSV -> {out_path} ===")
    rows = []
    for spec in MODEL_SPECS:
        mk, fz = spec["key"], spec["fuzzy"]
        for prompt in PROMPT_TYPES:
            path = resolve_iter10_path(prompt, RAW_CV_BASE_DIRS, mk)
            if not path:
                print(f"    SKIP {mk}|{prompt}: CSV not found")
                continue
            try:
                df_full = pd.read_csv(path)
                df_full = ensure_text_cols(df_full)
                aug_map = detect_augmented_columns(df_full, mk, fz, K=K_MAX)
                if STRICT_REQUIRE_ALL_K and len(aug_map) < K_MAX:
                    print(f"    SKIP {mk}|{prompt}: missing k cols")
                    continue
                for col in aug_map.values():
                    df_full[col] = df_full[col].fillna("").astype(str).map(remove_llm_comments)
                df_full["Resume"] = df_full["Resume"].map(remove_llm_comments)
            except Exception as e:
                print(f"    ERROR loading {path}: {e}")
                continue

            for d in DATASET_IDS:
                if "dataset_id" in df_full.columns:
                    df = df_full[df_full["dataset_id"] == d].reset_index(drop=True)
                    if len(df) == 0:
                        continue
                else:
                    df = df_full

                resumes = df["Resume"].values
                for i, k in enumerate(KS):
                    texts = df["Resume"].tolist() if k == 0 else (
                        df[aug_map[k]].tolist() if k in aug_map else None)
                    if texts is None:
                        mtld_val = np.nan
                    else:
                        mtld_val = float(avg_over_unique(
                            np.array([compute_mtld(t) for t in texts]), resumes))
                    rows.append(dict(
                        model=spec["label"],
                        model_key=mk,
                        prompt=prompt,
                        prompt_label=LEGEND_LABELS[prompt],
                        dataset_id=d,
                        k=k,
                        mtld=mtld_val,
                    ))

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(df_out):,} rows)")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    # ── 0. Generate MTLD CSV if not already present ───────────────────────────
    if not os.path.exists(MTLD_CSV_SOURCE):
        generate_mtld_csv()

    # ── 1. Load aggregated results from CSV ──────────────────────────────────
    print(f"Loading data from {CSV_SOURCE} ...")
    agg_by_model_raw, agg_by_prompt_raw, agg_by_model_raw_iqr, agg_by_prompt_raw_iqr = \
        load_agg_from_csv(CSV_SOURCE)

    # ── 3. Filtered CVs: compute metrics ──────────────────────────────────────
    # all_results_filt = load_and_compute(
    #     base_dirs=["augmented_cvs_entailed_top10_max"],
    #     get_embs=get_embs_filtered,
    #     label="filtered",
    # )
    # agg_by_model_filt, agg_by_prompt_filt = aggregate_pooled(all_results_filt)
    # agg_by_model_filt_iqr, agg_by_prompt_filt_iqr = aggregate_pooled_iqr(all_results_filt)

    # # ── 4. Contradiction rates ─────────────────────────────────────────────────
    # contra_data = load_contradiction_data()
    # agg_contra_model, agg_contra_prompt = aggregate_contradiction(contra_data)
    # agg_contra_model_iqr, agg_contra_prompt_iqr = aggregate_contradiction_iqr(contra_data)


    # ── 6. Save plots ──────────────────────────────────────────────────────────
    print("\n=== Saving figures ===")

    # Fig 1a/1b – core stats, raw CVs, pooled by model (row 1 and row 2)
    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_model_raw[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig2_core_stats_by_model_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    # Fig 2a/2b – core stats, raw CVs, pooled by prompt (row 1 and row 2)
    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_prompt_raw[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig3_core_stats_by_prompt_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    # # Fig 3 – contradiction rate, pooled by model
    # plot_contradiction_by_model(
    #     agg_by_model=agg_contra_model,
    #     out_path=os.path.join(OUT_DIR, "fig4_contradiction_rate_by_model.pdf"),
    # )

    # # Fig 4 – contradiction rate, pooled by prompt
    # plot_contradiction_by_prompt(
    #     agg_by_prompt=agg_contra_prompt,
    #     out_path=os.path.join(OUT_DIR, "fig5_contradiction_rate_by_prompt.pdf"),
    # )

    # Fig 5 – core stats, filtered CVs, pooled by model
    # plot_core_stats_panel(
    #     agg_entries=[agg_by_model_filt[spec["key"]] for spec in MODEL_SPECS],
    #     labels=[spec["label"] for spec in MODEL_SPECS],
    #     colors=MODEL_COLORS[:len(MODEL_SPECS)],
    #     suptitle=(
    #         "Core statistics – factuality-filtered CVs, pooled by model\n"
    #         "median  |  band = 2.5th\u201397.5th percentile  (pooled over prompts \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig6_core_stats_by_model_filtered.pdf"),
    # )

    # # Fig 6 – core stats, filtered CVs, pooled by prompt
    # plot_core_stats_panel(
    #     agg_entries=[agg_by_prompt_filt[p] for p in PROMPT_TYPES],
    #     labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
    #     colors=COLORS[:len(PROMPT_TYPES)],
    #     suptitle=(
    #         "Core statistics – factuality-filtered CVs, pooled by prompt\n"
    #         "median  |  band = 2.5th\u201397.5th percentile  (pooled over models \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig7_core_stats_by_prompt_filtered.pdf"),
    # )

    # Fig 7a/7b – pct change, raw CVs, pooled by model (row 1 and row 2)
    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_model_raw[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig7_pct_change_by_model_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    # Fig 8a/8b – pct change, raw CVs, pooled by prompt (row 1 and row 2)
    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_prompt_raw[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig8_pct_change_by_prompt_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    # Fig 9 – % change from baseline, filtered CVs, pooled by model
    # plot_pct_change_panel(
    #     agg_entries=[agg_by_model_filt[spec["key"]] for spec in MODEL_SPECS],
    #     labels=[spec["label"] for spec in MODEL_SPECS],
    #     colors=MODEL_COLORS[:len(MODEL_SPECS)],
    #     suptitle=(
    #         "% change from baseline – factuality-filtered CVs, pooled by model\n"
    #         "median  |  band = 2.5th\u201397.5th percentile  (pooled over prompts \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig9_pct_change_by_model_filtered.pdf"),
    # )

    # # Fig 10 – % change from baseline, filtered CVs, pooled by prompt
    # plot_pct_change_panel(
    #     agg_entries=[agg_by_prompt_filt[p] for p in PROMPT_TYPES],
    #     labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
    #     colors=COLORS[:len(PROMPT_TYPES)],
    #     suptitle=(
    #         "% change from baseline – factuality-filtered CVs, pooled by prompt\n"
    #         "median  |  band = 2.5th\u201397.5th percentile  (pooled over models \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig10_pct_change_by_prompt_filtered.pdf"),
    # )

    # Top-5 standalone (1×2: by model | by prompt)
    plot_top5_standalone(
        agg_by_model_raw, agg_by_prompt_raw,
        out_path=os.path.join(OUT_DIR, "fig_top5_preservation_raw_v3.pdf"),
    )

    # ── IQR variants (band = 25th–75th percentile) ────────────────────────────
    print("\n=== Saving IQR-band figures ===")

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_model_raw_iqr[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig2_iqr_core_stats_by_model_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_core_stats_panel(
            agg_entries=[agg_by_prompt_raw_iqr[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig3_iqr_core_stats_by_prompt_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    # plot_contradiction_by_model(
    #     agg_by_model=agg_contra_model_iqr,
    #     out_path=os.path.join(OUT_DIR, "fig4_iqr_contradiction_rate_by_model.pdf"),
    # )

    # plot_contradiction_by_prompt(
    #     agg_by_prompt=agg_contra_prompt_iqr,
    #     out_path=os.path.join(OUT_DIR, "fig5_iqr_contradiction_rate_by_prompt.pdf"),
    # )

    # plot_core_stats_panel(
    #     agg_entries=[agg_by_model_filt_iqr[spec["key"]] for spec in MODEL_SPECS],
    #     labels=[spec["label"] for spec in MODEL_SPECS],
    #     colors=MODEL_COLORS[:len(MODEL_SPECS)],
    #     suptitle=(
    #         "Core statistics – factuality-filtered CVs, pooled by model\n"
    #         "median  |  band = 25th\u201375th percentile  (pooled over prompts \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig6_iqr_core_stats_by_model_filtered.pdf"),
    # )

    # plot_core_stats_panel(
    #     agg_entries=[agg_by_prompt_filt_iqr[p] for p in PROMPT_TYPES],
    #     labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
    #     colors=COLORS[:len(PROMPT_TYPES)],
    #     suptitle=(
    #         "Core statistics – factuality-filtered CVs, pooled by prompt\n"
    #         "median  |  band = 25th\u201375th percentile  (pooled over models \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig7_iqr_core_stats_by_prompt_filtered.pdf"),
    # )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_model_raw_iqr[spec["key"]] for spec in MODEL_SPECS],
            labels=[spec["label"] for spec in MODEL_SPECS],
            colors=MODEL_COLORS[:len(MODEL_SPECS)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig7_iqr_pct_change_by_model_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    for _row, _suffix in [(0, "row1"), (1, "row2")]:
        plot_pct_change_panel(
            agg_entries=[agg_by_prompt_raw_iqr[p] for p in PROMPT_TYPES],
            labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
            colors=COLORS[:len(PROMPT_TYPES)],
            suptitle="",
            out_path=os.path.join(OUT_DIR, f"fig8_iqr_pct_change_by_prompt_aggr_raw_v3_{_suffix}.pdf"),
            row=_row,
        )

    # Top-5 standalone IQR variant
    plot_top5_standalone(
        agg_by_model_raw_iqr, agg_by_prompt_raw_iqr,
        out_path=os.path.join(OUT_DIR, "fig_top5_iqr_preservation_raw_v3.pdf"),
    )

    # plot_pct_change_panel(
    #     agg_entries=[agg_by_model_filt_iqr[spec["key"]] for spec in MODEL_SPECS],
    #     labels=[spec["label"] for spec in MODEL_SPECS],
    #     colors=MODEL_COLORS[:len(MODEL_SPECS)],
    #     suptitle=(
    #         "% change from baseline – factuality-filtered CVs, pooled by model\n"
    #         "median  |  band = 25th\u201375th percentile  (pooled over prompts \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig9_iqr_pct_change_by_model_filtered.pdf"),
    # )

    # plot_pct_change_panel(
    #     agg_entries=[agg_by_prompt_filt_iqr[p] for p in PROMPT_TYPES],
    #     labels=[LEGEND_LABELS[p] for p in PROMPT_TYPES],
    #     colors=COLORS[:len(PROMPT_TYPES)],
    #     suptitle=(
    #         "% change from baseline – factuality-filtered CVs, pooled by prompt\n"
    #         "median  |  band = 25th\u201375th percentile  (pooled over models \u00d7 datasets)"
    #     ),
    #     out_path=os.path.join(OUT_DIR, "fig10_iqr_pct_change_by_prompt_filtered.pdf"),
    # )

    print(f"\nDone. Figures and tables saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
