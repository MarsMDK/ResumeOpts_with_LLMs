"""
step08: unsupported-rate trajectories
=====================================
Phase 6, Quantitative Analysis.   Paper items: the unsupported rate reported in the Results and
SI Fig. 1, including the 0.4 / 0.5 / 0.6 threshold comparison (assigned from the file's
lineage and docstring; the figure was not regenerated and compared when the repository was prepared).

What it does
    Reads the per-resume counts written by step03 and plots how the share of unsupported units
    evolves over the rewriting steps k = 1..10:
        unsupported_rate = n_dropped_units / n_original_units   at each (resume, k)
    The three thresholds tau = 0.4, 0.5, 0.6 are overlaid. For each sample the rate at each k is
    taken as the mean over resumes (or, in the median-based version, the median). These per-sample
    values are pooled as the median with a 2.5-97.5 percentile band and an IQR band, by LLM (over
    prompts x samples) and by prompt (over LLMs x samples).

Inputs  (relative to the repository root)
    minicheck_factuality_{0p4,0p5,0p6}/{model_key}/{prompt}/factuality_d{dd}.csv     written by step03
        columns: row_idx, k, n_original_units, n_kept_units, n_dropped_units,
                 unsupported_rate, mean_support_prob, min_support_prob

Outputs  (in plots_output_unsupported_rate/)
    unsupported_rate_data.csv, unsupported_rate_agg.csv                  mean-based tables
    unsupported_rate_median_data.csv, unsupported_rate_median_agg.csv    median-based tables
    fig_*unsupported*.pdf and med_fig_*unsupported*.pdf: by model, by prompt, combined,
    side-by-side at tau = 0.5, and threshold overlays

Environment
    venv "main". CPU only.

Usage  (from the repository root, after step03)
    python3 scripts/6_Quantitative_Analysis/step08_unsupported_rate_and_supp_fig1.py
"""

import os
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── CONFIG ────────────────────────────────────────────────────────────────────

OUT_DIR = "plots_output_unsupported_rate"
os.makedirs(OUT_DIR, exist_ok=True)

SUPPORT_THRESHOLDS = [0.4, 0.5, 0.6]

MODEL_SPECS = [
    dict(key="Llama3-8B",   label="Llama 3 8B"),
    dict(key="Mistral-7B",  label="Mistral 7B"),
    dict(key="Qwen-2.5-7B", label="Qwen 2.5 7B"),
]
PROMPT_TYPES = ["instruction_based", "role_based", "structured_format", "cot_reasoning"]
LEGEND_LABELS = {
    "instruction_based": "Instruction",
    "role_based":        "Role",
    "structured_format": "Structured",
    "cot_reasoning":     "CoT",
}
DATASET_IDS = list(range(1, 11))
K_MAX  = 10
KS     = list(range(1, K_MAX + 1))   # unsupported_rate is only defined for k≥1
XS     = np.array(KS)
XTICKS = np.array([1, 5, 10])

# One colour per model / per prompt
MODEL_COLORS  = ["#9467bd", "#8c564b", "#e377c2"]
PROMPT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# One line style per threshold
THR_STYLES = {0.4: "--", 0.5: "-", 0.6: ":"}
THR_LABELS = {0.4: r"$\tau=0.4$", 0.5: r"$\tau=0.5$", 0.6: r"$\tau=0.6$"}


# ── DATA LOADER ───────────────────────────────────────────────────────────────

def load_unsupported_rate(threshold: float) -> dict:
    """
    Returns all_ur[model_key][prompt][dataset_id] = np.ndarray(shape=(K_MAX,))
    containing the mean unsupported_rate over rows at each k, or NaN if missing.
    """
    ts = str(threshold).replace(".", "p")
    base = f"minicheck_factuality_{ts}"

    all_ur = {spec["key"]: {p: {} for p in PROMPT_TYPES} for spec in MODEL_SPECS}

    for spec in MODEL_SPECS:
        mk = spec["key"]
        for prompt in PROMPT_TYPES:
            for d in DATASET_IDS:
                path = os.path.join(base, mk, prompt, f"factuality_d{d:02d}.csv")
                if not os.path.exists(path):
                    # try glob fallback
                    hits = glob.glob(
                        os.path.join(base, "**", f"factuality_d{d:02d}.csv"),
                        recursive=True,
                    )
                    hits = [h for h in hits if mk.lower() in h.lower()
                            and prompt.lower() in h.lower()]
                    path = hits[0] if hits else ""

                if not path:
                    continue

                try:
                    df = pd.read_csv(path)
                    if "k" not in df.columns or "unsupported_rate" not in df.columns:
                        continue
                    # mean unsupported_rate per k across all rows in this dataset
                    per_k = (
                        df.groupby("k")["unsupported_rate"]
                        .mean()
                        .reindex(KS)
                    )
                    all_ur[mk][prompt][d] = per_k.values.astype(float)
                except Exception as e:
                    print(f"  WARN {mk}|{prompt}|d{d:02d}|thr={threshold}: {e}")

    return all_ur


def load_unsupported_rate_median(threshold: float) -> dict:
    """
    Same as load_unsupported_rate but uses median instead of mean per k.
    Returns all_ur[model_key][prompt][dataset_id] = np.ndarray(shape=(K_MAX,))
    containing the median unsupported_rate over rows at each k.
    """
    ts = str(threshold).replace(".", "p")
    base = f"minicheck_factuality_{ts}"

    all_ur = {spec["key"]: {p: {} for p in PROMPT_TYPES} for spec in MODEL_SPECS}

    for spec in MODEL_SPECS:
        mk = spec["key"]
        for prompt in PROMPT_TYPES:
            for d in DATASET_IDS:
                path = os.path.join(base, mk, prompt, f"factuality_d{d:02d}.csv")
                if not os.path.exists(path):
                    hits = glob.glob(
                        os.path.join(base, "**", f"factuality_d{d:02d}.csv"),
                        recursive=True,
                    )
                    hits = [h for h in hits if mk.lower() in h.lower()
                            and prompt.lower() in h.lower()]
                    path = hits[0] if hits else ""

                if not path:
                    continue

                try:
                    df = pd.read_csv(path)
                    if "k" not in df.columns or "unsupported_rate" not in df.columns:
                        continue
                    # median unsupported_rate per k across all rows in this dataset
                    per_k = (
                        df.groupby("k")["unsupported_rate"]
                        .median()
                        .reindex(KS)
                    )
                    all_ur[mk][prompt][d] = per_k.values.astype(float)
                except Exception as e:
                    print(f"  WARN {mk}|{prompt}|d{d:02d}|thr={threshold}: {e}")

    return all_ur


# ── POOLING ───────────────────────────────────────────────────────────────────

def _pool(vecs, lo_pct=2.5, hi_pct=97.5):
    if not vecs:
        nan = np.full(len(KS), np.nan)
        return nan, nan, nan
    stack = np.stack(vecs, axis=0)
    return (
        np.nanpercentile(stack, 50.0,    axis=0),
        np.nanpercentile(stack, lo_pct,  axis=0),
        np.nanpercentile(stack, hi_pct,  axis=0),
    )


def aggregate_by_model(all_ur):
    """Pool over prompts × datasets → {model_key: (med, lo, hi)}"""
    out = {}
    for spec in MODEL_SPECS:
        mk = spec["key"]
        vecs = [
            all_ur[mk][p][d]
            for p in PROMPT_TYPES
            for d in all_ur[mk][p]
        ]
        out[mk] = _pool(vecs)
    return out


def aggregate_by_prompt(all_ur):
    """Pool over models × datasets → {prompt: (med, lo, hi)}"""
    out = {}
    for prompt in PROMPT_TYPES:
        vecs = [
            all_ur[spec["key"]][prompt][d]
            for spec in MODEL_SPECS
            for d in all_ur[spec["key"]][prompt]
        ]
        out[prompt] = _pool(vecs)
    return out


def aggregate_by_model_iqr(all_ur):
    out = {}
    for spec in MODEL_SPECS:
        mk = spec["key"]
        vecs = [
            all_ur[mk][p][d]
            for p in PROMPT_TYPES
            for d in all_ur[mk][p]
        ]
        out[mk] = _pool(vecs, lo_pct=25.0, hi_pct=75.0)
    return out


def aggregate_by_prompt_iqr(all_ur):
    out = {}
    for prompt in PROMPT_TYPES:
        vecs = [
            all_ur[spec["key"]][prompt][d]
            for spec in MODEL_SPECS
            for d in all_ur[spec["key"]][prompt]
        ]
        out[prompt] = _pool(vecs, lo_pct=25.0, hi_pct=75.0)
    return out


# ── PLOT HELPERS ──────────────────────────────────────────────────────────────

def _draw_band(ax, xs, med, lo, hi, color, label, linestyle="-"):
    ax.plot(xs, med, marker="o", color=color, label=label,
            linewidth=1.8, markersize=5, linestyle=linestyle, zorder=3)
    m = np.isfinite(lo) & np.isfinite(hi)
    if m.any():
        ax.fill_between(xs[m], lo[m], hi[m], alpha=0.12, color=color, zorder=2)


def _style_ax(ax, show_xlabel=False):
    if show_xlabel:
        ax.set_xlabel("Augmentation step  $k$", fontsize=20)
    ax.set_ylabel("Unsupported rate", fontsize=20)
    ax.set_xticks(XTICKS)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ── SINGLE-PANEL TRAJECTORY PLOT ─────────────────────────────────────────────

def plot_unsupported_trajectories(
    agg_per_thr: dict,   # {thr: {group_key: (med, lo, hi)}}
    group_specs: list,   # list of dict(key, label)
    colors: list,
    suptitle: str,
    out_path: str,
):
    """
    One panel per threshold (3 columns), one line per group (model or prompt).
    Shares y-axis across panels so thresholds are directly comparable.
    Legend placed outside the figure, centred below all panels.
    """
    n_thr = len(SUPPORT_THRESHOLDS)
    fig, axes = plt.subplots(1, n_thr, figsize=(5 * n_thr, 5), sharey=True)

    for ax, thr in zip(axes, SUPPORT_THRESHOLDS):
        agg = agg_per_thr[thr]
        for color, spec in zip(colors, group_specs):
            med, lo, hi = agg[spec["key"]]
            _draw_band(ax, XS, med, lo, hi, color=color, label=spec["label"])
        ax.set_title(rf"$\tau$ = {thr}", fontsize=22)
        _style_ax(ax, show_xlabel=True)

    group_handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8,
                   markersize=5, label=s["label"])
        for c, s in zip(colors, group_specs)
    ]

    fig.suptitle(suptitle, fontsize=14, y=1.02)
    fig.tight_layout()
    fig.legend(
        handles=group_handles,
        loc="lower center",
        ncol=len(group_handles),
        fontsize=18,
        frameon=True,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_unsupported_combined(
    agg_model_per_thr: dict,
    agg_prompt_per_thr: dict,
    out_path: str,
):
    """
    2×3 panel figure:
      Row (a) – unsupported rate pooled by model   (one column per threshold)
      Row (b) – unsupported rate pooled by prompt  (one column per threshold)
    Labels '(a)' and '(b)' are placed as row annotations on the left margin.
    """
    n_thr = len(SUPPORT_THRESHOLDS)
    fig, axes = plt.subplots(
        2, n_thr,
        figsize=(5 * n_thr, 9),
        sharey="row",
    )

    # ── row (a): by model ─────────────────────────────────────────────────────
    for col, thr in enumerate(SUPPORT_THRESHOLDS):
        ax = axes[0, col]
        agg = agg_model_per_thr[thr]
        for color, spec in zip(MODEL_COLORS, MODEL_SPECS):
            med, lo, hi = agg[spec["key"]]
            _draw_band(ax, XS, med, lo, hi, color=color, label=spec["label"])
        ax.set_title(rf"$\tau$ = {thr}", fontsize=22)
        _style_ax(ax, show_xlabel=False)

    # ── row (b): by prompt ────────────────────────────────────────────────────
    prompt_specs = [dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES]
    for col, thr in enumerate(SUPPORT_THRESHOLDS):
        ax = axes[1, col]
        agg = agg_prompt_per_thr[thr]
        for color, spec in zip(PROMPT_COLORS, prompt_specs):
            med, lo, hi = agg[spec["key"]]
            _draw_band(ax, XS, med, lo, hi, color=color, label=spec["label"])
        _style_ax(ax, show_xlabel=True)

    # ── row labels (a) / (b) ─────────────────────────────────────────────────
    for row_idx, label in enumerate(["(a)", "(b)"]):
        axes[row_idx, 0].annotate(
            label,
            xy=(-0.22, 0.5),
            xycoords="axes fraction",
            fontsize=18,
            fontweight="bold",
            va="center",
            ha="right",
        )

    # ── per-row legends on the rightmost axis ────────────────────────────────
    model_handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8,
                   markersize=5, label=s["label"])
        for c, s in zip(MODEL_COLORS, MODEL_SPECS)
    ]
    prompt_handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8,
                   markersize=5, label=s["label"])
        for c, s in zip(PROMPT_COLORS, prompt_specs)
    ]

    axes[0, -1].legend(handles=model_handles,  loc="lower right", fontsize=18, frameon=True)
    axes[1, -1].legend(handles=prompt_handles, loc="lower right", fontsize=18, frameon=True)

    fig.tight_layout(rect=[0.05, 0.0, 1.0, 1.0])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_unsupported_sidebyside_thr05(
    agg_model_per_thr: dict,
    agg_prompt_per_thr: dict,
    out_path: str,
):
    """
    1×2 panel figure for threshold 0.5 only:
      Left  – unsupported rate pooled by model
      Right – unsupported rate pooled by prompt
    """
    thr = 0.5
    prompt_specs = [dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # ── left: by model ────────────────────────────────────────────────────────
    ax_model = axes[0]
    agg_m = agg_model_per_thr[thr]
    for color, spec in zip(MODEL_COLORS, MODEL_SPECS):
        med, lo, hi = agg_m[spec["key"]]
        _draw_band(ax_model, XS, med, lo, hi, color=color, label=spec["label"])
    ax_model.set_title("By model", fontsize=22)
    _style_ax(ax_model, show_xlabel=True)
    ax_model.annotate(
        "(a)",
        xy=(-0.18, 0.5), xycoords="axes fraction",
        fontsize=18, fontweight="bold", va="center", ha="right",
    )

    # ── right: by prompt ──────────────────────────────────────────────────────
    ax_prompt = axes[1]
    agg_p = agg_prompt_per_thr[thr]
    for color, spec in zip(PROMPT_COLORS, prompt_specs):
        med, lo, hi = agg_p[spec["key"]]
        _draw_band(ax_prompt, XS, med, lo, hi, color=color, label=spec["label"])
    ax_prompt.set_title("By prompt", fontsize=22)
    _style_ax(ax_prompt, show_xlabel=True)
    ax_prompt.annotate(
        "(b)",
        xy=(-0.12, 0.5), xycoords="axes fraction",
        fontsize=18, fontweight="bold", va="center", ha="right",
    )

    # ── legends ───────────────────────────────────────────────────────────────
    model_handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8,
                   markersize=5, label=s["label"])
        for c, s in zip(MODEL_COLORS, MODEL_SPECS)
    ]
    prompt_handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8,
                   markersize=5, label=s["label"])
        for c, s in zip(PROMPT_COLORS, prompt_specs)
    ]
    ax_model.legend(handles=model_handles,  loc="lower right", fontsize=16, frameon=True)
    ax_prompt.legend(handles=prompt_handles, loc="lower right", fontsize=16, frameon=True,ncol=2)

    fig.suptitle(
        rf"Unsupported rate  ($\tau = 0.5$)  —  median  |  band = 25th–75th percentile",
        fontsize=14,
    )
    fig.tight_layout(rect=[0.03, 0.0, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_unsupported_overlay(
    agg_per_thr: dict,
    group_specs: list,
    colors: list,
    suptitle: str,
    out_path: str,
):
    """
    Single panel: all thresholds overlaid as different line styles,
    one colour per group.  Useful for a compact comparison.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for thr, ls in THR_STYLES.items():
        agg = agg_per_thr[thr]
        for color, spec in zip(colors, group_specs):
            med, lo, hi = agg[spec["key"]]
            label = f"{spec['label']}  {THR_LABELS[thr]}"
            _draw_band(ax, XS, med, lo, hi, color=color, label=label, linestyle=ls)

    _style_ax(ax, show_xlabel=True)

    group_handles = [
        plt.Line2D([0], [0], color=c, marker="o", linewidth=1.8,
                   markersize=5, label=s["label"])
        for c, s in zip(colors, group_specs)
    ]
    thr_handles = [
        plt.Line2D([0], [0], color="grey", linewidth=1.8,
                   linestyle=ls, label=THR_LABELS[thr])
        for thr, ls in THR_STYLES.items()
    ]

    fig.suptitle(suptitle, fontsize=13, y=1.01)
    fig.tight_layout()
    fig.legend(
        handles=group_handles + thr_handles,
        loc="lower center",
        ncol=len(group_handles) + len(thr_handles),
        fontsize=14,
        frameon=True,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── CSV EXPORT ────────────────────────────────────────────────────────────────

def save_raw_csv(all_ur_per_thr: dict, out_path: str):
    """Full per-(model, prompt, dataset, k, threshold) table."""
    rows = []
    for thr, all_ur in all_ur_per_thr.items():
        for spec in MODEL_SPECS:
            mk = spec["key"]
            for prompt in PROMPT_TYPES:
                for d, arr in all_ur[mk][prompt].items():
                    for i, k in enumerate(KS):
                        rows.append(dict(
                            threshold=thr,
                            model=spec["label"],
                            model_key=mk,
                            prompt=prompt,
                            prompt_label=LEGEND_LABELS[prompt],
                            dataset_id=d,
                            k=k,
                            unsupported_rate=float(arr[i]),
                        ))
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(df):,} rows)")


def save_agg_csv(agg_model_per_thr: dict, agg_prompt_per_thr: dict, out_path: str):
    """Aggregated median + band table, pooled by model and by prompt."""
    rows = []
    for thr in SUPPORT_THRESHOLDS:
        for spec in MODEL_SPECS:
            mk = spec["key"]
            med, lo, hi = agg_model_per_thr[thr][mk]
            for i, k in enumerate(KS):
                rows.append(dict(
                    threshold=thr,
                    pooled_by="model",
                    group=mk,
                    group_label=spec["label"],
                    k=k,
                    median=float(med[i]),
                    p025=float(lo[i]),
                    p975=float(hi[i]),
                ))
        for prompt in PROMPT_TYPES:
            med, lo, hi = agg_prompt_per_thr[thr][prompt]
            for i, k in enumerate(KS):
                rows.append(dict(
                    threshold=thr,
                    pooled_by="prompt",
                    group=prompt,
                    group_label=LEGEND_LABELS[prompt],
                    k=k,
                    median=float(med[i]),
                    p025=float(lo[i]),
                    p975=float(hi[i]),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(df):,} rows)")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading factuality data ...")
    all_ur_per_thr      = {}
    agg_model_per_thr   = {}
    agg_prompt_per_thr  = {}
    agg_model_iqr_per_thr  = {}
    agg_prompt_iqr_per_thr = {}

    # median-based equivalents
    all_ur_med_per_thr         = {}
    agg_model_med_per_thr      = {}
    agg_prompt_med_per_thr     = {}
    agg_model_iqr_med_per_thr  = {}
    agg_prompt_iqr_med_per_thr = {}

    for thr in SUPPORT_THRESHOLDS:
        print(f"  thr={thr} ...")
        all_ur = load_unsupported_rate(thr)
        all_ur_per_thr[thr]      = all_ur
        agg_model_per_thr[thr]   = aggregate_by_model(all_ur)
        agg_prompt_per_thr[thr]  = aggregate_by_prompt(all_ur)
        agg_model_iqr_per_thr[thr]  = aggregate_by_model_iqr(all_ur)
        agg_prompt_iqr_per_thr[thr] = aggregate_by_prompt_iqr(all_ur)

        all_ur_med = load_unsupported_rate_median(thr)
        all_ur_med_per_thr[thr]         = all_ur_med
        agg_model_med_per_thr[thr]      = aggregate_by_model(all_ur_med)
        agg_prompt_med_per_thr[thr]     = aggregate_by_prompt(all_ur_med)
        agg_model_iqr_med_per_thr[thr]  = aggregate_by_model_iqr(all_ur_med)
        agg_prompt_iqr_med_per_thr[thr] = aggregate_by_prompt_iqr(all_ur_med)

    # ── CSVs ─────────────────────────────────────────────────────────────────
    print("\n=== Saving CSVs ===")
    save_raw_csv(
        all_ur_per_thr,
        out_path=os.path.join(OUT_DIR, "unsupported_rate_data.csv"),
    )
    save_agg_csv(
        agg_model_per_thr, agg_prompt_per_thr,
        out_path=os.path.join(OUT_DIR, "unsupported_rate_agg.csv"),
    )

    # ── Figures: one panel per threshold (p2.5–p97.5 band) ───────────────────
    print("\n=== Saving figures (p2.5–97.5 band) ===")

    plot_unsupported_trajectories(
        agg_per_thr=agg_model_per_thr,
        group_specs=MODEL_SPECS,
        colors=MODEL_COLORS,
        suptitle=(
            "Unsupported rate – pooled by model\n"
            "median  |  band = 2.5th–97.5th percentile  (pooled over prompts × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig_unsupported_by_model.pdf"),
    )

    plot_unsupported_trajectories(
        agg_per_thr=agg_prompt_per_thr,
        group_specs=[dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES],
        colors=PROMPT_COLORS,
        suptitle=(
            "Unsupported rate – pooled by prompt\n"
            "median  |  band = 2.5th–97.5th percentile  (pooled over models × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig_unsupported_by_prompt.pdf"),
    )

    # ── Figures: IQR band (p25–p75) ──────────────────────────────────────────
    print("\n=== Saving figures (IQR band) ===")

    plot_unsupported_trajectories(
        agg_per_thr=agg_model_iqr_per_thr,
        group_specs=MODEL_SPECS,
        colors=MODEL_COLORS,
        suptitle=(
            "Unsupported rate – pooled by model\n"
            "median  |  band = 25th–75th percentile  (pooled over prompts × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig_iqr_unsupported_by_model.pdf"),
    )

    plot_unsupported_trajectories(
        agg_per_thr=agg_prompt_iqr_per_thr,
        group_specs=[dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES],
        colors=PROMPT_COLORS,
        suptitle=(
            "Unsupported rate – pooled by prompt\n"
            "median  |  band = 25th–75th percentile  (pooled over models × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "fig_iqr_unsupported_by_prompt.pdf"),
    )

    # ── Combined 2×3 panel figure ────────────────────────────────────────────
    print("\n=== Saving combined 2x3 panel figure ===")

    plot_unsupported_combined(
        agg_model_per_thr=agg_model_iqr_per_thr,
        agg_prompt_per_thr=agg_prompt_iqr_per_thr,
        out_path=os.path.join(OUT_DIR, "fig_iqr_unsupported_combined.pdf"),
    )

    # ── Side-by-side figure: by model (left) vs by prompt (right), thr=0.5 ─────
    print("\n=== Saving side-by-side figure (thr=0.5) ===")

    plot_unsupported_sidebyside_thr05(
        agg_model_per_thr=agg_model_iqr_per_thr,
        agg_prompt_per_thr=agg_prompt_iqr_per_thr,
        out_path=os.path.join(OUT_DIR, "fig_iqr_unsupported_sidebyside_thr05.pdf"),
    )

    # ── Overlay figures: all thresholds on one panel ──────────────────────────
    print("\n=== Saving overlay figures ===")

    plot_unsupported_overlay(
        agg_per_thr=agg_model_per_thr,
        group_specs=MODEL_SPECS,
        colors=MODEL_COLORS,
        suptitle="Unsupported rate – all thresholds, pooled by model",
        out_path=os.path.join(OUT_DIR, "fig_overlay_unsupported_by_model.pdf"),
    )

    plot_unsupported_overlay(
        agg_per_thr=agg_prompt_per_thr,
        group_specs=[dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES],
        colors=PROMPT_COLORS,
        suptitle="Unsupported rate – all thresholds, pooled by prompt",
        out_path=os.path.join(OUT_DIR, "fig_overlay_unsupported_by_prompt.pdf"),
    )

    # ── Median-based CSVs ────────────────────────────────────────────────────
    print("\n=== Saving median-based CSVs ===")
    save_raw_csv(
        all_ur_med_per_thr,
        out_path=os.path.join(OUT_DIR, "unsupported_rate_median_data.csv"),
    )
    save_agg_csv(
        agg_model_med_per_thr, agg_prompt_med_per_thr,
        out_path=os.path.join(OUT_DIR, "unsupported_rate_median_agg.csv"),
    )

    # ── Median-based figures (p2.5–p97.5 band) ───────────────────────────────
    print("\n=== Saving median-based figures (p2.5–97.5 band) ===")

    plot_unsupported_trajectories(
        agg_per_thr=agg_model_med_per_thr,
        group_specs=MODEL_SPECS,
        colors=MODEL_COLORS,
        suptitle=(
            "Unsupported rate (median within dataset) – pooled by model\n"
            "median  |  band = 2.5th–97.5th percentile  (pooled over prompts × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "med_fig_unsupported_by_model.pdf"),
    )

    plot_unsupported_trajectories(
        agg_per_thr=agg_prompt_med_per_thr,
        group_specs=[dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES],
        colors=PROMPT_COLORS,
        suptitle=(
            "Unsupported rate (median within dataset) – pooled by prompt\n"
            "median  |  band = 2.5th–97.5th percentile  (pooled over models × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "med_fig_unsupported_by_prompt.pdf"),
    )

    # ── Median-based figures (IQR band) ──────────────────────────────────────
    print("\n=== Saving median-based figures (IQR band) ===")

    plot_unsupported_trajectories(
        agg_per_thr=agg_model_iqr_med_per_thr,
        group_specs=MODEL_SPECS,
        colors=MODEL_COLORS,
        suptitle=(
            "Unsupported rate (median within dataset) – pooled by model\n"
            "median  |  band = 25th–75th percentile  (pooled over prompts × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "med_fig_iqr_unsupported_by_model.pdf"),
    )

    plot_unsupported_trajectories(
        agg_per_thr=agg_prompt_iqr_med_per_thr,
        group_specs=[dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES],
        colors=PROMPT_COLORS,
        suptitle=(
            "Unsupported rate (median within dataset) – pooled by prompt\n"
            "median  |  band = 25th–75th percentile  (pooled over models × datasets)"
        ),
        out_path=os.path.join(OUT_DIR, "med_fig_iqr_unsupported_by_prompt.pdf"),
    )

    # ── Median-based combined and side-by-side ────────────────────────────────
    print("\n=== Saving median-based combined and side-by-side figures ===")

    plot_unsupported_combined(
        agg_model_per_thr=agg_model_iqr_med_per_thr,
        agg_prompt_per_thr=agg_prompt_iqr_med_per_thr,
        out_path=os.path.join(OUT_DIR, "med_fig_iqr_unsupported_combined.pdf"),
    )

    plot_unsupported_sidebyside_thr05(
        agg_model_per_thr=agg_model_iqr_med_per_thr,
        agg_prompt_per_thr=agg_prompt_iqr_med_per_thr,
        out_path=os.path.join(OUT_DIR, "med_fig_iqr_unsupported_sidebyside_thr05.pdf"),
    )

    # ── Median-based overlay figures ──────────────────────────────────────────
    print("\n=== Saving median-based overlay figures ===")

    plot_unsupported_overlay(
        agg_per_thr=agg_model_med_per_thr,
        group_specs=MODEL_SPECS,
        colors=MODEL_COLORS,
        suptitle="Unsupported rate (median within dataset) – all thresholds, pooled by model",
        out_path=os.path.join(OUT_DIR, "med_fig_overlay_unsupported_by_model.pdf"),
    )

    plot_unsupported_overlay(
        agg_per_thr=agg_prompt_med_per_thr,
        group_specs=[dict(key=p, label=LEGEND_LABELS[p]) for p in PROMPT_TYPES],
        colors=PROMPT_COLORS,
        suptitle="Unsupported rate (median within dataset) – all thresholds, pooled by prompt",
        out_path=os.path.join(OUT_DIR, "med_fig_overlay_unsupported_by_prompt.pdf"),
    )

    print(f"\nDone. All figures and CSVs saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
