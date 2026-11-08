"""
step03: Grounding Verification with MiniCheck
=============================================
Phase 3, Grounding Verification.   Paper items: Grounding Verification, unsupported rate
(step08, SI Fig. 1), and the 0.4 / 0.5 / 0.6 threshold sweep in the SI.

What it does
    Every rewritten resume (k = 1..10) is split into sentence-like units. MiniCheck
    (Bespoke-MiniCheck-7B, run through vLLM) scores each unit against the full ORIGINAL resume
    and returns a support probability (1.0 = fully grounded in the original, 0.0 = not grounded).
    Each unit is scored once; the three thresholds are then applied to the stored scores:
        tau = 0.4 permissive, 0.5 MiniCheck native boundary, 0.6 strict
    A unit is "supported" if its probability is >= tau, otherwise "unsupported".
        unsupported_rate = n_unsupported_units / n_original_units   (per resume and step k)
    Lines in which the LLM comments on its own edit (for example "Here is the rewritten
    resume", "Please note", "Feel free to") are removed before segmenting.

Inputs  (relative to the repository root)
    augmented_cvs_aggregated/{prompt}/{model_key}/cv_iter_10.csv        written by step02 + step02b
        (needs the dataset_id column added by step02b)

Outputs  (one set per threshold, 0p4 / 0p5 / 0p6)
    minicheck_factuality_{0p4,0p5,0p6}/{model_key}/{prompt}/factuality_d{dd}.csv
        per (resume, k): n_original_units, n_kept_units, n_dropped_units, unsupported_rate, ...
    minicheck_factuality_{0p4,0p5,0p6}/{model_key}/{prompt}/sentence_flags_d{dd}.csv
        per unit: support probability and kept/dropped flag (read by step04)
    minicheck_filtered_{0p4,0p5,0p6}/{prompt}/{model_key}/cv_iter_10_d{dd}.csv
        resumes with the unsupported units removed (written, but not used by later steps)
    minicheck_cache_Bespoke-MiniCheck-7B.json       SHA-1 of (resume, unit) -> probability
    minicheck_progress_Bespoke-MiniCheck-7B.json    finished (model, prompt, sample) triples

Environment
    venv "minicheck" (requirements-minicheck.txt, Python 3.12, vLLM); about 14 GB of GPU
    memory. CUDA_VISIBLE_DEVICES is set to "1" below; change it for your machine. The
    Bespoke-MiniCheck-7B weights are downloaded to ./ckpts on first use, and the NLTK
    "punkt_tab" sentence tokenizer is downloaded automatically if missing (needs internet).

Usage  (from the repository root)
    python3 scripts/3_Grounding_Verification/step03_grounding_verification_minicheck.py

Notes
    Resumable through the cache and progress files. DEBUG_SEGMENTER prints the segmentation of the
    first resume for k = 1 and 10; set it to False to silence it. Switching MINICHECK_MODEL_NAME to
    "deberta-v3-large" runs a smaller model without vLLM but was not used for the paper.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VLLM_CONFIGURE_LOGGING"] = "0"

import re
import sys
import json
import glob
import hashlib
import gc
import psutil
import numpy as np
import pandas as pd
import nltk
from tqdm import tqdm

pd.set_option("display.max_columns", 200)
pd.set_option("display.max_colwidth", 120)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

# Switch between "Bespoke-MiniCheck-7B" (needs vllm, ~14 GB VRAM)
# and "deberta-v3-large" (~1.5 GB VRAM, no vllm needed)
MINICHECK_MODEL_NAME = "Bespoke-MiniCheck-7B"
MINICHECK_CACHE_DIR  = "./ckpts"
DEBERTA_BATCH_SIZE   = 32      # only used for deberta-v3-large; vllm sets its own
SCORE_BATCH_SIZE     = 2048    # sub-batch size for scoring progress bar

# Threshold sweep: scored once, applied three times at output
# Keep sentence if raw_prob >= thr; lower thr = more permissive
SUPPORT_THRESHOLDS = [0.4, 0.5, 0.6]

MIN_UNIT_CHARS       = 10      # discard segmentation units shorter than this
PROSE_MIN_CHARS      = 30      # apply sent_tokenize inside a block only if > this

prompts_types        = ["instruction_based", "role_based", "structured_format", "cot_reasoning"]
dataset_ids          = list(range(1, 11))
K_MAX                = 10
BASE_DIR             = "augmented_cvs_aggregated"
STRICT_REQUIRE_ALL_K = True

# ── Debug controls ────────────────────────────────────────────────────────────
# Set to True to print segmenter output for the first CV processed, for each k
# in DEBUG_K_VALUES, before any scoring call.  Turn off after inspection.
DEBUG_SEGMENTER      = True
DEBUG_K_VALUES       = [1, 10]   # which k values to print units for

MODEL_SPECS = [
    dict(key="Llama3-8B",   fuzzy="llama"),
    dict(key="Mistral-7B",  fuzzy="mistral"),
    dict(key="Qwen-2.5-7B", fuzzy="qwen"),
]

_MODEL_SHORT  = MINICHECK_MODEL_NAME.replace("/", "_").replace(" ", "_")
CACHE_JSON    = f"minicheck_cache_{_MODEL_SHORT}.json"
PROGRESS_JSON = f"minicheck_progress_{_MODEL_SHORT}.json"

for _thr in SUPPORT_THRESHOLDS:
    _ts = str(_thr).replace(".", "p")
    os.makedirs(f"minicheck_factuality_{_ts}", exist_ok=True)
    os.makedirs(f"minicheck_filtered_{_ts}",   exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _ram(label=""):
    m = psutil.virtual_memory()
    print(f"  [RAM{' ' + label if label else ''}] {m.percent:.1f}%  "
          f"used={m.used/1e9:.2f} GB  avail={m.available/1e9:.2f} GB", flush=True)


_LLM_META_RE = re.compile(
    r"^(as you can see|i('ve| have) (also |re)?(removed|reorganized|rewritten|updated|highlighted|added|changed|modified|tailored|adjusted)|"
    r"note that|please note|in this (revised|updated|rewritten)|i hope this|feel free to|"
    r"let me know|this (revised|updated|rewritten|version)|the (above|following) (cv|resume))",
    re.IGNORECASE,
)

def remove_llm_comments(text: str) -> str:
    lines = str(text or "").split("\n")
    out   = []
    for line in lines:
        ll = line.strip().lower()
        if ll.startswith(("here is", "here's", "this is", "below is")):
            continue
        if ll.startswith("note:") or ll.startswith("comment:"):
            break
        if _LLM_META_RE.match(line.strip()):
            continue
        out.append(line)
    # Preserve newlines so segment_augmented can split on paragraph breaks.
    # Collapse only runs of 3+ blank lines down to 2 to avoid excessive gaps.
    result = "\n".join(out)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def resolve_iter10_path(prompt: str, model_key: str) -> str:
    """Z6 flat layout: {BASE_DIR}/{prompt}/{model_key}/cv_iter_10.csv"""
    p = os.path.join(BASE_DIR, prompt, model_key, "cv_iter_10.csv")
    if os.path.exists(p):
        return p
    mk = model_key.lower()
    for p in glob.glob(os.path.join(BASE_DIR, "**", "cv_iter_10.csv"), recursive=True):
        s = p.lower()
        if prompt.lower() in s and mk in s:
            return p
    return ""


def detect_aug_columns(df, model_key_hint, fuzzy_hint, K=10):
    cols_lower = {c: c.lower() for c in df.columns}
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
            cands = [c for c in df.columns
                     if re.match(rf"^Resume_Augmented_.*_k{k}$", c)
                     and fuzzy_hint in cols_lower[c]]
            if len(cands) == 1:
                mapping[k] = cands[0]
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


# ═══════════════════════════════════════════════════════════════════════════════
# SEGMENTERS
# ═══════════════════════════════════════════════════════════════════════════════

_BULLET_RE = re.compile(r"^[\*\+\-]\s+|\d+\.\s+")
_MD_STRIP  = re.compile(r"[\*\#]+")


def segment_augmented(text: str) -> list:
    """
    Markdown-aware segmenter for LLM-generated augmented CVs.

    1. Split on double-newlines → blocks.
    2. Within each block, split on bullet-marker lines.
    3. Within non-bullet chunks longer than PROSE_MIN_CHARS, apply sent_tokenize.
    4. Strip markdown characters (**, *, #) from each unit.
    5. Discard units shorter than MIN_UNIT_CHARS.
    """
    text   = str(text or "").strip()
    blocks = re.split(r"\n{2,}", text)
    units  = []

    for block in blocks:
        lines   = block.split("\n")
        chunks  = []
        current = []
        for line in lines:
            if _BULLET_RE.match(line.strip()):
                if current:
                    chunks.append(" ".join(current))
                    current = []
                chunks.append(line.strip())
            else:
                current.append(line.strip())
        if current:
            chunks.append(" ".join(current))

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            # Strip bullet marker before tokenizing so NLTK sees clean prose
            if _BULLET_RE.match(chunk):
                chunk = _BULLET_RE.sub("", chunk, count=1).strip()
            if len(chunk) > PROSE_MIN_CHARS:
                sents = nltk.sent_tokenize(chunk)
            else:
                sents = [chunk]
            for s in sents:
                s = _MD_STRIP.sub("", s).strip()
                if not s or len(s) < MIN_UNIT_CHARS:
                    continue
                # Hard cap: if sent_tokenize still produced a multi-sentence blob
                # (e.g. abbreviation periods fooling NLTK), force-split on ". "
                if len(s.split()) > 60:
                    sub = re.split(r'(?<=\.)\s+', s)
                    for fragment in sub:
                        fragment = fragment.strip()
                        if len(fragment) >= MIN_UNIT_CHARS:
                            units.append(fragment)
                else:
                    units.append(s)

    return units


def segment_original(text: str) -> list:
    """Plain sent_tokenize for unformatted original CVs (k=0)."""
    sents = nltk.sent_tokenize(str(text or ""))
    return [s.strip() for s in sents if len(s.strip()) >= MIN_UNIT_CHARS]


# ═══════════════════════════════════════════════════════════════════════════════
# SUPPORT-PROB CACHE  (SHA1 → float, persisted as JSON)
# ═══════════════════════════════════════════════════════════════════════════════

def load_support_cache(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_support_cache(cache: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(cache, f)


def _cache_key(orig_text: str, unit: str) -> str:
    raw = f"{_MODEL_SHORT}||{orig_text}||{unit}"
    return hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()


# ═══════════════════════════════════════════════════════════════════════════════
# PROGRESS TRACKING
# ═══════════════════════════════════════════════════════════════════════════════

def load_progress(path: str) -> set:
    if os.path.exists(path):
        with open(path) as f:
            return set(json.load(f))
    return set()


def save_progress(completed: set, path: str) -> None:
    with open(path, "w") as f:
        json.dump(sorted(completed), f, indent=2)


def progress_key(model_key: str, prompt: str, dataset_id: int) -> str:
    return f"{model_key}|{prompt}|{dataset_id}"


# ═══════════════════════════════════════════════════════════════════════════════
# CORE SCORING FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def process_minicheck_veto(df, aug_map, scorer, support_cache):
    """
    Segments all augmented CVs across all rows × k, then scores all uncached
    units in a SINGLE scorer.score() call for the entire dataset slice.

    Returns:
        sentence_rows : list[dict] — one per (row_idx, k, sent_idx)
        probs_by_key  : dict[(row_idx, k)] → np.ndarray of support_probs
        units_by_key  : dict[(row_idx, k)] → list[str] of segmented units
    """
    _ram("minicheck enter")

    def _row_id(resume_text: str) -> str:
        return hashlib.sha1(
            str(resume_text).encode("utf-8", errors="replace")).hexdigest()[:16]

    is_deberta = "deberta" in MINICHECK_MODEL_NAME.lower()

    # ── Pass 1: segment everything, hit cache, collect uncached ───────────────
    # probs_by_key stores a mutable list (None = uncached, float = cached)
    probs_by_key = {}
    units_by_key = {}

    batch_docs    = []   # one entry per uncached unit
    batch_claims  = []
    batch_indices = []   # (row_idx, k, sent_idx) to write result back

    _debug_printed = set()   # track which k values have been printed already

    print(f"  Segmenting {len(df)} rows × {len(aug_map)} k ...", flush=True)
    for i, row in tqdm(df.iterrows(), total=len(df), desc="  segment", unit="row", file=sys.stdout):
        orig_text = str(row.get("Resume", ""))

        for k, col in aug_map.items():
            units = segment_augmented(str(row.get(col, "")))

            # ── Debug: print units for the first CV at each watched k ─────────
            if DEBUG_SEGMENTER and k in DEBUG_K_VALUES and k not in _debug_printed:
                _debug_printed.add(k)
                print(f"\n[DEBUG] Segmenter output  k={k}  col={col}  "
                      f"row_idx={i}  n_units={len(units)}", flush=True)
                for _si, _u in enumerate(units):
                    print(f"  [{_si:3d}] ({len(_u):4d} chars) {repr(_u[:120])}", flush=True)
                print("[DEBUG] end of units\n", flush=True)

            key   = (i, k)
            units_by_key[key] = units

            if not units:
                probs_by_key[key] = []
                continue

            probs = [None] * len(units)
            for s_idx, unit in enumerate(units):
                ck = _cache_key(orig_text, unit)
                if ck in support_cache:
                    probs[s_idx] = float(support_cache[ck])
                else:
                    batch_docs.append(orig_text)
                    batch_claims.append(unit)
                    batch_indices.append((i, k, s_idx, orig_text, unit))
            probs_by_key[key] = probs

    # ── Pass 2: score uncached units in sub-batches with a progress bar ──────
    if batch_docs:
        # Input validation — detect formatting issues before they silently corrupt scores
        _empty_claims  = sum(1 for c in batch_claims if not c.strip())
        _short_claims  = sum(1 for c in batch_claims if 0 < len(c.strip()) < 5)
        _md_residual   = sum(1 for c in batch_claims if re.search(r"[\*\#]{2,}", c))
        _long_claims   = sum(1 for c in batch_claims if len(c.split()) > 60)
        _empty_docs    = sum(1 for d in batch_docs  if not d.strip())
        print(f"  [INPUT CHECK] {len(batch_claims)} claims | "
              f"empty={_empty_claims}  too-short(<5ch)={_short_claims}  "
              f"markdown-residual={_md_residual}  long(>60w)={_long_claims}  "
              f"empty-docs={_empty_docs}", flush=True)
        if _empty_claims or _empty_docs:
            print("  [INPUT CHECK] WARNING: empty claims or docs will produce "
                  "near-zero support probs — check segmenter output.", flush=True)
        if _long_claims:
            print("  [INPUT CHECK] WARNING: long claims (>60 words) suggest the "
                  "segmenter is passing multi-sentence chunks to MiniCheck — "
                  "scores will be unreliable. Inspect DEBUG output above.", flush=True)

        n_units = len(batch_docs)
        n_batches = (n_units + SCORE_BATCH_SIZE - 1) // SCORE_BATCH_SIZE
        print(f"  Scoring {n_units} uncached units in {n_batches} sub-batches ...", flush=True)
        result_probs = []
        for b in tqdm(range(n_batches), desc="  score", unit="batch", file=sys.stdout):
            lo = b * SCORE_BATCH_SIZE
            hi = min(lo + SCORE_BATCH_SIZE, n_units)
            if is_deberta:
                _, raw_probs, _, _ = scorer.score(
                    docs=batch_docs[lo:hi], claims=batch_claims[lo:hi],
                    batch_size=DEBERTA_BATCH_SIZE,
                )
            else:
                _, raw_probs, _, _ = scorer.score(
                    docs=batch_docs[lo:hi], claims=batch_claims[lo:hi],
                )
            result_probs.extend(raw_probs)

        for (i, k, s_idx, orig_text, unit), prob in zip(batch_indices, result_probs):
            prob = float(prob)
            probs_by_key[(i, k)][s_idx] = prob
            support_cache[_cache_key(orig_text, unit)] = prob

    # ── Pass 3: build sentence_rows and convert probs to np.ndarray ───────────
    sentence_rows = []
    for (i, k) in list(probs_by_key.keys()):
        probs = probs_by_key[(i, k)]
        units = units_by_key[(i, k)]
        probs_arr = np.array(probs, dtype=float)
        probs_by_key[(i, k)] = probs_arr
        cv_id = _row_id(str(df.at[i, "Resume"]))
        for s_idx, (unit, prob) in enumerate(zip(units, probs_arr)):
            sentence_rows.append({
                "row_idx":      i,
                "cv_id":        cv_id,
                "k":            k,
                "sent_idx":     s_idx,
                "unit":         unit,
                "support_prob": float(prob),
            })

    _ram("minicheck exit")
    return sentence_rows, probs_by_key, units_by_key


# ═══════════════════════════════════════════════════════════════════════════════
# COMPUTE MAX CONTEXT LENGTH FROM DATA
# ═══════════════════════════════════════════════════════════════════════════════

def _estimate_max_model_len(safety_margin: int = 256) -> int:
    """
    Scan all CSVs to find the longest (doc + claim) pair in characters, then
    convert to a token estimate (chars / 3.5 is a conservative estimate for
    English CV text with a Llama-style tokenizer) and round up to the nearest
    power of two. The result is passed to vllm as max_model_len to avoid
    reserving KV-cache for context lengths that never occur in this dataset.
    """
    max_chars = 0
    for spec in MODEL_SPECS:
        for prompt in prompts_types:
            path = resolve_iter10_path(prompt, spec["key"])
            if not path:
                continue
            try:
                df_scan = pd.read_csv(path)
                aug_map = detect_aug_columns(df_scan, spec["key"], spec["fuzzy"], K=K_MAX)
                doc_col = "Resume"
                if doc_col not in df_scan.columns:
                    continue
                for col in aug_map.values():
                    if col not in df_scan.columns:
                        continue
                    for doc, aug in zip(df_scan[doc_col].fillna(""), df_scan[col].fillna("")):
                        # segment_augmented is not called here; use full aug length
                        # as upper bound since individual claims are always shorter
                        pair_len = len(str(doc)) + len(str(aug))
                        if pair_len > max_chars:
                            max_chars = pair_len
            except Exception:
                pass

    # chars → tokens (conservative: 3.5 chars/token for CV English)
    max_tokens_est = int(max_chars / 3.5) + safety_margin
    # Round up to next power of two, capped at 8192
    p2 = 512
    while p2 < max_tokens_est and p2 < 8192:
        p2 *= 2
    print(f"  [CTX] max observed chars={max_chars:,}  "
          f"estimated tokens≈{max_tokens_est:,}  "
          f"max_model_len set to {p2}", flush=True)
    return p2


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MINICHECK
# ═══════════════════════════════════════════════════════════════════════════════

print(f"Loading MiniCheck ({MINICHECK_MODEL_NAME}) ...")
from minicheck.minicheck import MiniCheck

_is_vllm_model = MINICHECK_MODEL_NAME == "Bespoke-MiniCheck-7B"
if _is_vllm_model:
    _max_model_len = _estimate_max_model_len(safety_margin=256)
    scorer = MiniCheck(model_name=MINICHECK_MODEL_NAME, cache_dir=MINICHECK_CACHE_DIR,
                       max_model_len=_max_model_len, enable_prefix_caching=True)
else:
    scorer = MiniCheck(model_name=MINICHECK_MODEL_NAME, cache_dir=MINICHECK_CACHE_DIR)
print("MiniCheck loaded.")
_ram("after model load")

# Sanity check: a sentence that exactly matches the document should score ~1
_test_pred, _test_prob, _, _ = scorer.score(
    docs=["The sky is blue. The sun is yellow."],
    claims=["The sky is blue."],
)
print(f"Sanity check → pred={_test_pred[0]}  prob={_test_prob[0]:.3f}  "
      f"(expect pred=1, prob≈1.0 — high support probability)")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

support_cache = load_support_cache(CACHE_JSON)
completed     = load_progress(PROGRESS_JSON)
total         = len(MODEL_SPECS) * len(prompts_types) * len(dataset_ids)
done          = 0

print(f"\n[MAIN] {total} combinations  "
      f"({len(MODEL_SPECS)} models × {len(prompts_types)} prompts × {len(dataset_ids)} datasets)")
print(f"       {len(completed)} already done.")
print(f"       Support cache: {len(support_cache):,} entries.")
print(f"       Threshold sweep: {SUPPORT_THRESHOLDS}  "
      f"(kept if raw_prob >= thr)\n")

for spec in MODEL_SPECS:
    mk = spec["key"]
    fz = spec["fuzzy"]
    print(f"\n{'─'*60}", flush=True)
    print(f"  Model: {mk}", flush=True)
    print(f"{'─'*60}", flush=True)

    for prompt in prompts_types:

        # ── Load the single aggregated CSV for this (model, prompt) ───────────
        path         = resolve_iter10_path(prompt, mk)
        df_full      = None
        aug_map_full = None

        if path:
            try:
                df_full = pd.read_csv(path)
                df_full = ensure_text_cols(df_full)
                aug_map_full = detect_aug_columns(df_full, mk, fz, K=K_MAX)
                if STRICT_REQUIRE_ALL_K and len(aug_map_full) < K_MAX:
                    missing_ks = sorted(set(range(1, K_MAX + 1)) - set(aug_map_full.keys()))
                    print(f"  SKIP  {mk}|{prompt}: missing k cols {missing_ks}", flush=True)
                    df_full = None
                else:
                    df_full["Resume"] = df_full["Resume"].map(remove_llm_comments)
                    for col in aug_map_full.values():
                        df_full[col] = df_full[col].fillna("").astype(str).map(remove_llm_comments)
            except Exception as e:
                print(f"  ERROR loading {path}: {e}", flush=True)
                df_full = None

        # ── Count done/skip for progress accounting ───────────────────────────
        pending_ds = []
        for d in dataset_ids:
            done += 1
            pk = progress_key(mk, prompt, d)
            if pk in completed:
                print(f"  [{done:3d}/{total}] SKIP  {pk}", flush=True)
            elif not path:
                print(f"  [{done:3d}/{total}] MISS  {mk}|{prompt}: no CSV found", flush=True)
            elif df_full is None:
                print(f"  [{done:3d}/{total}] SKIP  {pk}: CSV load failed", flush=True)
            else:
                pending_ds.append(d)

        if not pending_ds:
            continue

        try:
            # ── Score the ENTIRE (model, prompt) CSV in one call ─────────────
            # This maximises vllm batch size instead of scoring per dataset_id.
            print(f"  SCORE {mk}|{prompt}  ({len(df_full)} rows, "
                  f"datasets {pending_ds}) ...", flush=True)

            sentence_rows, probs_by_key, units_by_key = process_minicheck_veto(
                df_full, aug_map_full, scorer, support_cache,
            )

            # ── Persist support cache once after the full scoring pass ────────
            save_support_cache(support_cache, CACHE_JSON)

            # ── Output: loop over pending dataset_ids only ────────────────────
            for d in pending_ds:
                pk = progress_key(mk, prompt, d)
                try:
                    # Subset rows belonging to this dataset_id
                    if "dataset_id" in df_full.columns:
                        mask   = df_full["dataset_id"] == d
                        df_sub = df_full[mask].reset_index(drop=True)
                        # row indices in df_full that belong to this dataset_id
                        full_indices = list(df_full.index[mask])
                        if len(df_sub) == 0:
                            print(f"         MISS  {pk}: dataset_id={d} not in CSV", flush=True)
                            continue
                    else:
                        df_sub       = df_full
                        full_indices = list(df_full.index)

                    # Filter sentence_rows and probs to this dataset_id's rows
                    idx_set       = set(full_indices)
                    sub_sent_rows = [r for r in sentence_rows if r["row_idx"] in idx_set]
                    # remap row_idx to 0-based within df_sub
                    idx_remap     = {fi: li for li, fi in enumerate(full_indices)}
                    for r in sub_sent_rows:
                        r = dict(r)  # copy handled below via DataFrame
                    sub_probs = {(idx_remap[i], k): v
                                 for (i, k), v in probs_by_key.items() if i in idx_set}
                    sub_units = {(idx_remap[i], k): v
                                 for (i, k), v in units_by_key.items() if i in idx_set}

                    summary_lines = []
                    for thr in SUPPORT_THRESHOLDS:
                        ts = str(thr).replace(".", "p")

                        df_sent = pd.DataFrame(sub_sent_rows).copy()
                        df_sent["row_idx"] = df_sent["row_idx"].map(idx_remap)
                        df_sent["kept"]    = df_sent["support_prob"] >= thr

                        fact_dir = os.path.join(f"minicheck_factuality_{ts}", mk, prompt)
                        os.makedirs(fact_dir, exist_ok=True)
                        df_sent.to_csv(
                            os.path.join(fact_dir, f"sentence_flags_d{d:02d}.csv"), index=False)

                        stats_rows        = []
                        filtered_col_data = {k: [] for k in aug_map_full}

                        for i_sub, _ in df_sub.iterrows():
                            for k in aug_map_full:
                                key       = (i_sub, k)
                                probs_arr = sub_probs.get(key, np.array([], dtype=float))
                                units     = sub_units.get(key, [])
                                n_total   = len(units)

                                if n_total == 0:
                                    stats_rows.append({
                                        "row_idx": i_sub, "k": k,
                                        "n_original_units": 0,
                                        "n_kept_units": 0,
                                        "n_dropped_units": 0,
                                        "unsupported_rate": float("nan"),
                                        "mean_support_prob": float("nan"),
                                        "min_support_prob":  float("nan"),
                                    })
                                    filtered_col_data[k].append("")
                                    continue

                                n_kept     = int(np.sum(probs_arr >= thr))
                                n_dropped  = n_total - n_kept
                                kept_units = [u for u, p in zip(units, probs_arr) if p >= thr]
                                stats_rows.append({
                                    "row_idx":           i_sub,
                                    "k":                 k,
                                    "n_original_units":  n_total,
                                    "n_kept_units":      n_kept,
                                    "n_dropped_units":   n_dropped,
                                    "unsupported_rate":  n_dropped / n_total,
                                    "mean_support_prob": float(np.nanmean(probs_arr)),
                                    "min_support_prob":  float(np.nanmin(probs_arr)),
                                })
                                filtered_col_data[k].append(" ".join(kept_units))

                        pd.DataFrame(stats_rows).to_csv(
                            os.path.join(fact_dir, f"factuality_d{d:02d}.csv"), index=False)

                        df_filtered = df_sub.copy()
                        for k, col in aug_map_full.items():
                            df_filtered[col] = filtered_col_data[k]

                        filt_dir = os.path.join(f"minicheck_filtered_{ts}", prompt, mk)
                        os.makedirs(filt_dir, exist_ok=True)
                        df_filtered.to_csv(
                            os.path.join(filt_dir, f"cv_iter_10_d{d:02d}.csv"), index=False)

                        df_s = pd.DataFrame(stats_rows)
                        k10  = df_s[df_s["k"] == K_MAX]
                        if not k10.empty:
                            mean_ur = k10["unsupported_rate"].mean()
                            mean_sp = k10["mean_support_prob"].mean()
                            summary_lines.append(
                                f"thr={thr}  unsupported_rate={mean_ur:.3f}  "
                                f"mean_support_prob={mean_sp:.3f}"
                            )

                        del stats_rows, filtered_col_data, df_filtered, df_sent
                        gc.collect()

                    completed.add(pk)
                    save_progress(completed, PROGRESS_JSON)

                    if summary_lines:
                        print(f"         {pk}  k=10 →  " + "   |   ".join(summary_lines),
                              flush=True)

                except Exception as e:
                    import traceback
                    print(f"         ERROR {pk}: {e}", flush=True)
                    traceback.print_exc()
                    gc.collect()

            del sentence_rows, probs_by_key, units_by_key
            gc.collect()

        except Exception as e:
            import traceback
            print(f"  ERROR scoring {mk}|{prompt}: {e}", flush=True)
            traceback.print_exc()
            gc.collect()

    gc.collect()
    _ram(f"model {mk} done")


print(f"\n{'='*60}")
print("MINICHECK SUPPORT VETO COMPLETE")
print(f"  Model      : {MINICHECK_MODEL_NAME}")
print(f"  Thresholds : {SUPPORT_THRESHOLDS}")
print(f"  Completed  : {len(completed)}/{total} combinations")
for _thr in SUPPORT_THRESHOLDS:
    _ts = str(_thr).replace(".", "p")
    print(f"  thr={_thr}  →  minicheck_factuality_{_ts}/  |  minicheck_filtered_{_ts}/")
print(f"  Cache      : {CACHE_JSON}  ({len(support_cache):,} entries)")
print(f"{'='*60}")
