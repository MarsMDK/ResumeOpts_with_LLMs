"""
step04: Grounding Intervention (replace or drop unsupported sentences)
======================================================================
Phase 4, Grounding Intervention.   Paper items: the "corrected" resumes behind Figs. 4-6,
SI Figs. 3-5 and SI Fig. 7.

What it does
    For every rewritten sentence that step03 flagged as unsupported at tau = 0.5 (support
    probability < 0.5), find a substitute taken from the original resume:
      1. Split the original resume into units (same segmenter as step03).
      2. Embed the original units and the flagged sentence with all-mpnet-base-v2.
      3. Rank the original units by cosine similarity to the flagged sentence.
      4. Walk down the ranking in batches of 5. For each candidate (an original unit),
         MiniCheck scores the pair: document = the candidate, claim = the flagged sentence,
         i.e. "does this single original sentence back up the flagged sentence?". The first
         candidate that does NOT back it up (support < 0.5) and has not been used already in
         this resume replaces the flagged sentence: the replacement is the most similar
         original sentence that does not itself support the flagged one. In practice almost
         every candidate passes this test, so the replacement is nearly always the most
         similar unused original sentence.
      5. If no candidate qualifies, the flagged sentence is dropped.
    Sentences that were supported (probability >= 0.5) are kept unchanged.
    No new text is generated: the output only contains rewritten sentences that MiniCheck
    supports and sentences copied from the original resume.

Inputs  (relative to the repository root)
    augmented_cvs_aggregated/{prompt}/{model_key}/cv_iter_10.csv           written by step02 + step02b
    minicheck_factuality_0p5/{model_key}/{prompt}/sentence_flags_d{dd}.csv  written by step03

Outputs
    minicheck_corrected_0p5/{prompt}/{model_key}/cv_iter_10_d{dd}.csv
        same columns as the rewritten resumes; the rewritten columns hold the corrected text
    minicheck_corrected_0p5/{model_key}/{prompt}/correction_log_d{dd}.csv
        one row per flagged sentence: row_idx, cv_id, k, sent_idx, augmented_sentence,
        substitute_sentence, substitute_rank (-1 if dropped), substitute_support_prob,
        cosine_similarity_to_substitute
    minicheck_cache_correction_Bespoke-MiniCheck-7B.json    SHA-1 of (candidate, sentence) -> probability
    minicheck_correction_progress_Bespoke-MiniCheck-7B.json finished triples

Environment
    venv "minicheck" (requirements-minicheck.txt); one GPU with about 14 GB free.
    CUDA_VISIBLE_DEVICES is set to "1" below; change it for your machine.

Usage  (from the repository root, after step03)
    python3 scripts/4_Grounding_Intervention/step04_grounding_intervention_sentence_replacement.py

Notes
    Resumable through the cache and progress files.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["OMP_NUM_THREADS"]       = "1"
os.environ["MKL_NUM_THREADS"]       = "1"
os.environ["OPENBLAS_NUM_THREADS"]  = "1"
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

MINICHECK_MODEL_NAME   = "Bespoke-MiniCheck-7B"
MINICHECK_CACHE_DIR    = "./ckpts"

# Phase-1 threshold used to decide which sentences are flagged
CORRECTION_THRESHOLD   = 0.5

# Number of ranked original candidates to score per MiniCheck call
CORRECTION_BATCH_SIZE  = 5

# Output directory prefix
OUT_DIR_PREFIX         = "minicheck_corrected_0p5"

# Segmenter constants (must match A001)
MIN_UNIT_CHARS         = 10
PROSE_MIN_CHARS        = 30

prompts_types          = ["instruction_based", "role_based", "structured_format", "cot_reasoning"]
dataset_ids            = list(range(1, 11))
K_MAX                  = 10
BASE_DIR               = "augmented_cvs_aggregated"
PHASE1_FACTUALITY_DIR  = "minicheck_factuality_0p5"   # where sentence_flags live
STRICT_REQUIRE_ALL_K   = True

MODEL_SPECS = [
    dict(key="Llama3-8B",   fuzzy="llama"),
    dict(key="Mistral-7B",  fuzzy="mistral"),
    dict(key="Qwen-2.5-7B", fuzzy="qwen"),
]

_MODEL_SHORT      = MINICHECK_MODEL_NAME.replace("/", "_").replace(" ", "_")
CORR_CACHE_JSON   = f"minicheck_cache_correction_{_MODEL_SHORT}.json"
PROGRESS_JSON     = f"minicheck_correction_progress_{_MODEL_SHORT}.json"

os.makedirs(OUT_DIR_PREFIX, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES  (identical to A001)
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
    p = os.path.join(BASE_DIR, prompt, model_key, "cv_iter_10.csv")
    if os.path.exists(p):
        return p
    mk = model_key.lower()
    for p in glob.glob(os.path.join(BASE_DIR, "**", "cv_iter_10.csv"), recursive=True):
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


# ═══════════════════════════════════════════════════════════════════════════════
# SEGMENTERS  (identical to A001)
# ═══════════════════════════════════════════════════════════════════════════════

_BULLET_RE = re.compile(r"^[\*\+\-]\s+|\d+\.\s+")
_MD_STRIP  = re.compile(r"[\*\#]+")


def segment_augmented(text: str) -> list:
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
    sents = nltk.sent_tokenize(str(text or ""))
    return [s.strip() for s in sents if len(s.strip()) >= MIN_UNIT_CHARS]


# ═══════════════════════════════════════════════════════════════════════════════
# CACHE AND PROGRESS
# ═══════════════════════════════════════════════════════════════════════════════

def load_cache(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(cache, f)


def _corr_cache_key(orig_candidate: str, aug_sentence: str) -> str:
    """
    Phase-2 cache key: keyed on (orig_candidate_sentence, aug_sentence).
    Distinct from phase-1 cache which used (full_document, aug_sentence).
    """
    raw = f"{_MODEL_SHORT}||CORR||{orig_candidate}||{aug_sentence}"
    return hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()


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
# PHASE-1 FLAGS LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_phase1_flags(model_key: str, prompt: str, dataset_id: int) -> pd.DataFrame | None:
    """
    Load the sentence_flags CSV produced by A001 for this (model, prompt, dataset_id).
    Returns a DataFrame with columns [row_idx, k, sent_idx, unit, support_prob]
    or None if the file does not exist.
    """
    path = os.path.join(
        PHASE1_FACTUALITY_DIR, model_key, prompt,
        f"sentence_flags_d{dataset_id:02d}.csv"
    )
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    required = {"row_idx", "k", "sent_idx", "unit", "support_prob"}
    if not required.issubset(df.columns):
        print(f"  [WARN] sentence_flags missing columns: {required - set(df.columns)}", flush=True)
        return None
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# CORRECTION CORE
# ═══════════════════════════════════════════════════════════════════════════════

def correct_cv(
    orig_text: str,
    aug_units: list,          # segmented augmented sentences in order
    support_probs: list,      # float per aug_unit from phase 1
    orig_embeddings: np.ndarray,  # (n_orig, dim) — pre-encoded original sentences
    orig_sentences: list,     # string per row of orig_embeddings
    embed_model,              # sentence-transformers model
    scorer,                   # MiniCheck scorer
    corr_cache: dict,
    row_idx: int,
    cv_id: str,
    k: int,
) -> tuple:
    """
    Apply the correction algorithm to a single (CV, k) pair.

    Returns:
        corrected_units : list[str]  — final ordered sentences
        log_rows        : list[dict] — one entry per flagged sentence
    """
    used_originals = set()   # original sentences already used as substitutes
    corrected_units = []
    log_rows = []

    for sent_idx, (aug_sent, prob) in enumerate(zip(aug_units, support_probs)):

        # Supported: keep as-is
        if prob >= CORRECTION_THRESHOLD:
            corrected_units.append(aug_sent)
            continue

        # Flagged: find substitute
        # 1. Embed the flagged augmented sentence
        aug_emb = embed_model.encode([aug_sent], normalize_embeddings=True)  # (1, dim)

        # 2. Cosine similarity against all original sentences
        #    orig_embeddings is already L2-normalised → dot product = cosine sim
        sims = (orig_embeddings @ aug_emb.T).flatten()   # (n_orig,)

        # 3. Rank by descending similarity, excluding already-used originals
        ranked_indices = np.argsort(sims)[::-1].tolist()
        ranked_indices = [i for i in ranked_indices if orig_sentences[i] not in used_originals]

        substitute      = None
        substitute_rank = -1
        sub_support_prob = float("nan")
        sub_cosine       = float("nan")

        # 4. Iterate in batches of CORRECTION_BATCH_SIZE
        for batch_start in range(0, len(ranked_indices), CORRECTION_BATCH_SIZE):
            batch_idx = ranked_indices[batch_start: batch_start + CORRECTION_BATCH_SIZE]
            if not batch_idx:
                break

            batch_orig  = [orig_sentences[i] for i in batch_idx]

            # Check cache first, collect uncached
            batch_probs = [None] * len(batch_idx)
            uncached_positions = []
            uncached_docs   = []
            uncached_claims = []

            for pos, orig_cand in enumerate(batch_orig):
                ck = _corr_cache_key(orig_cand, aug_sent)
                if ck in corr_cache:
                    batch_probs[pos] = float(corr_cache[ck])
                else:
                    uncached_positions.append(pos)
                    uncached_docs.append(orig_cand)
                    uncached_claims.append(aug_sent)

            # Score uncached pairs
            if uncached_docs:
                _, raw_probs, _, _ = scorer.score(
                    docs=uncached_docs, claims=uncached_claims
                )
                for pos, prob_val in zip(uncached_positions, raw_probs):
                    prob_val = float(prob_val)
                    batch_probs[pos] = prob_val
                    corr_cache[_corr_cache_key(batch_orig[pos], aug_sent)] = prob_val

            # 5. Find first candidate with support_prob < threshold
            for pos, (orig_idx, orig_cand, cand_prob) in enumerate(
                zip(batch_idx, batch_orig, batch_probs)
            ):
                if cand_prob < CORRECTION_THRESHOLD and orig_cand not in used_originals:
                    substitute      = orig_cand
                    substitute_rank = batch_start + pos   # global rank in sorted list
                    sub_support_prob = cand_prob
                    sub_cosine       = float(sims[orig_idx])
                    break

            if substitute is not None:
                break   # found — stop scanning batches

        # 6. Apply decision
        if substitute is not None:
            corrected_units.append(substitute)
            used_originals.add(substitute)
        # else: sentence is removed (not appended)

        log_rows.append({
            "row_idx":                  row_idx,
            "cv_id":                    cv_id,
            "k":                        k,
            "sent_idx":                 sent_idx,
            "augmented_sentence":       aug_sent,
            "substitute_sentence":      substitute if substitute is not None else "",
            "substitute_rank":          substitute_rank,
            "substitute_support_prob":  sub_support_prob,
            "cosine_similarity_to_substitute": sub_cosine,
        })

    return corrected_units, log_rows


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════════

print(f"Loading MiniCheck ({MINICHECK_MODEL_NAME}) ...")
from minicheck.minicheck import MiniCheck

def _estimate_max_model_len(safety_margin: int = 256) -> int:
    max_chars = 0
    for spec in MODEL_SPECS:
        for prompt in prompts_types:
            path = resolve_iter10_path(prompt, spec["key"])
            if not path:
                continue
            try:
                df_scan = pd.read_csv(path)
                aug_map = detect_augmented_columns(df_scan, spec["key"], spec["fuzzy"], K=K_MAX)
                if "Resume" not in df_scan.columns:
                    continue
                for col in aug_map.values():
                    if col not in df_scan.columns:
                        continue
                    for doc, aug in zip(df_scan["Resume"].fillna(""), df_scan[col].fillna("")):
                        pair_len = len(str(doc)) + len(str(aug))
                        if pair_len > max_chars:
                            max_chars = pair_len
            except Exception:
                pass
    max_tokens_est = int(max_chars / 3.5) + safety_margin
    p2 = 512
    while p2 < max_tokens_est and p2 < 8192:
        p2 *= 2
    print(f"  [CTX] max chars={max_chars:,}  est tokens≈{max_tokens_est:,}  "
          f"max_model_len={p2}", flush=True)
    return p2

_is_vllm_model = MINICHECK_MODEL_NAME == "Bespoke-MiniCheck-7B"
if _is_vllm_model:
    _max_model_len = _estimate_max_model_len(safety_margin=256)
    scorer = MiniCheck(model_name=MINICHECK_MODEL_NAME, cache_dir=MINICHECK_CACHE_DIR,
                       max_model_len=_max_model_len, enable_prefix_caching=True)
else:
    scorer = MiniCheck(model_name=MINICHECK_MODEL_NAME, cache_dir=MINICHECK_CACHE_DIR)
print("MiniCheck loaded.", flush=True)

print("Loading all-mpnet-base-v2 ...")
from sentence_transformers import SentenceTransformer
embed_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
print("Embedding model loaded.", flush=True)
_ram("after model load")

# Sanity check
_tp, _prob, _, _ = scorer.score(
    docs=["The sky is blue. The sun is yellow."],
    claims=["The sky is blue."],
)
print(f"MiniCheck sanity: pred={_tp[0]}  prob={_prob[0]:.3f}  (expect 1, ~1.0)", flush=True)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

corr_cache = load_cache(CORR_CACHE_JSON)
completed  = load_progress(PROGRESS_JSON)
total      = len(MODEL_SPECS) * len(prompts_types) * len(dataset_ids)
done       = 0

print(f"\n[MAIN] {total} combinations "
      f"({len(MODEL_SPECS)} models × {len(prompts_types)} prompts × {len(dataset_ids)} datasets)")
print(f"       {len(completed)} already done.")
print(f"       Correction cache: {len(corr_cache):,} entries.")
print(f"       Correction threshold: {CORRECTION_THRESHOLD}\n")

def _cv_id(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8", errors="replace")).hexdigest()[:16]

for spec in MODEL_SPECS:
    mk = spec["key"]
    fz = spec["fuzzy"]
    print(f"\n{'─'*60}", flush=True)
    print(f"  Model: {mk}", flush=True)
    print(f"{'─'*60}", flush=True)

    for prompt in prompts_types:

        # ── Load augmented CSV ─────────────────────────────────────────────────
        path         = resolve_iter10_path(prompt, mk)
        df_full      = None
        aug_map_full = None

        if path:
            try:
                df_full = pd.read_csv(path)
                df_full = ensure_text_cols(df_full)
                aug_map_full = detect_augmented_columns(df_full, mk, fz, K=K_MAX)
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

        for d in dataset_ids:
            done += 1
            pk = progress_key(mk, prompt, d)

            if pk in completed:
                print(f"  [{done:3d}/{total}] SKIP  {pk}", flush=True)
                continue
            if not path:
                print(f"  [{done:3d}/{total}] MISS  {mk}|{prompt}: no CSV found", flush=True)
                continue
            if df_full is None:
                print(f"  [{done:3d}/{total}] SKIP  {pk}: CSV load failed", flush=True)
                continue

            # ── Load phase-1 sentence flags ────────────────────────────────────
            flags_df = load_phase1_flags(mk, prompt, d)
            if flags_df is None:
                print(f"  [{done:3d}/{total}] MISS  {pk}: no phase-1 flags found — "
                      f"run A001 first", flush=True)
                continue

            try:
                # ── Subset augmented CSV to this dataset_id ────────────────────
                if "dataset_id" in df_full.columns:
                    mask   = df_full["dataset_id"] == d
                    df_sub = df_full[mask].copy().reset_index(drop=True)
                    if len(df_sub) == 0:
                        print(f"  [{done:3d}/{total}] MISS  {pk}: dataset_id={d} not in CSV",
                              flush=True)
                        continue
                else:
                    df_sub = df_full.copy().reset_index(drop=True)

                n_rows = len(df_sub)
                print(f"  [{done:3d}/{total}] PROC  {pk}  ({n_rows} rows)", flush=True)

                # Build lookup: (row_idx, k, sent_idx) → support_prob and unit
                # Note: row_idx in flags_df refers to original df_full indexing.
                # We re-index: the flags were saved with row_idx from df_sub
                # (A001 reset_index before saving per-dataset). Use as-is.
                flags_lookup = {}
                for _, frow in flags_df.iterrows():
                    key = (int(frow["row_idx"]), int(frow["k"]), int(frow["sent_idx"]))
                    flags_lookup[key] = {
                        "unit":         str(frow["unit"]),
                        "support_prob": float(frow["support_prob"]),
                    }

                # ── Per-row correction ─────────────────────────────────────────
                all_log_rows         = []
                corrected_col_data   = {k: [] for k in aug_map_full}
                n_flagged_total      = 0
                n_substituted_total  = 0
                n_removed_total      = 0

                for i_row, row in tqdm(
                    df_sub.iterrows(), total=n_rows,
                    desc=f"  correct {pk}", unit="cv", file=sys.stdout
                ):
                    orig_text     = str(row.get("Resume", ""))
                    orig_sents    = segment_original(orig_text)

                    if not orig_sents:
                        # No original sentences: keep augmented as-is for all k
                        for k, col in aug_map_full.items():
                            aug_text  = str(row.get(col, ""))
                            aug_units = segment_augmented(aug_text)
                            corrected_col_data[k].append(" ".join(aug_units))
                        continue

                    # Encode original sentences once per CV
                    orig_embs = embed_model.encode(
                        orig_sents, normalize_embeddings=True, show_progress_bar=False
                    )  # (n_orig, dim)

                    for k, col in aug_map_full.items():
                        aug_text  = str(row.get(col, ""))
                        aug_units = segment_augmented(aug_text)

                        if not aug_units:
                            corrected_col_data[k].append("")
                            continue

                        # Reconstruct support_probs from flags_lookup
                        # If a unit is missing from flags (e.g. segmentation mismatch),
                        # default to supported (1.0) so it is kept unchanged.
                        support_probs = []
                        for s_idx, unit in enumerate(aug_units):
                            entry = flags_lookup.get((i_row, k, s_idx))
                            if entry is not None:
                                support_probs.append(entry["support_prob"])
                            else:
                                support_probs.append(1.0)   # default: keep

                        n_flagged = sum(1 for p in support_probs if p < CORRECTION_THRESHOLD)
                        n_flagged_total += n_flagged

                        corrected_units, log_rows = correct_cv(
                            orig_text      = orig_text,
                            aug_units      = aug_units,
                            support_probs  = support_probs,
                            orig_embeddings= orig_embs,
                            orig_sentences = orig_sents,
                            embed_model    = embed_model,
                            scorer         = scorer,
                            corr_cache     = corr_cache,
                            row_idx        = i_row,
                            cv_id          = _cv_id(orig_text),
                            k              = k,
                        )

                        n_substituted_total += sum(
                            1 for r in log_rows if r["substitute_rank"] >= 0
                        )
                        n_removed_total += sum(
                            1 for r in log_rows if r["substitute_rank"] == -1
                        )

                        corrected_col_data[k].append(" ".join(corrected_units))
                        all_log_rows.extend(log_rows)

                # ── Save correction cache after each (model, prompt, dataset) ──
                save_cache(corr_cache, CORR_CACHE_JSON)

                # ── Save corrected CV CSV ──────────────────────────────────────
                corr_cv_dir = os.path.join(OUT_DIR_PREFIX, prompt, mk)
                os.makedirs(corr_cv_dir, exist_ok=True)
                df_corrected = df_sub.copy()
                for k, col in aug_map_full.items():
                    df_corrected[col] = corrected_col_data[k]
                df_corrected.to_csv(
                    os.path.join(corr_cv_dir, f"cv_iter_10_d{d:02d}.csv"), index=False
                )

                # ── Save correction log ────────────────────────────────────────
                log_dir = os.path.join(OUT_DIR_PREFIX, mk, prompt)
                os.makedirs(log_dir, exist_ok=True)
                pd.DataFrame(all_log_rows).to_csv(
                    os.path.join(log_dir, f"correction_log_d{d:02d}.csv"), index=False
                )

                completed.add(pk)
                save_progress(completed, PROGRESS_JSON)

                pct_sub = (n_substituted_total / n_flagged_total * 100
                           if n_flagged_total else 0.0)
                pct_rem = (n_removed_total / n_flagged_total * 100
                           if n_flagged_total else 0.0)
                print(
                    f"         {pk}  flagged={n_flagged_total}  "
                    f"substituted={n_substituted_total} ({pct_sub:.1f}%)  "
                    f"removed={n_removed_total} ({pct_rem:.1f}%)",
                    flush=True,
                )

                del df_sub, df_corrected, all_log_rows, corrected_col_data
                gc.collect()

            except Exception as e:
                import traceback
                print(f"  [{done:3d}/{total}] ERROR {pk}: {e}", flush=True)
                traceback.print_exc()
                gc.collect()

    gc.collect()
    _ram(f"model {mk} done")


print(f"\n{'='*60}")
print("MINICHECK CORRECTION COMPLETE")
print(f"  Model      : {MINICHECK_MODEL_NAME}")
print(f"  Threshold  : {CORRECTION_THRESHOLD}")
print(f"  Completed  : {len(completed)}/{total} combinations")
print(f"  Output     : {OUT_DIR_PREFIX}/")
print(f"  Cache      : {CORR_CACHE_JSON}  ({len(corr_cache):,} entries)")
print(f"{'='*60}")