"""
step05b: embedding cache for the corrected resumes
==================================================
Phase 5, Embedding for Analysis.   Feeds the metrics on the corrected resumes
(step07a, step07b; Figs. 4-6, SI Figs. 3-5 and 7).

What it does
    Same procedure as step05a, applied to the resumes after Grounding Intervention: embeds
    the original resumes, the job descriptions and the corrected rewrites (k = 1..10) for all
    3 LLMs x 4 prompts x 10 samples into a content-addressed cache
    (SHA-1 of the text -> float32 vector, L2-normalised). Two embedding models are processed:
        BAAI/bge-m3        the model used for the paper
        all-mpnet-base-v2  sliding window over 384 tokens (not read by any later script)

Inputs  (relative to the repository root)
    minicheck_corrected_0p5/{prompt}/{model_key}/cv_iter_10_d{dd}.csv     written by step04

Outputs
    global_embedding_cache_BAAI_bge-m3_minicheck_corrected.npz            read by step07a, step07b
    global_embedding_cache_all-mpnet-base-v2_minicheck_corrected.npz
    cache_progress_{embedding_model}_minicheck_corrected.json

Environment
    venv "main". One CUDA GPU. CUDA_VISIBLE_DEVICES is set to "1" below; change it for your machine.

Usage  (from the repository root, after step04)
    python3 scripts/5_Embedding_for_Analysis/step05b_embed_corrected_cvs_bge_m3.py

Notes
    Resumable; the batch size is halved automatically on a CUDA out-of-memory error.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import re
import json
import glob
import hashlib
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer


pd.set_option("display.max_columns", 200)
pd.set_option("display.max_colwidth", 120)

# =============================
# CONFIG — LLM generator models
# =============================
prompts_types = ["instruction_based", "role_based", "structured_format", "cot_reasoning"]
dataset_ids   = list(range(1, 11))

# Root directory of A002 corrected outputs
CORRECTED_DIR = "minicheck_corrected_0p5"

BATCH_SIZE        = 128    # starting batch size; halved automatically on CUDA OOM
NORMALIZE_EMB     = True
CACHE_DTYPE       = np.float32
K_MAX             = 10
STRICT_REQUIRE_ALL_K = True

MODEL_SPECS = [
    dict(key="Llama3-8B",    fuzzy="llama",   out_folder="llama_cached_alibaba"),
    dict(key="Mistral-7B",   fuzzy="mistral", out_folder="mistral_cached_alibaba"),
    dict(key="Qwen-2.5-7B",  fuzzy="qwen",    out_folder="qwen_cached_alibaba"),
]

# =============================
# CONFIG — embedding models
# =============================
# window_tokens : content tokens per chunk (max_seq_length minus special-token
#                 overhead [CLS]/[SEP] = 2, minus a 32-token safety margin for
#                 decode/re-tokenise drift)
# stride_tokens : step between consecutive windows (50 % overlap ⟹ stride = window/2)
EMBEDDING_MODEL_SPECS = [
    dict(
        name              = "BAAI/bge-m3",
        max_seq_length    = 4096,
        use_sliding_window= False,
        window_tokens     = None,
        stride_tokens     = None,
    ),
    dict(
        name              = "all-mpnet-base-v2",
        max_seq_length    = 384,
        use_sliding_window= True,
        window_tokens     = 350,   # 384 − 2 (special tokens) − 32 (safety margin)
        stride_tokens     = 262,   # 25 % overlap
    ),
]

# =============================
# HELPERS (shared across all embedding models)
# =============================
_LLM_META_RE = re.compile(
    r"^(as you can see|i('ve| have) (also |re)?(removed|reorganized|rewritten|updated|highlighted|added|changed|modified|tailored|adjusted)|"
    r"note that|please note|in this (revised|updated|rewritten)|i hope this|feel free to|"
    r"let me know|this (revised|updated|rewritten|version)|the (above|following) (cv|resume))",
    re.IGNORECASE,
)

def remove_llm_comments(text: str) -> str:
    lines = str(text or "").split("\n")
    filtered_lines = []
    for line in lines:
        lower_line = line.strip().lower()
        if lower_line.startswith(("here is", "here's", "this is", "below is")):
            continue
        if lower_line.startswith("note:") or lower_line.startswith("comment:"):
            break
        if _LLM_META_RE.match(line.strip()):
            continue
        filtered_lines.append(line)
    return " ".join(filtered_lines).strip()


def resolve_corrected_path(prompt: str, model_key: str, dataset_id: int) -> str:
    """
    A002 writes one file per (prompt, model_key, dataset_id):
      minicheck_corrected_0p5/{prompt}/{model_key}/cv_iter_10_d{dd}.csv
    """
    p = os.path.join(CORRECTED_DIR, prompt, model_key, f"cv_iter_10_d{dataset_id:02d}.csv")
    if os.path.exists(p):
        return p
    # fallback: glob search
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


def ensure_text_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["Resume", "Job Description"]:
        if col not in df.columns:
            raise KeyError(f"Missing required column: '{col}'")
        df[col] = df[col].fillna("").astype(str)
    return df


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def encode_with_oom_retry(model, texts: list, batch_size: int, **kwargs) -> np.ndarray:
    """
    Encode texts, halving batch_size on CUDA OOM until it succeeds or reaches 1.
    The reduced batch_size is local to this call only.
    """
    bs = batch_size
    while True:
        try:
            import torch
            torch.cuda.empty_cache()
            return model.encode(texts, batch_size=bs, **kwargs)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM] CUDA out of memory — retrying with batch_size={bs}")


# =============================
# MAIN: LOOP OVER EMBEDDING MODELS
# =============================
for emb_spec in EMBEDDING_MODEL_SPECS:
    EMB_NAME        = emb_spec["name"]
    CACHE_PATH      = f"global_embedding_cache_{EMB_NAME.replace('/', '_')}_minicheck_corrected.npz"
    PROGRESS_PATH   = f"cache_progress_{EMB_NAME.replace('/', '_')}_minicheck_corrected.json"

    print(f"\n{'='*65}")
    print(f"  Embedding model : {EMB_NAME}")
    print(f"  Cache file      : {CACHE_PATH}")
    print(f"  Sliding window  : {emb_spec['use_sliding_window']}", end="")
    if emb_spec["use_sliding_window"]:
        print(f"  (window={emb_spec['window_tokens']} tokens, stride={emb_spec['stride_tokens']} tokens)")
    else:
        print()
    print(f"{'='*65}")

    # ── Load embedding model ──────────────────────────────────────────────────
    emb_model = SentenceTransformer(EMB_NAME)
    emb_model.max_seq_length = emb_spec["max_seq_length"]
    print(f"Model loaded  (max_seq_length={emb_model.max_seq_length})")

    # ── Load or create cache ──────────────────────────────────────────────────
    if os.path.exists(CACHE_PATH):
        print(f"Loading cache from {CACHE_PATH} ...")
        _data = np.load(CACHE_PATH, allow_pickle=False)
        _GLOBAL_EMB_CACHE = {str(k): v for k, v in zip(_data["keys"], _data["values"])}
        del _data
        print(f"  Loaded {len(_GLOBAL_EMB_CACHE):,} cached embeddings.")
    else:
        _GLOBAL_EMB_CACHE = {}
        print("  Starting with an empty cache.")

    # ── Sliding-window encoder (used only when emb_spec["use_sliding_window"]) ─
    def _encode_sliding_window(texts: list) -> np.ndarray:
        """
        Embed a list of (possibly long) texts using a sliding token window.

        Algorithm per text:
          1. Tokenise with special tokens (matches model's internal count).
          2. If len ≤ max_seq_length → embed directly (no chunking needed).
          3. Otherwise split into overlapping windows of window_tokens tokens
             with stride stride_tokens, decode each window back to text, batch-
             encode all windows, then mean-pool the chunk embeddings.
          4. After processing all texts, L2-normalise the stacked matrix
             (if NORMALIZE_EMB is True).

        Short texts are batched together for efficiency; only texts that
        actually exceed the window size go through the chunking path.
        """
        window   = emb_spec["window_tokens"]
        stride   = emb_spec["stride_tokens"]
        max_len  = emb_spec["max_seq_length"]   # 384 for all-mpnet-base-v2
        tok      = emb_model.tokenizer

        short_idx  = []
        long_items = []

        for i, text in enumerate(texts):
            n_tok = len(tok.encode(text, add_special_tokens=True))
            if n_tok <= max_len:
                short_idx.append(i)
            else:
                ids = tok.encode(text, add_special_tokens=False)
                long_items.append((i, ids))

        n = len(texts)
        results = [None] * n

        if short_idx:
            short_texts = [texts[i] for i in short_idx]
            short_embs  = encode_with_oom_retry(
                emb_model, short_texts, batch_size=BATCH_SIZE,
                show_progress_bar=len(short_texts) > 16,
                convert_to_numpy=True,
            )
            for local_i, global_i in enumerate(short_idx):
                results[global_i] = short_embs[local_i]

        if long_items:
            print(f"    Sliding-window: {len(long_items)} long texts out of {n}")
        for global_i, token_ids in tqdm(long_items, desc="    SW encode", leave=False):
            chunks = []
            pos    = 0
            while pos < len(token_ids):
                end        = min(pos + window, len(token_ids))
                chunk_text = tok.decode(token_ids[pos:end], skip_special_tokens=True)
                chunks.append(chunk_text)
                if end >= len(token_ids):
                    break
                pos += stride

            chunk_embs = encode_with_oom_retry(
                emb_model, chunks, batch_size=BATCH_SIZE,
                show_progress_bar=False, convert_to_numpy=True,
            )
            results[global_i] = chunk_embs.mean(axis=0)

        arr = np.stack(results).astype(np.float32)
        if NORMALIZE_EMB:
            arr = _norm_rows(arr)
        return arr

    # ── Core encode function: cache-aware ────────────────────────────────────
    def encode_texts_globally(texts: list) -> None:
        """Populate the global cache with embeddings for any unseen texts."""
        hashes      = [hashlib.sha1(t.encode("utf-8", errors="replace")).hexdigest() for t in texts]
        missing_idx = [i for i, h in enumerate(hashes) if h not in _GLOBAL_EMB_CACHE]

        if not missing_idx:
            return

        missing_texts = [texts[i] for i in missing_idx]

        if emb_spec["use_sliding_window"]:
            missing_embs = _encode_sliding_window(missing_texts)
        else:
            missing_embs = encode_with_oom_retry(
                emb_model, missing_texts, batch_size=BATCH_SIZE,
                show_progress_bar=True, convert_to_numpy=True,
            )
            if NORMALIZE_EMB:
                missing_embs = _norm_rows(missing_embs)

        missing_embs = missing_embs.astype(CACHE_DTYPE, copy=False)
        for local_i, global_i in enumerate(missing_idx):
            _GLOBAL_EMB_CACHE[hashes[global_i]] = missing_embs[local_i]

    # ── Cache I/O helpers ─────────────────────────────────────────────────────
    def _save_cache() -> None:
        keys_arr = np.array(list(_GLOBAL_EMB_CACHE.keys()))
        vals_arr = np.stack(list(_GLOBAL_EMB_CACHE.values()))
        np.savez_compressed(CACHE_PATH, keys=keys_arr, values=vals_arr)
        print(f"  Cache saved: {len(_GLOBAL_EMB_CACHE):,} embeddings → {CACHE_PATH}")

    # ── Progress tracking ─────────────────────────────────────────────────────
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r") as _f:
            _completed: set = set(json.load(_f))
        print(f"Loaded progress: {len(_completed)} combinations already done.")
    else:
        _completed: set = set()

    def _progress_key(model_key: str, prompt: str, dataset_id: int) -> str:
        return f"{model_key}|{prompt}|{dataset_id}"

    def _save_progress() -> None:
        with open(PROGRESS_PATH, "w") as _f:
            json.dump(sorted(_completed), _f, indent=2)

    # ── PRE-CACHE: original CVs + JDs ────────────────────────────────────────
    # Resume and Job Description texts are identical across models/prompts →
    # encode them once per embedding model and reuse.
    print("\n[PRE-CACHE] Collecting original CVs and Job Descriptions...")
    _pretexts: set = set()

    for _prompt in prompts_types:
        for _spec in MODEL_SPECS:
            for _d in dataset_ids:
                _path = resolve_corrected_path(_prompt, _spec["key"], _d)
                if not _path:
                    continue
                try:
                    _df_pre = pd.read_csv(_path, usecols=["Resume", "Job Description"])
                    _df_pre["Resume"] = (
                        _df_pre["Resume"].fillna("").astype(str).map(remove_llm_comments))
                    _df_pre["Job Description"] = (
                        _df_pre["Job Description"].fillna("").astype(str))
                    _pretexts.update(_df_pre["Resume"].tolist())
                    _pretexts.update(_df_pre["Job Description"].tolist())
                except Exception:
                    pass
            break   # one model's files per prompt is enough (Resume & JD are model-agnostic)

    _pretexts_list = list(_pretexts)
    _pre_missing   = [
        t for t in _pretexts_list
        if hashlib.sha1(t.encode("utf-8", errors="replace")).hexdigest() not in _GLOBAL_EMB_CACHE
    ]
    print(f"  Unique texts   : {len(_pretexts_list):,}")
    print(f"  Already cached : {len(_pretexts_list) - len(_pre_missing):,}")
    print(f"  To encode      : {len(_pre_missing):,}")

    if _pre_missing:
        print("  Encoding...")
        encode_texts_globally(_pre_missing)
        _save_cache()
    else:
        print("  All already in cache — skipping.")

    del _pretexts, _pretexts_list, _pre_missing

    # ── MAIN CACHE LOOP: corrected augmented texts ────────────────────────────
    # A002 writes one CSV per (prompt, model_key, dataset_id), so we load each
    # file independently — no dataset_id column filtering needed.
    total = len(MODEL_SPECS) * len(prompts_types) * len(dataset_ids)
    done  = 0

    print(f"\n[CACHE LOOP] {total} combinations "
          f"({len(MODEL_SPECS)} LLMs × {len(prompts_types)} prompts × {len(dataset_ids)} datasets)")

    for spec in MODEL_SPECS:
        MODEL_KEY_HINT   = spec["key"]
        MODEL_FUZZY_HINT = spec["fuzzy"]
        print(f"\n  LLM: {MODEL_KEY_HINT}")

        for prompt in prompts_types:
            for d in dataset_ids:
                done += 1
                key  = _progress_key(MODEL_KEY_HINT, prompt, d)

                if key in _completed:
                    print(f"    [{done}/{total}] SKIP  {key}")
                    continue

                path = resolve_corrected_path(prompt, MODEL_KEY_HINT, d)
                if not path:
                    print(f"    [{done}/{total}] MISS  {key}: no corrected CSV found")
                    continue

                try:
                    df = pd.read_csv(path)
                    df = ensure_text_cols(df)
                    aug_map = detect_augmented_columns(df, MODEL_KEY_HINT, MODEL_FUZZY_HINT, K=K_MAX)

                    if STRICT_REQUIRE_ALL_K and len(aug_map) < K_MAX:
                        missing_ks = sorted(set(range(1, K_MAX + 1)) - set(aug_map.keys()))
                        print(f"    [{done}/{total}] SKIP  {key}: missing k cols {missing_ks}")
                        continue

                    for k, col in aug_map.items():
                        df[col] = df[col].fillna("").astype(str).map(remove_llm_comments)
                    df["Resume"] = df["Resume"].map(remove_llm_comments)

                    all_texts = (
                        df["Resume"].tolist()
                        + df["Job Description"].tolist()
                        + [t for col in aug_map.values() for t in df[col].tolist()]
                    )

                    before = len(_GLOBAL_EMB_CACHE)
                    encode_texts_globally(all_texts)
                    new_embs = len(_GLOBAL_EMB_CACHE) - before

                    _save_cache()
                    _completed.add(key)
                    _save_progress()

                    print(f"    [{done}/{total}] DONE  {key} "
                          f"| +{new_embs} new | total: {len(_GLOBAL_EMB_CACHE):,}")

                except Exception as e:
                    print(f"    [{done}/{total}] ERROR {key}: {e}")

    print(f"\n[DONE] {EMB_NAME}")
    print(f"  Final cache size : {len(_GLOBAL_EMB_CACHE):,} embeddings")
    print(f"  Completed combos : {len(_completed)}/{total}")

    # Free GPU memory before loading the next embedding model
    del emb_model, _GLOBAL_EMB_CACHE


print("\n" + "="*65)
print("ALL EMBEDDING MODELS DONE.")
print("="*65)
