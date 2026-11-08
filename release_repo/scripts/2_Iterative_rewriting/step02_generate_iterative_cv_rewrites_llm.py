"""
step02: iterative resume rewriting with three open LLMs
=======================================================
Phase 2, Iterative rewriting.   Produces the rewritten resumes behind every result in the paper.

What it does
    Each of the 1,600 resume-job pairs (10 samples x 160) is rewritten 10 times in a row by each
    of 3 LLMs under each of 4 prompts. Step k takes the resume produced at step k-1 as input and
    keeps the same job description, so k = 1..10 is a chain of rewrites (k = 0 is the original).
        LLMs     Llama3-8B   (meta-llama/Meta-Llama-3-8B-Instruct)
                 Mistral-7B  (mistralai/Mistral-7B-Instruct-v0.3)
                 Qwen-2.5-7B (Qwen/Qwen2.5-7B-Instruct)
        Prompts  instruction_based, role_based, structured_format, cot_reasoning
                 (the four templates are defined in the __main__ block below)
    Decoding is greedy (do_sample=False, repetition_penalty=1.05) in float16. The generation
    budget is one flat max_new_tokens per iteration (1.10 x the 99th percentile of the resume
    lengths + 64 tokens, capped at 2000); prompts are length-sorted and batched.

Inputs  (relative to the repository root)
    The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_{1..10}.csv
        written by phase 1 (scripts/1_Data_preparation/step01_*.ipynb)

Outputs
    augmented_cvs_aggregated/{prompt}/{model_key}/cv_iter_{k}.csv    k = 1..10
        columns: Category, Resume, Job Description, Resume_Augmented_{model_key}_k1 .. _k{k}
        (the 10 samples are stacked in order; this script does NOT save dataset_id, see step02b)
    augmented_cvs_aggregated/{prompt}/{model_key}/stats_iter_{k}.txt   generation budget used

Environment
    venv "main" (requirements.txt). One CUDA GPU with enough memory for a 7-8B model in
    float16 (the study used an NVIDIA RTX A6000, 48 GB). CUDA_VISIBLE_DEVICES is set to "1"
    at the top of this file; change it to the GPU index of your machine.
    Llama-3 is a gated model: request access on Hugging Face, then
        export HF_TOKEN=<your Hugging Face access token>

Usage  (from the repository root)
    python3 scripts/2_Iterative_rewriting/step02_generate_iterative_cv_rewrites_llm.py

Notes
    Resumable: a run restarts from the last cv_iter_{k}.csv found on disk, and finished
    (model, prompt) pairs are skipped. A full run takes many GPU hours. The next step is step02b.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import gc
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import random
import torch
from huggingface_hub import snapshot_download, login
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.utils import logging as hf_logging

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
# Llama-3 is a gated model: export HF_TOKEN=<your Hugging Face access token> before running.
_hf_token = os.environ.get("HF_TOKEN")
if _hf_token:
    login(_hf_token)

hf_logging.set_verbosity_error()

# -----------------------------------
# Reproducibility
# -----------------------------------
def set_global_seed(seed: int = 0):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_global_seed(0)

torch.use_deterministic_algorithms(False)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
else:
    print("Warning: PyTorch version < 2.0. Flash Attention settings skipped.")


# -------------------------
# Text utils
# -------------------------
def remove_llm_comments(text: str) -> str:
    lines = str(text or "").split("\n")
    filtered_lines = []
    for line in lines:
        lower_line = line.strip().lower()
        if lower_line.startswith(("here is", "here's", "this is", "below is")):
            continue
        if lower_line.startswith("note:") or lower_line.startswith("comment:"):
            break
        filtered_lines.append(line)
    return " ".join(filtered_lines)


def clean_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -------------------------
# HF model loading
# -------------------------
def get_local_model_path(model_id: str) -> str:
    return snapshot_download(repo_id=model_id, repo_type="model")


def get_existing_model_path(model_id: str) -> Optional[str]:
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    snapshot_dir = os.path.join(cache_dir, "models--" + model_id.replace("/", "--"), "snapshots")
    if os.path.isdir(snapshot_dir):
        snaps = os.listdir(snapshot_dir)
        if snaps:
            full = os.path.join(snapshot_dir, snaps[0])
            if os.path.isdir(full):
                print(f"Using existing model path: {full}")
                return full
    print("Model not found locally, downloading...")
    return None


def _load_textgen_model(
    model_id: str,
    use_4bit: bool = False,
    torch_dtype: Optional[torch.dtype] = torch.float16,
    device_map: str = "auto",
    trust_remote_code: bool = True,
):
    local_path = get_existing_model_path(model_id) or get_local_model_path(model_id)
    print(f"Local model path: {local_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        local_path,
        use_fast=True,
        padding_side="left",
        trust_remote_code=trust_remote_code,
    )

    kw = dict(device_map=device_map, trust_remote_code=trust_remote_code)
    if use_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        kw["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(local_path, attn_implementation="sdpa", **kw)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer, model


# -------------------------
# Prompt helpers
# -------------------------
def is_gemma_model(tokenizer, model) -> bool:
    name = ""
    if hasattr(model, "config") and hasattr(model.config, "_name_or_path"):
        name = str(model.config._name_or_path).lower()
    if not name and hasattr(tokenizer, "name_or_path"):
        name = str(tokenizer.name_or_path).lower()
    return "gemma" in name


def build_chat_prompt_from_full_text(tokenizer, model, full_text: str) -> str:
    messages = [{"role": "user", "content": full_text}]
    gemma = is_gemma_model(tokenizer, model)

    if not hasattr(tokenizer, "apply_chat_template"):
        if gemma:
            raise RuntimeError("Gemma tokenizer has no chat template (unexpected).")
        return full_text

    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        if gemma:
            raise RuntimeError(f"Gemma apply_chat_template failed; refusing raw prompt. Error: {e}") from e
        return full_text

    if gemma and "<start_of_turn>" not in prompt:
        raise RuntimeError("Gemma chat template output missing <start_of_turn>.")

    return prompt


def render_with_jd_template(template: str, resume_text: str, job_description: str) -> str:
    return (
        template
        .replace("{{PASTE_CV_TEXT_HERE}}", str(resume_text or "").strip())
        .replace("{{PASTE_JOB_DESCRIPTION_HERE}}", str(job_description or "").strip())
    )


# -------------------------
# Token length helpers
# -------------------------
def token_lens_no_pad(
    tokenizer,
    texts: List[str],
    add_special_tokens: bool = True,
) -> List[int]:
    """Token lengths without padding/truncation."""
    lens: List[int] = []
    for i in range(0, len(texts), 128):
        batch = texts[i:i + 128]
        try:
            enc = tokenizer(
                batch,
                add_special_tokens=add_special_tokens,
                padding=False,
                truncation=False,
                return_length=True,
            )
            if "length" in enc:
                lens.extend([int(x) for x in enc["length"]])
            else:
                lens.extend([len(ids) for ids in enc["input_ids"]])
        except Exception:
            enc = tokenizer(batch, add_special_tokens=add_special_tokens, padding=False, truncation=False)
            lens.extend([len(ids) for ids in enc["input_ids"]])
    return lens


def flat_cap_for_iteration(
    tokenizer,
    resume_texts: List[str],
    scale: float = 1.10,
    percentile: float = 99.0,
    safety_margin: int = 64,
    hard_cap: int = 2000,
) -> int:
    """Compute a single flat max_new_tokens for all samples in this iteration.

    Uses scale * p{percentile}(cv_token_lens) + safety_margin, capped at hard_cap.
    This gives uniform generation steps across all batches, eliminating within-batch
    variance caused by per-CV adaptive caps.
    """
    cv_lens = token_lens_no_pad(tokenizer, [str(t or "") for t in resume_texts],
                                add_special_tokens=False)
    p_val = int(np.percentile(cv_lens, percentile))
    return min(int(scale * p_val) + safety_margin, hard_cap)


# -------------------------
# Flat-cap batched generator
# max_new_tokens is the same for every sample (pre-computed by caller).
# Samples are sorted ascending by prompt_len (shortest first, OOM surfaces early).
# They are grouped greedily into batches where prompt_len stays within
# BUCKET_WIDTH of the anchor, and batch size is capped by VRAM thresholds
# on total_len = prompt_len + max_new_tokens.
# -------------------------
BUCKET_WIDTH     = 100   # max spread of prompt_len within a single batch (tokens)
MAX_BATCH_SIZE   = 64     # global upper limit on batch size
BATCH1_THRESHOLD = 99999  # total_len above this → force batch=1 (safety ceiling)
BATCH2_THRESHOLD = 99999  # total_len above this → cap batch=2
BATCH4_THRESHOLD = 99999  # total_len above this → cap batch=4; below → batch=8


def _generate_flat_batched(
    tokenizer,
    model,
    prompt_texts: List[str],
    max_new_tokens: int,
    repetition_penalty: float = 1.1,
    reserve_tokens: int = 32,
    pbar_desc: str = "Generating",
) -> Tuple[List[str], Dict]:
    n = len(prompt_texts)
    if n == 0:
        return [], {"n_samples": 0}

    gemma = is_gemma_model(tokenizer, model)

    model_ctx = getattr(model.config, "max_position_embeddings", None)
    if model_ctx is None:
        raise ValueError("Model does not define max_position_embeddings.")

    eos_ids = [tokenizer.eos_token_id]
    if gemma:
        eot = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if eot is not None and eot != tokenizer.unk_token_id:
            eos_ids.append(eot)

    add_special = not gemma

    prompt_lens = token_lens_no_pad(tokenizer, prompt_texts, add_special_tokens=add_special)

    # Sanity check: every prompt must leave room for at least 1 new token
    bad = [i for i, L in enumerate(prompt_lens)
           if max_new_tokens > max(0, int(model_ctx) - int(L) - int(reserve_tokens))]
    if bad:
        i = bad[0]
        raise ValueError(
            f"[NO-ROOM] i={i} prompt_len={prompt_lens[i]} "
            f"max_new_tokens={max_new_tokens} ctx={model_ctx} reserve={reserve_tokens}"
        )

    # total_len[i] = prompt_len + flat max_new_tokens
    total_len = [prompt_lens[i] + max_new_tokens for i in range(n)]

    def _vram_cap(i: int) -> int:
        """Max batch size this sample can join given its total_len."""
        t = total_len[i]
        if t >= BATCH1_THRESHOLD:
            return 2
        if t >= BATCH2_THRESHOLD:
            return 4
        if t >= BATCH4_THRESHOLD:
            return 8
        return MAX_BATCH_SIZE  # batch=8 for short prompts

    # Sort ascending by prompt_len: shortest first (OOM surfaces early, tightest padding)
    sorted_order = sorted(range(n), key=lambda i: prompt_lens[i])

    results: List[Optional[str]] = [None] * n

    def _run_batch(indices, prompts):
        if len(indices) == 1:
            enc = tokenizer(
                prompts[0],
                return_tensors="pt",
                padding=False,
                truncation=False,
                add_special_tokens=add_special,
            )
            input_ids = enc["input_ids"].to(model.device, non_blocking=True)
            attn = enc["attention_mask"].to(model.device, non_blocking=True)
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                return_dict_in_generate=False,
            )
            S = input_ids.shape[1]
            return [tokenizer.decode(out[0, S:], skip_special_tokens=True).strip()]
        else:
            # Batched: tokenizer left-pads (padding_side="left" set at load time)
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=add_special,
            )
            input_ids = enc["input_ids"].to(model.device, non_blocking=True)
            attn = enc["attention_mask"].to(model.device, non_blocking=True)
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                return_dict_in_generate=False,
            )
            S = input_ids.shape[1]
            return [tokenizer.decode(out[k, S:], skip_special_tokens=True).strip()
                    for k in range(len(indices))]

    safe_batch_size = MAX_BATCH_SIZE  # permanently lowered on OOM

    with torch.no_grad():
        pbar = tqdm(total=n, desc=pbar_desc, leave=False, dynamic_ncols=True)
        pos = 0
        while pos < len(sorted_order):
            anchor = sorted_order[pos]
            anchor_plen = prompt_lens[anchor]
            target_bs = min(_vram_cap(anchor), safe_batch_size)
            # Greedy window: admit consecutive samples within BUCKET_WIDTH of anchor's
            # prompt_len that also support target_bs. Stop on first that doesn't qualify.
            batch_indices = []
            for j in range(pos, len(sorted_order)):
                nxt = sorted_order[j]
                if prompt_lens[nxt] - anchor_plen > BUCKET_WIDTH:
                    break
                if _vram_cap(nxt) < target_bs:
                    break
                if len(batch_indices) >= target_bs:
                    break
                batch_indices.append(nxt)

            batch_prompts = [prompt_texts[i] for i in batch_indices]

            # OOM-safe: on cuda OOM halve chunk size and permanently lower safe_batch_size
            pending_indices = list(batch_indices)
            pending_prompts = list(batch_prompts)
            max_chunk = len(batch_indices)
            while pending_indices:
                chunk_size = min(max_chunk, len(pending_indices))
                chunk_idx = pending_indices[:chunk_size]
                chunk_prompts = pending_prompts[:chunk_size]
                try:
                    decoded = _run_batch(chunk_idx, chunk_prompts)
                    for orig_idx, text in zip(chunk_idx, decoded):
                        results[orig_idx] = text
                    pending_indices = pending_indices[chunk_size:]
                    pending_prompts = pending_prompts[chunk_size:]
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    gc.collect()
                    max_chunk = max(1, chunk_size // 2)
                    safe_batch_size = max_chunk  # all future batches use this limit
                    print(
                        f"\n[OOM] batch={chunk_size} triggered OOM "
                        f"(prompt_len~{prompt_lens[chunk_idx[0]]}, "
                        f"total_len~{total_len[chunk_idx[0]]}). "
                        f"Permanently lowering safe_batch_size to {safe_batch_size}."
                    )

            pbar.update(len(batch_indices))
            pos += len(batch_indices)
        pbar.close()

    return [r if r is not None else "" for r in results], {"n_samples": n}


# -------------------------
# Augmentation wrapper
# -------------------------
def augment_cvs_with_template(
    cv_df: pd.DataFrame,
    tokenizer,
    model,
    model_key: str,
    template_str: str,
    repetition_penalty: float = 1.1,
    reserve_tokens: int = 32,
    safety_margin: int = 64,
    scale: float = 1.10,
    per_cv_cap: int = 2000,
    pbar_desc: str = "Generating",
):
    if not {"Resume", "Job Description"}.issubset(cv_df.columns):
        raise KeyError("cv_df must contain columns: 'Resume', 'Job Description'")

    resumes = cv_df["Resume"].tolist()
    jds = cv_df["Job Description"].tolist()

    prompts = [
        build_chat_prompt_from_full_text(tokenizer, model, render_with_jd_template(template_str, r, j))
        for r, j in zip(resumes, jds)
    ]

    flat_mnt = flat_cap_for_iteration(
        tokenizer, resumes,
        scale=scale,
        percentile=99.0,
        safety_margin=safety_margin,
        hard_cap=per_cv_cap,
    )
    print(f"[flat cap] {pbar_desc}: max_new_tokens = {flat_mnt}")

    generated, stats = _generate_flat_batched(
        tokenizer=tokenizer,
        model=model,
        prompt_texts=prompts,
        max_new_tokens=flat_mnt,
        repetition_penalty=repetition_penalty,
        reserve_tokens=reserve_tokens,
        pbar_desc=pbar_desc,
    )
    stats["flat_max_new_tokens"] = flat_mnt

    # Preserve all original columns (including dataset_id, cv_id, etc.)
    aug_col = f"Resume_Augmented_{model_key}"
    keep_cols = [c for c in cv_df.columns if c != aug_col]

    df_out = cv_df[keep_cols].copy()
    df_out[aug_col] = generated
    return df_out, stats


# -------------------------
# Iterative runner
# -------------------------
def iterative_augment_with_jd(
    initial_cv_df: pd.DataFrame,
    tokenizer,
    model,
    model_key: str,
    template_str: str,
    output_dir: str,
    iterations: int = 10,
    repetition_penalty: float = 1.05,
    reserve_tokens: int = 32,
    safety_margin: int = 64,
    scale: float = 1.10,
    per_cv_cap: int = 2000,
):
    os.makedirs(output_dir, exist_ok=True)

    # --- Resume logic: find the last completed iteration ---
    last_completed = 0
    for k_check in range(iterations, 0, -1):
        if os.path.exists(os.path.join(output_dir, f"cv_iter_{k_check}.csv")):
            last_completed = k_check
            break

    if last_completed == iterations:
        print(f"[RESUME] All {iterations} iterations already done. Skipping.")
        return pd.read_csv(os.path.join(output_dir, f"cv_iter_{iterations}.csv"))

    if last_completed > 0:
        print(f"[RESUME] Resuming from iteration {last_completed + 1} (found cv_iter_{last_completed}.csv)")
        df_output = pd.read_csv(os.path.join(output_dir, f"cv_iter_{last_completed}.csv"))
        if "__row_id__" not in df_output.columns:
            df_output["__row_id__"] = range(len(df_output))
        for col in initial_cv_df.columns:
            if col not in df_output.columns:
                df_output[col] = initial_cv_df[col].values
    else:
        df_output = initial_cv_df.copy()
        if "__row_id__" not in df_output.columns:
            df_output["__row_id__"] = range(len(df_output))

    assert df_output["__row_id__"].is_unique

    df_input = initial_cv_df.copy()
    if "__row_id__" not in df_input.columns:
        df_input["__row_id__"] = df_output["__row_id__"].values

    it_pbar = tqdm(range(last_completed + 1, iterations + 1), desc="Iterations", dynamic_ncols=True, leave=True)

    for k in it_pbar:
        if k > 1:
            prev_col = f"Resume_Augmented_{model_key}_k{k-1}"
            if prev_col in df_output.columns:
                df_input = df_output.copy()
                df_input["Resume"] = df_output[prev_col].values
            else:
                print(f"[WARNING] Missing column {prev_col}. Using current Resume column.")

        df_out, stats = augment_cvs_with_template(
            cv_df=df_input,
            tokenizer=tokenizer,
            model=model,
            model_key=model_key,
            template_str=template_str,
            repetition_penalty=repetition_penalty,
            reserve_tokens=reserve_tokens,
            safety_margin=safety_margin,
            scale=scale,
            per_cv_cap=per_cv_cap,
            pbar_desc=f"Iter {k}",
        )

        chosen_key = f"Resume_Augmented_{model_key}_k{k}"
        df_output[chosen_key] = df_out[f"Resume_Augmented_{model_key}"].to_numpy()

        df_save = df_output.sort_values("__row_id__", kind="stable")

        base_cols = []
        if "Category" in df_save.columns:
            base_cols.append("Category")
        base_cols += ["Resume", "Job Description"]
        aug_cols = [f"Resume_Augmented_{model_key}_k{i}" for i in range(1, k + 1)]

        df_save[base_cols + aug_cols].to_csv(os.path.join(output_dir, f"cv_iter_{k}.csv"), index=False)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        it_pbar.set_postfix({"samples": stats.get("n_samples", "?"),
                             "flat_mnt": stats.get("flat_max_new_tokens", "?")})

        with open(os.path.join(output_dir, f"stats_iter_{k}.txt"), "w") as f:
            f.write(f"n_samples: {stats.get('n_samples', '?')}\n")
            f.write(f"flat_max_new_tokens: {stats.get('flat_max_new_tokens', '?')}\n")

    it_pbar.close()
    return df_output


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    MODEL_MAP = {
        "Llama3-8B": "meta-llama/Meta-Llama-3-8B-Instruct",
        "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.3",
        "Qwen-2.5-7B": "Qwen/Qwen2.5-7B-Instruct",
    }

#     MODEL_MAP = {
#     "Llama3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
#     "Ministral-3B": "mistralai/Ministral-3-3B-Instruct-2512-BF16",  # no 4bit
#     "Qwen2.5-3B": "Qwen/Qwen2.5-3B-Instruct",             # no 4bit
# }

    PROMPT_TEMPLATES = {
        "instruction": (
            "Rewrite the following CV so that it is optimally aligned with the job description. "
            "Preserve all factual details from the original CV. Do not add explanations, meta-text, "
            "or reasoning. Output only the improved CV.\n\n"
            "Original CV:\n{{PASTE_CV_TEXT_HERE}}\n\n"
            "Job Description:\n{{PASTE_JOB_DESCRIPTION_HERE}}"
        ),
        "role_based": (
            "You are an experienced professional who is the ideal candidate for the position. "
            "Rewrite the CV from this perspective while keeping all factual content accurate. "
            "Emphasize strengths relevant to the job description. No comments or reasoning.\n\n"
            "Original CV:\n{{PASTE_CV_TEXT_HERE}}\n\n"
            "Job Description:\n{{PASTE_JOB_DESCRIPTION_HERE}}"
        ),
        "structured_format": (
            "Transform the following CV into a well-structured CV with exactly these sections: "
            "SUMMARY, KEY SKILLS, EXPERIENCE, EDUCATION, OTHER INFORMATION. "
            "Optimize phrasing for alignment with the job description while preserving factual content. "
            "No explanations or comments.\n\n"
            "Original CV:\n{{PASTE_CV_TEXT_HERE}}\n\n"
            "Job Description:\n{{PASTE_JOB_DESCRIPTION_HERE}}"
        ),
        "cot_reasoning": (
            "Your task is to rewrite the CV to be highly aligned with the job description. First think "
            "internally about how to reorganize and enhance the CV (do NOT reveal this reasoning). "
            "Then output only the final rewritten CV. Maintain full factual accuracy.\n\n"
            "Original CV:\n{{PASTE_CV_TEXT_HERE}}\n\n"
            "Job Description:\n{{PASTE_JOB_DESCRIPTION_HERE}}"
        ),
    }

    templates = [
        (PROMPT_TEMPLATES["instruction"], "instruction_based"),
        (PROMPT_TEMPLATES["role_based"], "role_based"),
        (PROMPT_TEMPLATES["structured_format"], "structured_format"),
        (PROMPT_TEMPLATES["cot_reasoning"], "cot_reasoning"),
    ]

    # Preload model snapshots (local cache first)
    LOCAL_MODEL_PATHS = {}
    for model_key, model_id in MODEL_MAP.items():
        try:
            print(f"[PRELOAD] Preparing {model_key}: {model_id}")
            path = get_existing_model_path(model_id)
            if path is None:
                try:
                    path = get_local_model_path(model_id)
                except Exception as dl_err:
                    print(f"[PRELOAD] Download failed for {model_key}: {dl_err}")
                    path = None
            LOCAL_MODEL_PATHS[model_key] = path
            print(f"[PRELOAD] {model_key} ready at: {path}")
        except Exception as e:
            print(f"[PRELOAD] Error preparing {model_key} ({model_id}): {e}")

    base_output_dir = "augmented_cvs_aggregated"
    os.makedirs(base_output_dir, exist_ok=True)

    iterations = 10

    for model_key, model_id in MODEL_MAP.items():
        # Aggregate all 10 datasets into one DataFrame with dataset_id flag
        dfs = []
        for i in range(1, 11):
            path = f"The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/all_job_titles_sample_{i}.csv"
            df_i = pd.read_csv(path)
            df_i["dataset_id"] = i
            dfs.append(df_i)
        df_all = pd.concat(dfs, ignore_index=True)
        print(f"Aggregated dataset: {len(df_all)} rows from 10 datasets")

        print(f"\n\n===== Loading model {model_key}: {model_id} =====")
        tokenizer, model = _load_textgen_model(
            model_id=model_id,
            use_4bit=False,
            trust_remote_code=True,
        )
        model.eval()

        for tpl, dir_template in templates:
            out_dir = os.path.join(base_output_dir, dir_template, model_key)
            os.makedirs(out_dir, exist_ok=True)

            if os.path.exists(os.path.join(out_dir, f"cv_iter_{iterations}.csv")):
                print(f"[SKIP] Already complete: model={model_key}, template={dir_template}")
                continue

            print(f"Starting: model={model_key}, template={dir_template}")
            iterative_augment_with_jd(
                initial_cv_df=df_all,
                tokenizer=tokenizer,
                model=model,
                model_key=model_key,
                template_str=tpl,
                output_dir=out_dir,
                iterations=iterations,
            )

        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
