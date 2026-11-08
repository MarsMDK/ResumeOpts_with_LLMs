<h1 align="center">Rewriting resumes with large language models<br>reshuffles top candidates even after<br>removing unsupported content</h1>

<p align="center">
  <em>Code for the paper and its Supplementary Information</em>
</p>

<p align="center">
  <img alt="Python 3.11 and 3.12" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue">
  <img alt="Pipeline: 7 phases" src="https://img.shields.io/badge/pipeline-7%20phases-informational">
  <img alt="Models: Llama-3-8B, Mistral-7B, Qwen2.5-7B" src="https://img.shields.io/badge/LLMs-Llama--3%20%7C%20Mistral%20%7C%20Qwen2.5-orange">
  <img alt="Grounding check: Bespoke-MiniCheck-7B" src="https://img.shields.io/badge/grounding-Bespoke--MiniCheck--7B-green">
  <img alt="Licence: to be added" src="https://img.shields.io/badge/licence-to%20be%20added-lightgrey">
</p>

<p align="center">
  <img src="docs/images/fig2_pipeline.png" alt="Pipeline: candidates are rewritten iteratively by an LLM, then checked by Grounding Verification and corrected by Grounding Intervention" width="100%">
</p>

This repository contains the code that produces every figure, table and statistic reported in the paper and in its Supplementary Information (SI).
Job seekers rewrite their resumes with LLMs to match a job posting. We rewrite resumes iteratively, check every sentence against the original resume,
remove or replace what is unsupported, and measure what changes in similarity-based screening.

<p align="center">
  <img src="docs/images/fig1_resume_example.png" alt="Example: original resume, LLM rewriting, optimized resume and job posting" width="85%">
</p>

## The pipeline in seven phases

```mermaid
flowchart LR
    P1["<b>1 Data preparation</b><br/>step01"] --> P2["<b>2 Iterative rewriting</b><br/>step02<br/>3 LLMs x 4 prompts x 10 steps"]
    P2 --> P3["<b>3 Grounding Verification</b><br/>step03<br/>MiniCheck support score"]
    P3 --> P4["<b>4 Grounding Intervention</b><br/>step04<br/>replace or drop"]
    P2 --> P5
    P4 --> P5["<b>5 Embedding for Analysis</b><br/>step05a, step05b<br/>BGE-M3"]
    P5 --> P6["<b>6 Quantitative Analysis</b><br/>step06a to step09<br/>metrics and figures"]
    P6 --> P7["<b>7 Hypothesis Tests</b><br/>step10<br/>Wilcoxon, k=0 vs k=10"]
    classDef mc fill:#e8f5e9,stroke:#2e7d32;
    class P3,P4 mc;
```

Green phases run in the `minicheck` environment, all others in the `main` environment (see [Installation](#installation)).

| # | Phase | What happens | Script folder |
|---|---|---|---|
| 1 | **Data preparation** | Builds 10 samples of 20 pre-ChatGPT resumes for each of 8 occupations, with one fixed job posting per occupation | `scripts/1_Data_preparation/` |
| 2 | **Iterative rewriting** | Rewrites every resume 10 times in a row with 3 LLMs (Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct) and 4 prompts, greedy decoding, fp16 | `scripts/2_Iterative_rewriting/` |
| 3 | **Grounding Verification** | Bespoke-MiniCheck-7B scores each sentence of a rewritten resume against the original resume (threshold 0.5; 0.4 and 0.6 for the SI sweep) | `scripts/3_Grounding_Verification/` |
| 4 | **Grounding Intervention** | Each unsupported sentence is replaced by the most similar sentence of the original resume (conditions in the SI algorithm) or dropped | `scripts/4_Grounding_Intervention/` |
| 5 | **Embedding for Analysis** | Embeds original, rewritten and corrected resumes and the job postings with BGE-M3 | `scripts/5_Embedding_for_Analysis/` |
| 6 | **Quantitative Analysis** | Resume-job similarity, similarity to the original, within-pool similarity, top-5 selection, MTLD, RTTR, perplexity and unsupported rate, for raw and corrected resumes; draws the figures | `scripts/6_Quantitative_Analysis/` |
| 7 | **Hypothesis Tests** | Paired Wilcoxon tests, k = 0 vs. k = 10 (98 tests) | `scripts/7_Hypothesis_Tests/` |

## Repository layout

```
.
├── README.md
├── requirements.txt              environment "main"
├── requirements-minicheck.txt    environment "minicheck" (phases 3 and 4)
├── docs/images/                  figures shown in this README
├── figure_assets/                textless icon images used by Fig. 1 and Fig. 2
└── scripts/
    ├── 1_Data_preparation/             step01  (notebook), samples_ids.csv
    ├── 2_Iterative_rewriting/          step02, step02b
    ├── 3_Grounding_Verification/       step03
    ├── 4_Grounding_Intervention/       step04
    ├── 5_Embedding_for_Analysis/       step05a, step05b
    ├── 6_Quantitative_Analysis/        step06a, step06b, step07a, step07b, step08, step09
    ├── 7_Hypothesis_Tests/             step10
    └── Figures_and_dataset_summaries/  fig1, fig2, suppfig2, suppstats
```

Data folders are created next to `scripts/`, in the repository root. Always run the scripts **from the repository root**:
`python3 scripts/<phase folder>/<name>.py`.

Every script starts with a docstring that states what it does, its inputs and outputs (with the step that writes each input), the environment it needs and how to run it; the notebook `step01` has the same information in its first cell. Read the docstring before running a step.

## Quick start

No data and no GPU are needed to redraw Fig. 1 and Fig. 2:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 scripts/Figures_and_dataset_summaries/fig1_resume_example.py --style clean   # Fig. 1  -> figures_out/
python3 scripts/Figures_and_dataset_summaries/fig2_pipeline.py --no-model            # Fig. 2  -> figures_out/
```

## From paper item to script

| Paper item | Script | Needs |
|---|---|---|
| Fig. 1 | `Figures_and_dataset_summaries/fig1_resume_example.py --style clean` | `figure_assets/` only |
| Fig. 2 | `Figures_and_dataset_summaries/fig2_pipeline.py --no-model` | `figure_assets/` only |
| Figs. 3-6 | `6_Quantitative_Analysis/step09_main_figures_3_to_6.py` | metric tables from `step06a`, `step06b`, `step07a` |
| All "p < 0.05" statements | `7_Hypothesis_Tests/step10_wilcoxon_tests_k0_vs_k10.py` | the same metric tables |
| Unsupported rate, SI Fig. 1 | `6_Quantitative_Analysis/step08_unsupported_rate_and_supp_fig1.py` | output of `step03` |
| SI Figs. 3-5 | `6_Quantitative_Analysis/step07a_corrected_metrics_and_supp_figs3to5.py` | corrected resumes and embeddings |
| SI Fig. 6 | `6_Quantitative_Analysis/step06a_raw_metrics_table_and_supp_fig6.py` | raw resumes and embeddings |
| SI Fig. 7 | `6_Quantitative_Analysis/step07b_corrected_metrics_legacy_supp_fig7.py` | corrected resumes and embeddings |
| SI Fig. 2 | `Figures_and_dataset_summaries/suppfig2_cvs_per_job_position.py` | `C4_output/exact_title_matches.csv`, written by `step01` (title-matching section) |
| SI token-length table | `Figures_and_dataset_summaries/suppstats_dataset_token_lengths.py` | the 10 sampled datasets |

<details>
<summary><b>All scripts, phase by phase</b></summary>

| Phase | Script | What it does | Paper item |
|---|---|---|---|
| 1. Data preparation | `1_Data_preparation/step01_build_datasets_from_raw_kaggle_data.ipynb` | Filters the raw resumes and postings (pre-ChatGPT, <= 2000 words, role vocabulary, >= 90 resumes per role) and draws the 10 samples | Datasets, SI data description |
| 2. Iterative rewriting | `2_Iterative_rewriting/step02_generate_iterative_cv_rewrites_llm.py` | 10 rewriting steps, 3 LLMs x 4 prompts (GPU) | All results |
| 2. Iterative rewriting | `2_Iterative_rewriting/step02b_patch_dataset_id.py` | Adds the `dataset_id` column, which `step02` does not save and `step03` needs; run once after `step02` | none (link between phases 2 and 3) |
| 3. Grounding Verification | `3_Grounding_Verification/step03_grounding_verification_minicheck.py` | MiniCheck support score for every sentence (GPU) | Grounding Verification, unsupported rate, SI threshold sweep |
| 4. Grounding Intervention | `4_Grounding_Intervention/step04_grounding_intervention_sentence_replacement.py` | Replaces or drops unsupported sentences (GPU) | Grounding Intervention, "corrected" results |
| 5. Embedding for Analysis | `5_Embedding_for_Analysis/step05a_embed_raw_cvs_bge_m3.py`, `.../step05b_embed_corrected_cvs_bge_m3.py` | BGE-M3 embedding caches, raw and corrected resumes (GPU) | Similarity metrics |
| 6. Quantitative Analysis | `6_Quantitative_Analysis/step06a_raw_metrics_table_and_supp_fig6.py` | Raw metrics table per (model, prompt, sample, k) | Figs. 3-6 data, SI Fig. 6 |
| 6. Quantitative Analysis | `6_Quantitative_Analysis/step06b_raw_plot_module_and_mtld_table.py` | Aggregation/plot module used by `step09`; MTLD table | Fig. 3 |
| 6. Quantitative Analysis | `6_Quantitative_Analysis/step07a_corrected_metrics_and_supp_figs3to5.py` | Corrected metrics table and aggregate cache | Figs. 4-6 data, SI Figs. 3-5 |
| 6. Quantitative Analysis | `6_Quantitative_Analysis/step07b_corrected_metrics_legacy_supp_fig7.py` | Older corrected-metrics script, source of SI Fig. 7 | SI Fig. 7 |
| 6. Quantitative Analysis | `6_Quantitative_Analysis/step08_unsupported_rate_and_supp_fig1.py` | Unsupported-rate trajectories, threshold sweep | Results (unsupported rate), SI Fig. 1 |
| 6. Quantitative Analysis | `6_Quantitative_Analysis/step09_main_figures_3_to_6.py` | Final main-paper figures | Figs. 3-6 |
| 7. Hypothesis Tests | `7_Hypothesis_Tests/step10_wilcoxon_tests_k0_vs_k10.py` | 98 paired Wilcoxon tests (k = 0 vs. k = 10) | All "p < 0.05" statements |
| independent | `Figures_and_dataset_summaries/fig1_resume_example.py` | Resume example figure | Fig. 1 |
| independent | `Figures_and_dataset_summaries/fig2_pipeline.py` | Pipeline schematic | Fig. 2 |
| independent | `Figures_and_dataset_summaries/suppfig2_cvs_per_job_position.py` | Resumes per job position | SI Fig. 2 |
| independent | `Figures_and_dataset_summaries/suppstats_dataset_token_lengths.py` | Dataset summary and token lengths | SI token-length table |

Run order: `step01` -> `step02` -> `step02b` -> `step03` -> `step04` -> `step05a`, `step05b` -> `step06a` -> `step06b` -> `step07a` (and `step07b` for SI Fig. 7) -> `step08` -> `step09` -> `step10`.
`step09` imports `step06b` and `step07a` as modules.

</details>

## Installation

Two virtualenvs were used, because the MiniCheck scorer needs different versions of torch, numpy, transformers and vLLM.

| Environment | Python | Phases / scripts | File |
|---|---|---|---|
| `main` | 3.11.13 | everything except phases 3 and 4 | `requirements.txt` |
| `minicheck` | 3.12.4 | phases 3 and 4 (`step03`, `step04`) | `requirements-minicheck.txt` |

Hardware used: NVIDIA RTX A6000 (48 GB), driver 535.230.02. `step02`, `step03` and `step04` select the second of the machine's two GPUs with `CUDA_VISIBLE_DEVICES`; edit it for your machine.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # main environment

python3 -m venv venv_minicheck && source venv_minicheck/bin/activate
pip install -r requirements-minicheck.txt  # only for phases 3 and 4
```

Figures 1 and 2 use the Liberation Sans font (`apt install fonts-liberation` on Debian/Ubuntu).

<details>
<summary><b>MiniCheck and the Hugging Face token</b></summary>

`step03` and `step04` use the `minicheck` package with `Bespoke-MiniCheck-7B`, which runs through vLLM and needs about 14 GB of GPU memory.
MiniCheck is installed from GitHub at commit `b58b9fa69acbd1015ec970fa65dd752413a053d2` (https://github.com/Liyan06/MiniCheck).
The scripts download the `punkt_tab` tokenizer from NLTK on first use.

Llama-3 is a gated model. Before running `step02`, request access on its model page, then export your own token:

```bash
export HF_TOKEN=<your Hugging Face access token>
```

No key or token is stored in this repository. Do not commit a `.env` file; `.gitignore` excludes it.

</details>

## Data

This repository holds **code only**. It contains no resume or job-posting text.

The inputs are two public Kaggle datasets. The first cells of the phase 1 notebook download them into `data_raw/` with `kagglehub` (skipped if the files are already there).
If the download does not work for you, fetch the two files by hand from the pages below:

| File | Kaggle dataset | Licence shown on Kaggle | Origin stated on Kaggle |
|---|---|---|---|
| `Resume.csv` | [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) | CC0: Public Domain | resume examples scraped from livecareer.com |
| `fake_job_postings.csv` | [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) | CC0: Public Domain | EMSCAD, University of the Aegean |

The resumes contain some real-looking contact details (emails, phone numbers, links). We therefore do not redistribute any resume text, neither the original nor the rewritten versions.

**The phase 1 notebook** is the final data-preparation notebook of the study (`C5_RAW_PREPROCESSING.ipynb`), reduced to the cells needed for the paper:
title normalisation and matching, the 2,000-word ceiling, the roles with at least 90 unique resumes, the 10 samples of 20 resumes with one fixed job posting per role,
and the reuse statistics quoted in the Supplement. Earlier notebooks of the study (an older version with 7 job titles and a precursor of the title matching) are not part of the paper and are not included.

`scripts/1_Data_preparation/samples_ids.csv` lists, for each of the 10 samples, the Kaggle IDs of the 20 resumes per role and the ID of the job posting (1,600 rows, `dataset_idx, normalized_job_title, cv_id, job_id`; no text).
By default (`REBUILD_FROM_IDS = True`) the notebook rebuilds the 10 sampled files from these IDs and the two Kaggle files, so that the samples are those of the paper.
With `REBUILD_FROM_IDS = False` it redraws random samples, which cannot be reproduced (see [Known limitations](#known-limitations)).

Phase 2 and the dataset statistics read the samples directly from `The_10_datasets_new/extracted_job_title_data_filtered_fixed_jobs/`. In the study they were first copied by hand to a folder called `matched_data_new_pre_2000/` (all 10 files byte-identical); that copy is no longer needed.

## What was tested

On 2026-11-04 the following scripts were re-run and compared with the files used in the paper. The re-run used a different machine from the study, with newer libraries
(Python 3.11.9, numpy 2.4.6, pandas 3.0.3, scipy 1.17.1, matplotlib 3.11.1), and the results did not change:

- `fig1_resume_example.py --style clean` and `fig2_pipeline.py --no-model`: output identical pixel for pixel to Fig. 1 and Fig. 2.
- `step09` (Figs. 3-6) and `step10` (98 tests, 3 not significant): same results as the paper.
- `suppstats_dataset_token_lengths.py`: same numbers as the SI table.
- `suppfig2_cvs_per_job_position.py`: same figure.

After the scripts were moved into the phase folders (root paths adjusted) and the unused LLM-judge code was removed, these were run again in the final layout:

- `step01` notebook, from the two Kaggle files (download cell skipped, files already present): `exact_title_matches.csv` and all 10 sample files are identical byte for byte to the files used in the study; the printed counts match the Supplement.
- `step09` and `step10`, on the metric tables already computed: the 6 figures are identical byte for byte to those from the code before the cleanup, and `statistical_tests_final_results.csv` is identical to the paper's results file.

**Not re-run** (they need GPU time, hours of compute, or would overwrite existing outputs): `step02` to `step08` (the Kaggle download cell of `step01` also). `step05a`, `step05b`, `step06a`, `step07b` and `step08` were assigned to their paper items from file lineage and docstrings.

## Notes on script versions

- **`step02b_patch_dataset_id.py`** is the link between phases 2 and 3. `step02` saves only `Category`, `Resume`, `Job Description` and the rewritten columns, without `dataset_id`; the rewritten files used in the study carry `dataset_id` as their first column, which is what this script inserts.
- **`step03` is the version from the GPU machine, not the older copy from the laptop.** The two differ: the GPU-machine version removes lines in which the model comments on its own edit ("I have also reorganized…", "Please note…", "Feel free to…"),
  splits bullets differently and keys the score cache by text. In the rewritten resumes (steps 10, three model/prompt combinations) 137 lines start with such a phrase, but none of the 216,847 sentences stored in the study's `sentence_flags` files does,
  so the stored results were produced with the filter active. This is evidence from the output files, not a rerun.
- `step05a` and `step05b` differ from the GPU-machine copies only in the starting batch size (128 here, 32 there; the code halves it on out-of-memory), which does not change the embeddings.

## Known limitations

- **A fresh random draw of the 10 samples is not reproducible.** The sampling cell seeds each draw with `dataset_idx * 100 + hash(title) % 100` (Python randomises `hash()` of strings between runs) and chooses the fixed job posting per title with an unseeded `np.random.choice`. The samples of the paper are therefore rebuilt from `samples_ids.csv`, not redrawn.
- `step06a` writes to `plots_output_new_data_aggr_v2/`, the folder read by the downstream scripts. Importing `step06b` also creates an empty `plots_output_new_data_aggr_v3/` folder.
- Fig. 1 and Fig. 2 are composed from raster icon images (`figure_assets/`); the text, arrows and schematics are drawn by code.
- The canonical role-vocabulary tables of the SI are written by hand in the TeX file; no script generates them.

## Citation and licence

Citation: see `CITATION.cff` (draft: title and authors; DOI to be added after publication).
Licence: *to be chosen by the authors (e.g. MIT or Apache-2.0) and added as `LICENSE`.*
