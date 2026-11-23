<h1 align="center">Rewriting resumes with large language models<br>reshuffles top candidates even after<br>removing unsupported content</h1>

<p align="center">
  <em>Code for the paper and its Supplementary Information</em>
</p>

<p align="center">
  <img alt="Python 3.11 and 3.12" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue">
  <img alt="Models: Llama-3-8B, Mistral-7B, Qwen2.5-7B" src="https://img.shields.io/badge/LLMs-Llama--3%20%7C%20Mistral%20%7C%20Qwen2.5-orange">
  <img alt="Grounding check: Bespoke-MiniCheck-7B" src="https://img.shields.io/badge/grounding-Bespoke--MiniCheck--7B-green">
  <img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-lightgrey">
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

## The pipeline

```mermaid
flowchart LR
    P1["<b>1 Data preparation</b><br/>step01"] --> P2["<b>2 Iterative rewriting</b><br/>step02, step02b<br/>3 LLMs x 4 prompts x 10 steps"]
    P2 --> P3["<b>3 Grounding Verification</b><br/>step03<br/>MiniCheck support score"]
    P3 --> P4["<b>4 Grounding Intervention</b><br/>step04<br/>replace or drop"]
    P2 --> P5
    P4 --> P5["<b>5 Embedding for Analysis</b><br/>step05a, step05b<br/>BGE-M3"]
    P5 --> P6["<b>6 Quantitative Analysis</b><br/>step06a to step09, step11, step12b<br/>metrics and figures"]
    P6 --> P7["<b>7 Hypothesis Tests</b><br/>step10, step10b, step10c, step12c<br/>Wilcoxon, k=0 vs k=10, by group"]
    classDef mc fill:#e8f5e9,stroke:#2e7d32;
    class P3,P4 mc;
```

Green phases run in the `minicheck` environment, all others in the `main` environment (see [Installation](#installation)).

| # | Phase | What happens | Compute |
|---|---|---|---|
| 1 | **Data preparation** | Builds 10 samples of 20 pre-ChatGPT resumes for each of 8 occupations, with one fixed job posting per occupation | CPU, under 10 minutes |
| 2 | **Iterative rewriting** | Rewrites every resume 10 times in a row with 3 LLMs (Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct) and 4 prompts, greedy decoding, fp16 | GPU, 25-30 GB of VRAM; about 1.5 months on one RTX A6000 (the bottleneck) |
| 3 | **Grounding Verification** | Bespoke-MiniCheck-7B scores each sentence of a rewritten resume against the original resume (threshold 0.5; 0.4 and 0.6 for the SI sweep) | GPU, about 14 GB of VRAM |
| 4 | **Grounding Intervention** | Each unsupported sentence is replaced by the most similar sentence of the original resume that does not itself support it, or dropped if there is none | GPU, about 14 GB of VRAM |
| 5 | **Embedding for Analysis** | Embeds original, rewritten and corrected resumes and the job postings with BGE-M3 | GPU |
| 6 | **Quantitative Analysis** | Resume-job similarity, similarity to the original, within-pool similarity, top-5 selection, MTLD, RTTR, perplexity and unsupported rate, for raw and corrected resumes; draws the figures | CPU |
| 7 | **Hypothesis Tests** | Paired Wilcoxon tests, k = 0 vs. k = 10 (98 tests) | CPU, seconds |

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
    ├── 6_Quantitative_Analysis/        step06a, step06b, step07a, step07b, step08, step09, step11, step12b, suppfig6_7
    ├── 7_Hypothesis_Tests/             step10, step10b, step10c, step12c
    └── Figures_and_dataset_summaries/  fig1, fig2, suppfig2, suppstats
```

Every script starts with a docstring that states what it does, its inputs and outputs, the environment it needs and how to run it.

## Installation

Two virtualenvs are needed, because the MiniCheck scorer requires different versions of torch, numpy, transformers and vLLM.

| Environment | Python | Used by | File |
|---|---|---|---|
| `main` | 3.11.13 | everything except phases 3 and 4 | `requirements.txt` |
| `minicheck` | 3.12.4 | phases 3 and 4 (`step03`, `step04`) | `requirements-minicheck.txt` |

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # main environment
pip install jupyterlab                     # to run the phase 1 notebook

python3 -m venv venv_minicheck && source venv_minicheck/bin/activate
pip install -r requirements-minicheck.txt  # phases 3 and 4
```

The study ran on NVIDIA RTX A6000 GPUs (48 GB), driver 535.230.02. `step02` to `step05b` select the second GPU of the machine with `CUDA_VISIBLE_DEVICES="1"` at the top of the file; edit it for your machine.
Figures 1 and 2 use the Liberation Sans font (`apt install fonts-liberation` on Debian/Ubuntu).

<details>
<summary><b>MiniCheck and the Hugging Face token</b></summary>

`step03` and `step04` use the `minicheck` package with `Bespoke-MiniCheck-7B`, which runs through vLLM.
MiniCheck is installed from GitHub at commit `b58b9fa69acbd1015ec970fa65dd752413a053d2` (https://github.com/Liyan06/MiniCheck).
The scripts download the `punkt_tab` tokenizer from NLTK on first use.

Llama-3 is a gated model. Before running `step02`, request access on its model page, then export your own token:

```bash
export HF_TOKEN=<your Hugging Face access token>
```

</details>

## Data

The inputs are two public Kaggle datasets. The first cells of the phase 1 notebook download them into `data_raw/` with `kagglehub`.
If the download does not work, fetch the two files by hand from the pages below:

| File | Kaggle dataset | Licence shown on Kaggle |
|---|---|---|
| `Resume.csv` | [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) | CC0: Public Domain |
| `fake_job_postings.csv` | [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) | CC0: Public Domain |

The resumes contain some real-looking contact details, so this repository distributes no resume text, neither original nor rewritten. All intermediate files are generated by running the pipeline.

`scripts/1_Data_preparation/samples_ids.csv` lists the Kaggle IDs of the resumes and job postings in each of the 10 samples (no text). The phase 1 notebook uses it by default (`REBUILD_FROM_IDS = True`) to rebuild the 10 samples of the paper from the two Kaggle files.
Setting it to `False` draws new random samples, which cannot be reproduced and will differ from the paper.

## How to reproduce

Run everything **from the repository root**. Data folders are created there, next to `scripts/`.

```bash
# --- environment "main" ---
source venv/bin/activate

# 1. Data preparation: open the notebook in Jupyter and run all cells
jupyter lab scripts/1_Data_preparation/step01_build_datasets_from_raw_kaggle_data.ipynb

# 2. Iterative rewriting (GPU; the longest step; resumable)
export HF_TOKEN=<your Hugging Face access token>
python3 scripts/2_Iterative_rewriting/step02_generate_iterative_cv_rewrites_llm.py
python3 scripts/2_Iterative_rewriting/step02b_patch_dataset_id.py

# --- environment "minicheck" ---
deactivate && source venv_minicheck/bin/activate

# 3. Grounding Verification (GPU)
python3 scripts/3_Grounding_Verification/step03_grounding_verification_minicheck.py
# 4. Grounding Intervention (GPU)
python3 scripts/4_Grounding_Intervention/step04_grounding_intervention_sentence_replacement.py

# --- environment "main" ---
deactivate && source venv/bin/activate

# 5. Embedding for Analysis (GPU)
python3 scripts/5_Embedding_for_Analysis/step05a_embed_raw_cvs_bge_m3.py
python3 scripts/5_Embedding_for_Analysis/step05b_embed_corrected_cvs_bge_m3.py

# 6. Quantitative Analysis
python3 scripts/6_Quantitative_Analysis/step06a_raw_metrics_table_and_supp_fig6.py
python3 scripts/6_Quantitative_Analysis/step06b_raw_plot_module_and_mtld_table.py
python3 scripts/6_Quantitative_Analysis/step07a_corrected_metrics_and_supp_figs3to5.py
python3 scripts/6_Quantitative_Analysis/step07b_corrected_metrics_legacy_supp_fig7.py   # SI Fig. 7 only
python3 scripts/6_Quantitative_Analysis/step08_unsupported_rate_and_supp_fig1.py
python3 scripts/6_Quantitative_Analysis/step09_main_figures_3_to_6.py
python3 scripts/6_Quantitative_Analysis/suppfig6_7_core_stats_by_prompt.py              # SI Figs. 6 and 7 (top-5 disruption)
python3 scripts/6_Quantitative_Analysis/step11_metrics_by_occupation.py                 # by occupational category (about 6 min per condition)
python3 scripts/6_Quantitative_Analysis/step11_metrics_by_occupation.py --per-cv        # per-CV values at k=0 and k=10 (3-4 min per condition)

# 7. Hypothesis Tests
python3 scripts/7_Hypothesis_Tests/step10_wilcoxon_tests_k0_vs_k10.py
python3 scripts/7_Hypothesis_Tests/step10b_tests_and_summary_by_group.py                # needs step11 (both modes)
python3 scripts/7_Hypothesis_Tests/step10c_wilcoxon_tests_stacked.py                    # needs step11 (both modes)
python3 scripts/7_Hypothesis_Tests/step12c_occupation_table.py                          # SI Table S6 and the per-category numbers of the Results (needs step11 and step03)

# Fig. 7 (needs step11 and step10b; panel C and the hatching are built by step12b)
python3 scripts/6_Quantitative_Analysis/step12b_fig7v2_panelC.py --full

# Independent of the pipeline
python3 scripts/Figures_and_dataset_summaries/fig1_resume_example.py --style clean   # Fig. 1 (no data needed)
python3 scripts/Figures_and_dataset_summaries/fig2_pipeline.py --no-model            # Fig. 2 (no data needed)
python3 scripts/Figures_and_dataset_summaries/suppfig2_cvs_per_job_position.py       # needs step01
python3 scripts/Figures_and_dataset_summaries/suppstats_dataset_token_lengths.py     # needs step01
```

Each script lists its inputs and outputs in its docstring. `step09` imports `step06b` and `step07a`, so run those two first. Fig. 7 (`step12b --full`, which calls `step09`'s `fig7_v2`) also needs `step11` (both modes) and `step10b`.

## From paper item to script

| Paper item | Script |
|---|---|
| Fig. 1 | `Figures_and_dataset_summaries/fig1_resume_example.py --style clean` |
| Fig. 2 | `Figures_and_dataset_summaries/fig2_pipeline.py --no-model` |
| Figs. 3-6 | `6_Quantitative_Analysis/step09_main_figures_3_to_6.py` (tables from `step06a`, `step06b`, `step07a`) |
| Fig. 7 | `6_Quantitative_Analysis/step12b_fig7v2_panelC.py --full` (panels A and B from the tables of `step10b`, panel C from `step11`; the drawing function is `fig7_v2` in `step09`) |
| All "p < 0.05" statements (tests on all stacked paired observations, by model, prompt and occupation) | `7_Hypothesis_Tests/step10c_wilcoxon_tests_stacked.py` (inputs from `step11`, both modes); `step10_wilcoxon_tests_k0_vs_k10.py` is the first version on the 10 per-dataset means |
| Results by model, prompt and occupation (numbers in the Results, hatching of Fig. 7) | `7_Hypothesis_Tests/step10b_tests_and_summary_by_group.py` (per-occupation and per-CV values from `step11`) |
| Unsupported rate, SI Fig. 1 | `6_Quantitative_Analysis/step08_unsupported_rate_and_supp_fig1.py` |
| SI Fig. 2 | `Figures_and_dataset_summaries/suppfig2_cvs_per_job_position.py` |
| SI Figs. 3-5 | `6_Quantitative_Analysis/step07a_corrected_metrics_and_supp_figs3to5.py` |
| SI Fig. 6 | `6_Quantitative_Analysis/suppfig6_7_core_stats_by_prompt.py` (tables from `step06a`) |
| SI Fig. 7 | `6_Quantitative_Analysis/suppfig6_7_core_stats_by_prompt.py` (tables from `step07a`) |
| SI Table S6 and the per-category numbers of the Results (medians over 30 values per category: 3 models x 10 datasets, each averaged over the four prompting strategies) | `7_Hypothesis_Tests/step12c_occupation_table.py` for the values (per-occupation tables from `step11`, unsupported rates from `step03`), `step10c_wilcoxon_tests_stacked.py` for the tests |
| SI dataset-statistics table | `Figures_and_dataset_summaries/suppstats_dataset_token_lengths.py` |

## Citation and licence

Citation: see `CITATION.cff`.
Licence: MIT.
