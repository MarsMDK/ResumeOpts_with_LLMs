"""
suppfig2: resumes per job position (SI Fig. 2)
==============================================
Independent of the pipeline (needs the output of phase 1).   Paper item: SI Fig. 2.

What it does
    Counts the unique resumes for each of the ten most populated job-position types and draws
    them as a horizontal bar chart.

Inputs  (relative to the repository root)
    C4_output/exact_title_matches.csv    written by the title-matching section of
                                         scripts/1_Data_preparation/step01_*.ipynb

Outputs  (in C4_output/)
    cvs_per_job_position_top10.png, cvs_per_job_position_top10.pdf   the figure
    cvs_per_job_position_top10_data.csv                              the plotted counts

Environment
    venv "main" (pandas, matplotlib). CPU only.

Usage  (from the repository root)
    python3 scripts/Figures_and_dataset_summaries/suppfig2_cvs_per_job_position.py
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_CSV  = Path('C4_output/exact_title_matches.csv')
OUTPUT_PNG = Path('C4_output/cvs_per_job_position_top10.png')
OUTPUT_PDF = Path('C4_output/cvs_per_job_position_top10.pdf')
OUTPUT_DATA_CSV = Path('C4_output/cvs_per_job_position_top10_data.csv')

df = pd.read_csv(INPUT_CSV, usecols=['cv_id', 'normalized_cv_header'])

cv_count = (
    df.groupby('normalized_cv_header')['cv_id']
    .nunique()
    .reset_index()
    .rename(columns={'cv_id': 'num_cvs', 'normalized_cv_header': 'job_position'})
    .sort_values('num_cvs', ascending=False)
    .head(10)
    .reset_index(drop=True)
)

print(cv_count.to_string(index=False))

cv_count.to_csv(OUTPUT_DATA_CSV, index=False)
print(f'Data saved to {OUTPUT_DATA_CSV}')

fig, ax = plt.subplots(figsize=(14, 7))
ax.barh(cv_count['job_position'], cv_count['num_cvs'], color='steelblue')
ax.set_xlabel('Number of Unique CVs', fontsize=20)
ax.set_title('Number of CVs per Job Position Type (top 10)', fontsize=22)
ax.invert_yaxis()
ax.tick_params(axis='both', labelsize=18)
ax.axvline(90, color='red', linestyle='--', label='Min pool size = 90')
ax.legend(fontsize=18)
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=600)
plt.savefig(OUTPUT_PDF, dpi=600)
print(f'\nFigure saved to {OUTPUT_PNG}')
plt.close()
