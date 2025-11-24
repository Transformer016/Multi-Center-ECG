"""
Restore Fig6_B to bar chart style (original version)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE6_DIR = PROJECT_ROOT / "stage6"
STAGE6_FIGURES = STAGE6_DIR / "figures"
STAGE6_TABLES = STAGE6_DIR / "tables"

# Matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8

print("Restoring Fig6_B to bar chart style...")

# Load Tab7 data
stats_df = pd.read_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv')

# Parse CI strings to extract lower and upper bounds
def parse_ci(ci_str):
    """Parse CI string like [0.271-0.279] to get lower and upper bounds"""
    ci_str = ci_str.strip('[]')
    lower, upper = ci_str.split('-')
    return float(lower), float(upper)

# Add parsed CI columns
stats_df['QRS_CI_lower'] = stats_df['QRS 95% CI'].apply(lambda x: parse_ci(x)[0])
stats_df['QRS_CI_upper'] = stats_df['QRS 95% CI'].apply(lambda x: parse_ci(x)[1])
stats_df['STT_CI_lower'] = stats_df['ST-T 95% CI'].apply(lambda x: parse_ci(x)[0])
stats_df['STT_CI_upper'] = stats_df['ST-T 95% CI'].apply(lambda x: parse_ci(x)[1])

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Colors
color_pooled = '#2E86AB'
color_dann = '#A23B72'

fig, axes = plt.subplots(1, 4, figsize=(12, 3))

# Order: SHD-QRS, VA-QRS, SHD-ST-T, VA-ST-T
subplot_configs = [
    ('SHD', 'QRS', 'QRS ratio', 'QRS_CI_lower', 'QRS_CI_upper'),
    ('VA', 'QRS', 'QRS ratio', 'QRS_CI_lower', 'QRS_CI_upper'),
    ('SHD', 'ST-T', 'ST-T ratio', 'STT_CI_lower', 'STT_CI_upper'),
    ('VA', 'ST-T', 'ST-T ratio', 'STT_CI_lower', 'STT_CI_upper')
]

for idx, (task, ratio_type, ratio_col, ci_lower_col, ci_upper_col) in enumerate(subplot_configs):
    ax = axes[idx]

    # Get data for this task
    task_data = stats_df[stats_df['Task'] == task]

    # Prepare data for plotting
    x = np.arange(len(centers))
    width = 0.35

    pooled_data = task_data[task_data['Strategy'] == 'Pooled ERM'].sort_values('Center')
    dann_data = task_data[task_data['Strategy'] == 'DANN'].sort_values('Center')

    # Plot bars
    bars1 = ax.bar(x - width/2, pooled_data[ratio_col].values, width,
                   label='Pooled ERM', color=color_pooled, alpha=0.85)
    bars2 = ax.bar(x + width/2, dann_data[ratio_col].values, width,
                   label='DANN', color=color_dann, alpha=0.85)

    # Error bars
    ax.errorbar(x - width/2, pooled_data[ratio_col].values,
               yerr=[pooled_data[ratio_col].values - pooled_data[ci_lower_col].values,
                     pooled_data[ci_upper_col].values - pooled_data[ratio_col].values],
               fmt='none', color='black', capsize=3, linewidth=1)

    ax.errorbar(x + width/2, dann_data[ratio_col].values,
               yerr=[dann_data[ratio_col].values - dann_data[ci_lower_col].values,
                     dann_data[ci_upper_col].values - dann_data[ratio_col].values],
               fmt='none', color='black', capsize=3, linewidth=1)

    # Set labels and title
    if idx == 0:
        ax.set_ylabel(f'{ratio_type} Attention Ratio', fontweight='bold')
    ax.set_xlabel('Center', fontweight='bold')
    ax.set_title(f'{ratio_type} Attention - {task} Task', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(centers, rotation=0)
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.2, axis='y')

plt.tight_layout()

# Add figure-level legend at bottom center
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=color_pooled, alpha=0.85, label='Pooled ERM'),
    Patch(facecolor=color_dann, alpha=0.85, label='DANN')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=2,
          frameon=False, bbox_to_anchor=(0.5, -0.02))

fig.savefig(STAGE6_FIGURES / 'Fig6_B_AttentionRatios_for_paper.png',
           dpi=300, bbox_inches='tight')
fig.savefig(STAGE6_FIGURES / 'Fig6_B_AttentionRatios_for_paper.pdf',
           bbox_inches='tight')
plt.close()

print("✅ Restored: Fig6_B_AttentionRatios_for_paper.png/pdf (bar chart style)")
