"""
Regenerate Fig6_B with heatmap style (same as Fig6_C)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE6_DIR = PROJECT_ROOT / "stage6"
STAGE6_FIGURES = STAGE6_DIR / "figures"
STAGE6_TABLES = STAGE6_DIR / "tables"

# Matplotlib style
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("Regenerating Fig6_B with heatmap style...")

# Load Tab7 data
stats_df = pd.read_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv')

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
models = ['Pooled ERM', 'DANN']

# Create 2×2 figure: QRS-SHD, QRS-VA, ST-T-SHD, ST-T-VA
fig, axes = plt.subplots(2, 2, figsize=(8, 6.5))

plot_configs = [
    (0, 0, 'QRS_ratio_mean', 'SHD', 'QRS Attention - SHD Task'),
    (0, 1, 'QRS_ratio_mean', 'VA', 'QRS Attention - VA Task'),
    (1, 0, 'STT_ratio_mean', 'SHD', 'ST-T Attention - SHD Task'),
    (1, 1, 'STT_ratio_mean', 'VA', 'ST-T Attention - VA Task')
]

for row, col, metric, task, title in plot_configs:
    ax = axes[row, col]

    # Get data for this task
    task_data = stats_df[stats_df['Task'] == task]

    # Create 4×2 matrix (centers × models)
    matrix = np.zeros((len(centers), len(models)))

    for i, center in enumerate(centers):
        for j, model in enumerate(models):
            value = task_data[(task_data['Center'] == center) &
                             (task_data['Model'] == model)][metric].values
            if len(value) > 0:
                matrix[i, j] = value[0]
            else:
                matrix[i, j] = np.nan

    # Plot heatmap
    im = ax.imshow(matrix, cmap='RdYlBu_r', vmin=0.2, vmax=0.8, aspect='auto')

    # Add text annotations
    for i in range(len(centers)):
        for j in range(len(models)):
            if not np.isnan(matrix[i, j]):
                text = ax.text(j, i, f'{matrix[i, j]:.3f}',
                             ha='center', va='center', color='black', fontsize=10)

    ax.set_xticks(np.arange(len(models)))
    ax.set_yticks(np.arange(len(centers)))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_yticklabels(centers, fontsize=10)
    ax.set_title(title, fontweight='bold', fontsize=12)

    if col == 0:
        ax.set_ylabel('Center', fontweight='bold')
    if row == 1:
        ax.set_xlabel('Model', fontweight='bold')

# Add single colorbar on the right
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Attention Ratio', fontsize=11)

plt.tight_layout(rect=[0, 0, 0.90, 1])

fig.savefig(STAGE6_FIGURES / 'Fig6_B_AttentionRatios_for_paper.png',
           dpi=300, bbox_inches='tight')
fig.savefig(STAGE6_FIGURES / 'Fig6_B_AttentionRatios_for_paper.pdf',
           bbox_inches='tight')
plt.close()

print("✅ Saved: Fig6_B_AttentionRatios_for_paper.png/pdf")
print("Style updated to heatmap (same as Fig6_C)")
