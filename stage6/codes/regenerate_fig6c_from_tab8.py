"""
Regenerate Fig6_C from existing Tab8 data (faster, no model loading)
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

# Matplotlib style - UPDATED: smaller figure, larger fonts
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("Regenerating Fig6_C from Tab8 data...")

# Load Tab8
idss_df = pd.read_csv(STAGE6_TABLES / 'Tab8_IDSS_by_Strategy_sup.csv')

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Create figure - UPDATED: smaller size
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for model_idx, model_name in enumerate(['Pooled ERM', 'DANN']):
    ax = axes[model_idx]

    # Get IDSS matrix for this model
    model_data = idss_df[idss_df['Model'] == model_name]

    # Create 4×4 matrix
    idss_matrix = np.zeros((4, 4))
    for i, center_A in enumerate(centers):
        for j, center_B in enumerate(centers):
            row = model_data[(model_data['Center_A'] == center_A) &
                            (model_data['Center_B'] == center_B)]
            if len(row) > 0:
                idss_matrix[i, j] = row['IDSS'].values[0]
            else:
                idss_matrix[i, j] = np.nan

    # Plot heatmap
    im = ax.imshow(idss_matrix, cmap='RdYlBu_r', vmin=0.5, vmax=1.0, aspect='auto')

    # Add text annotations - UPDATED: larger fontsize
    for i in range(4):
        for j in range(4):
            if not np.isnan(idss_matrix[i, j]):
                text = ax.text(j, i, f'{idss_matrix[i, j]:.3f}',
                             ha='center', va='center', color='black', fontsize=10)

    # UPDATED: larger tick label and axis label fonts
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(4))
    ax.set_xticklabels(centers, fontsize=10)
    ax.set_yticklabels(centers, fontsize=10)
    ax.set_xlabel('Center B', fontweight='bold', fontsize=11)
    ax.set_ylabel('Center A', fontweight='bold', fontsize=11)
    ax.set_title(f'{model_name}\nInter-Domain Saliency Similarity',
                fontweight='bold', fontsize=12)

    # Colorbar - UPDATED: larger label font
    if model_idx == 1:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Cosine Similarity', fontsize=11)

plt.tight_layout()

fig.savefig(STAGE6_FIGURES / 'Fig6_C_IDSS_for_paper.png',
           dpi=300, bbox_inches='tight')
fig.savefig(STAGE6_FIGURES / 'Fig6_C_IDSS_for_paper.pdf',
           bbox_inches='tight')
plt.close()

print("✅ Saved: Fig6_C_IDSS_for_paper.png/pdf")
print("Figure size: 10×4, fonts increased")
