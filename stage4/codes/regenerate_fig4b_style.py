"""
Regenerate Fig4_B with same style as Fig6_C (RdYlBu_r colormap)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"
STAGE4_FIGURES = STAGE4_DIR / "figures"
STAGE4_TABLES = STAGE4_DIR / "tables"

# Matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11

print("Regenerating Fig4_B with Fig6_C style (RdYlBu_r colormap)...")

# Load LODO analysis
df_lodo = pd.read_csv(STAGE4_TABLES / "Stage4_Table3_LODO_Analysis.csv")

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Create matrix: rows = held-out center, columns = test center
lodo_matrix = np.zeros((4, 4))
for i, held_out in enumerate(centers):
    for j, test_center in enumerate(centers):
        exp_name = f'Transformer_LODO_target_{held_out}'
        row = df_lodo[(df_lodo['Held-Out Center'] == held_out) &
                      (df_lodo['Test Center'] == test_center)]
        if len(row) > 0:
            avg_auroc = float(row['Average'].values[0])
            lodo_matrix[i, j] = avg_auroc

fig, ax = plt.subplots(figsize=(8, 7))

# Create heatmap with same style as Fig6_C
im = ax.imshow(lodo_matrix, cmap='RdYlBu_r', aspect='auto', vmin=0.5, vmax=1.0)

# Set ticks
ax.set_xticks(np.arange(4))
ax.set_yticks(np.arange(4))
ax.set_xticklabels(centers)
ax.set_yticklabels(centers)
ax.set_xlabel('Test Center', fontweight='bold', fontsize=10)
ax.set_ylabel('Held-Out Center (Training)', fontweight='bold', fontsize=10)
ax.set_title('LODO Performance Matrix', fontweight='bold', pad=15, fontsize=11)

# Colorbar
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Average AUROC', fontsize=10)

# Add text annotations (same style as Fig6_C)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{lodo_matrix[i, j]:.3f}',
               ha="center", va="center", color='black', fontsize=9)

plt.tight_layout()

fig.savefig(STAGE4_FIGURES / 'Fig4_B_LODO_Heatmap_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_B_LODO_Heatmap_for_paper.pdf', bbox_inches='tight')
plt.close()

print("✅ Saved: Fig4_B_LODO_Heatmap_for_paper.png/pdf")
print("Style updated to match Fig6_C (RdYlBu_r colormap)")
