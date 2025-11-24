"""
Generate Fig5_C: Calibration Summary (Brier score by center)
Shows calibration error comparison between Pooled ERM and DANN across 4 centers
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Directories
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE5_TABLES = PROJECT_ROOT / "stage5" / "tables"
STAGE5_FIGURES = PROJECT_ROOT / "stage5" / "figures"

# Set matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 9

print("=" * 80)
print("Generating Fig5_C: Calibration Summary (Brier score)")
print("=" * 80)
print()

# Load calibration metrics
df = pd.read_csv(STAGE5_TABLES / "Tab5_Calibration_Metrics_for_paper.csv")

print(f"Loaded calibration metrics: {len(df)} rows")
print(f"Columns: {list(df.columns)}")
print()

# Filter to only the 4 real centers (exclude "All")
centers_order = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
df_centers = df[df['Center'].isin(centers_order)].copy()

print(f"Filtered to 4 centers: {len(df_centers)} rows")
print()

# Verify we have data for both models at each center
for center in centers_order:
    pooled_data = df_centers[(df_centers['Center'] == center) &
                             (df_centers['Model'] == 'Pooled ERM')]
    dann_data = df_centers[(df_centers['Center'] == center) &
                           (df_centers['Model'] == 'DANN')]

    if len(pooled_data) == 0:
        raise ValueError(f"Missing Pooled ERM data for {center}")
    if len(dann_data) == 0:
        raise ValueError(f"Missing DANN data for {center}")

    print(f"{center:>8}: Pooled ERM Brier={pooled_data['Brier score'].values[0]}, "
          f"DANN Brier={dann_data['Brier score'].values[0]}")

print()

# Extract Brier scores for plotting
brier_pooled = []
brier_dann = []

for center in centers_order:
    pooled_val = df_centers[(df_centers['Center'] == center) &
                            (df_centers['Model'] == 'Pooled ERM')]['Brier score'].values[0]
    dann_val = df_centers[(df_centers['Center'] == center) &
                          (df_centers['Model'] == 'DANN')]['Brier score'].values[0]

    # Convert from string to float if needed
    if isinstance(pooled_val, str):
        pooled_val = float(pooled_val)
    if isinstance(dann_val, str):
        dann_val = float(dann_val)

    brier_pooled.append(pooled_val)
    brier_dann.append(dann_val)

# Create bar plot (match Fig5_B dimensions)
fig, ax = plt.subplots(figsize=(6, 4.5))

x = np.arange(len(centers_order))
width = 0.35

# Use consistent colors with Fig5_A/B
color_pooled = '#2E86AB'  # Blue
color_dann = '#A23B72'    # Magenta

bars1 = ax.bar(x - width/2, brier_pooled, width,
               label='Pooled ERM', color=color_pooled, alpha=0.85)
bars2 = ax.bar(x + width/2, brier_dann, width,
               label='DANN', color=color_dann, alpha=0.85)

# Customize plot (match Fig5_B style)
ax.set_xlabel('Center', fontweight='bold', fontsize=10)
ax.set_ylabel('Brier score', fontweight='bold', fontsize=10)
ax.set_title('Calibration Error by Center',
             fontweight='bold', fontsize=11, pad=10)
ax.set_xticks(x)
ax.set_xticklabels(centers_order)
ax.set_ylim([0, 0.10])

# Add grid for better readability
ax.grid(True, axis='y', alpha=0.25, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)

# Clean up spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Legend below the plot (consistent with Fig5_B)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
         ncol=2, frameon=False, fontsize=9)

plt.tight_layout()

# Save figure
fig.savefig(STAGE5_FIGURES / 'Fig5_C_CalibrationSummary_for_paper.png',
            dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_C_CalibrationSummary_for_paper.pdf',
            bbox_inches='tight')
plt.close()

print("✅ Saved: Fig5_C_CalibrationSummary_for_paper.png/pdf")
print()
print("=" * 80)
print("COMPLETE")
print("=" * 80)
