"""
Regenerate Fig4_A, Fig4_B, Fig4_C with improved styling:
- Smaller figure sizes
- Larger font sizes to emphasize text
- Fig4_A: Lighter/softer colors, thicker bar and legend borders
- Fig4_B: Consistent with Fig6_C style (RdYlBu_r)
- Fig4_C: Same improvements
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set publication style with LARGER fonts for emphasis
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300

# Paths
STAGE4_TABLES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")
STAGE4_FIGURES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/figures")

print("=" * 100)
print("REGENERATING FIG4_A, FIG4_B, FIG4_C WITH IMPROVED STYLING")
print("=" * 100)
print()

# ============================================================================
# PART 1: GENERATE FIG 4A - Strategy Comparison (Bar Chart)
# ============================================================================
print("Generating Fig 4A: Strategy Comparison (lighter colors, thicker borders)...")

# Load main results
df_main = pd.read_csv(STAGE4_TABLES / "Stage4_test_performance_with_CI.csv")
df_main['Avg_AUROC_float'] = df_main['Avg_AUROC'].astype(float)

# Define strategy mapping and select best DANN
strategies_data = {}

# Single-center: average across all Single experiments per test center
single_df = df_main[df_main['Experiment'].str.contains('Single') &
                    df_main['Experiment'].str.contains('Transformer')]
strategies_data['Single'] = single_df

# Pooled ERM
pooled_df = df_main[df_main['Experiment'] == 'Transformer_PooledERM']
strategies_data['Pooled ERM'] = pooled_df

# LODO: average across all LODO experiments per test center
lodo_df = df_main[df_main['Experiment'].str.contains('LODO_target')]
strategies_data['LODO'] = lodo_df

# DANN: Select ONLY lambda=0.05 (best performing)
dann_best = df_main[df_main['Experiment'] == 'Transformer_DANN_lambda0.05']
strategies_data['DANN'] = dann_best

# Prepare data for grouped bar chart
centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
strategy_names = ['Single', 'Pooled ERM', 'LODO', 'DANN']

# Colors similar to Fig5_B style (blue/magenta tones)
colors = ['#5DADE2', '#2E86AB', '#48A9A6', '#A23B72']

# SMALLER figure size
fig, ax = plt.subplots(figsize=(8, 4))

x = np.arange(len(centers))
width = 0.16  # Reduced bar width

for i, strategy in enumerate(strategy_names):
    means = []
    for center in centers:
        center_data = strategies_data[strategy][strategies_data[strategy]['Test_Center'] == center]
        if len(center_data) > 0:
            means.append(center_data['Avg_AUROC_float'].mean())
        else:
            means.append(0)

    # Slightly thinner bar borders (linewidth=1.0)
    ax.bar(x + i * width, means, width, label=strategy,
           color=colors[i], alpha=0.9, edgecolor='black', linewidth=1.0)

ax.set_xlabel('Test Center', fontweight='bold')
ax.set_ylabel('Average AUROC', fontweight='bold')
ax.set_title('Strategy Comparison Across Test Centers', fontweight='bold', pad=15)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(centers)
ax.set_ylim([0.5, 1.0])
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

# Legend WITHOUT border (frameon=False)
legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4,
                   frameon=False)

plt.tight_layout()
fig.savefig(STAGE4_FIGURES / 'Fig4_A_Strategy_Comparison_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_A_Strategy_Comparison_for_paper.pdf', bbox_inches='tight')
plt.close()
print("  Saved: Fig4_A_Strategy_Comparison_for_paper.png/pdf")

# ============================================================================
# PART 2: GENERATE FIG 4B - LODO Heatmap (smaller, larger fonts)
# ============================================================================
print("Generating Fig 4B: LODO Heatmap (smaller figure, larger fonts)...")

# Load LODO analysis
df_lodo = pd.read_csv(STAGE4_TABLES / "Stage4_Table3_LODO_Analysis.csv")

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

# SMALLER figure size
fig, ax = plt.subplots(figsize=(5, 4.5))

# Create heatmap with Fig6_C style (RdYlBu_r colormap)
im = ax.imshow(lodo_matrix, cmap='RdYlBu_r', aspect='auto', vmin=0.5, vmax=1.0)

# Set ticks
ax.set_xticks(np.arange(4))
ax.set_yticks(np.arange(4))
ax.set_xticklabels(centers)
ax.set_yticklabels(centers)
ax.set_xlabel('Test Center', fontweight='bold', fontsize=12)
ax.set_ylabel('Held-Out Center (Training)', fontweight='bold', fontsize=12)
ax.set_title('LODO Performance Matrix', fontweight='bold', pad=15, fontsize=13)

# Colorbar
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Average AUROC', fontsize=11)

# Add text annotations (same style as Fig6_C)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{lodo_matrix[i, j]:.3f}',
               ha="center", va="center", color='black', fontsize=10)

plt.tight_layout()
fig.savefig(STAGE4_FIGURES / 'Fig4_B_LODO_Heatmap_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_B_LODO_Heatmap_for_paper.pdf', bbox_inches='tight')
plt.close()
print("  Saved: Fig4_B_LODO_Heatmap_for_paper.png/pdf")

# ============================================================================
# PART 3: GENERATE FIG 4C - Model Comparison Scatter Plot (smaller, larger fonts)
# ============================================================================
print("Generating Fig 4C: Model Comparison Scatter Plot (smaller figure, larger fonts)...")

# Load model comparison data
df_model = pd.read_csv(STAGE4_TABLES / "Stage4_Table2_Model_Comparison.csv")
df_model['SHD_AUROC_float'] = df_model['SHD AUROC'].astype(float)
df_model['VA_AUROC_float'] = df_model['VA AUROC'].astype(float)

# SMALLER figure size
fig, ax = plt.subplots(figsize=(5, 4.5))

# Define colors for centers (consistent with Fig4_A color scheme)
center_colors = {'Chapman': '#E8847C', 'Georgia': '#E8B87C',
                 'PTBXL': '#A8C99A', 'Zheng': '#7CB5E8'}
model_markers = {'Transformer': 'o', 'ResNet': 's', 'CNN_BiLSTM': '^'}
model_labels = {'Transformer': 'Transformer', 'ResNet': 'ResNet', 'CNN_BiLSTM': 'CNN-BiLSTM'}

# Plot each combination
for _, row in df_model.iterrows():
    model = row['Model']
    center = row['Test Center']
    shd = row['SHD_AUROC_float']
    va = row['VA_AUROC_float']

    ax.scatter(shd, va,
              c=center_colors[center],
              marker=model_markers[model],
              s=100, alpha=0.7, edgecolors='black', linewidths=1.2)

# Add diagonal reference line
diag = np.linspace(0.3, 1.0, 100)
ax.plot(diag, diag, 'k--', alpha=0.3, linewidth=1, label='y=x')

# Set labels and limits
ax.set_xlabel('SHD AUROC', fontweight='bold', fontsize=12)
ax.set_ylabel('VA AUROC', fontweight='bold', fontsize=12)
ax.set_title('Model Performance: SHD vs VA Tasks', fontweight='bold', pad=15, fontsize=13)
ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_xlim([0.5, 1.0])
ax.set_ylim([0.35, 0.75])

# Create two separate legends with THICKER borders
# Legend 1: Test Centers (colors)
center_handles = [plt.Line2D([0], [0], marker='o', color='w',
                            markerfacecolor=color, markersize=8,
                            markeredgecolor='black', label=center)
                 for center, color in center_colors.items()]
legend1 = ax.legend(handles=center_handles, title='Test Center',
                   loc='upper left', frameon=True, fontsize=9, title_fontsize=10,
                   edgecolor='black', fancybox=False)
legend1.get_frame().set_linewidth(1.5)

# Legend 2: Models (markers)
model_handles = [plt.Line2D([0], [0], marker=marker, color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='black', label=model_labels[model])
                for model, marker in model_markers.items()]
legend2 = ax.legend(handles=model_handles, title='Model',
                   loc='lower right', frameon=True, fontsize=9, title_fontsize=10,
                   edgecolor='black', fancybox=False)
legend2.get_frame().set_linewidth(1.5)
ax.add_artist(legend1)

plt.tight_layout()
fig.savefig(STAGE4_FIGURES / 'Fig4_C_Model_Comparison_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_C_Model_Comparison_for_paper.pdf', bbox_inches='tight')
plt.close()
print("  Saved: Fig4_C_Model_Comparison_for_paper.png/pdf")

print()
print("=" * 100)
print("ALL FIG4 FIGURES REGENERATED WITH IMPROVED STYLING")
print("=" * 100)
print()
print("Changes applied:")
print("  - Fig4_A: Reference colors (#E8847C, #E8B87C, #A8C99A, #7CB5E8), thicker bar borders, no legend border")
print("  - All figures: Smaller size, larger fonts for better text emphasis")
print("  - Fig4_B: RdYlBu_r colormap (consistent with Fig6_C)")
