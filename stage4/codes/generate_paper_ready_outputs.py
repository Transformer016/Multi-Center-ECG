"""
Generate paper-ready figures and tables for Stage 4
Following strict naming conventions and consolidating DANN to best lambda only
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set publication style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['figure.dpi'] = 300

# Paths
STAGE4_TABLES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")
STAGE4_FIGURES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/figures")
STAGE2_TABLES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage2/tables")

print("=" * 100)
print("GENERATING PAPER-READY FIGURES AND TABLES")
print("=" * 100)
print()

# ============================================================================
# PART 1: GENERATE FIG 4A - Strategy Comparison (Bar Chart)
# ============================================================================
print("Generating Fig 4A: Strategy Comparison...")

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
colors = ['#3498db', '#2ecc71', '#f39c12', '#9b59b6']

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(centers))
width = 0.2

for i, strategy in enumerate(strategy_names):
    means = []
    for center in centers:
        center_data = strategies_data[strategy][strategies_data[strategy]['Test_Center'] == center]
        if len(center_data) > 0:
            # Average if multiple rows (e.g., Single or LODO)
            means.append(center_data['Avg_AUROC_float'].mean())
        else:
            means.append(0)

    ax.bar(x + i * width, means, width, label=strategy,
           color=colors[i], alpha=0.85, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Test Center', fontweight='bold')
ax.set_ylabel('Average AUROC', fontweight='bold')
ax.set_title('Strategy Comparison Across Test Centers', fontweight='bold', pad=15)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(centers)
ax.set_ylim([0.5, 1.0])
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)

plt.tight_layout()
fig.savefig(STAGE4_FIGURES / 'Fig4_A_Strategy_Comparison_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_A_Strategy_Comparison_for_paper.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4_A_Strategy_Comparison_for_paper.png/pdf")

# ============================================================================
# PART 2: GENERATE FIG 4B - LODO Heatmap
# ============================================================================
print("Generating Fig 4B: LODO Heatmap...")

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
            # Parse AUROC from string format
            avg_auroc = float(row['Average'].values[0])
            lodo_matrix[i, j] = avg_auroc

fig, ax = plt.subplots(figsize=(8, 7))

# Create heatmap
im = ax.imshow(lodo_matrix, cmap='RdYlGn', aspect='auto', vmin=0.55, vmax=0.95)

# Set ticks
ax.set_xticks(np.arange(4))
ax.set_yticks(np.arange(4))
ax.set_xticklabels(centers)
ax.set_yticklabels(centers)
ax.set_xlabel('Test Center', fontweight='bold', fontsize=10)
ax.set_ylabel('Held-Out Center (Training)', fontweight='bold', fontsize=10)
ax.set_title('LODO Performance Matrix', fontweight='bold', pad=15, fontsize=11)

# Colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Average AUROC', rotation=270, labelpad=20, fontweight='bold')

# Add text annotations
for i in range(4):
    for j in range(4):
        text_color = 'white' if lodo_matrix[i, j] < 0.7 else 'black'
        ax.text(j, i, f'{lodo_matrix[i, j]:.3f}',
               ha="center", va="center", color=text_color, fontweight='bold', fontsize=9)

        # Highlight diagonal (in-domain) with thicker border
        if i == j:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                                      fill=False, edgecolor='blue', linewidth=2.5))

plt.tight_layout()
fig.savefig(STAGE4_FIGURES / 'Fig4_B_LODO_Heatmap_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_B_LODO_Heatmap_for_paper.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4_B_LODO_Heatmap_for_paper.png/pdf")

# ============================================================================
# PART 3: GENERATE FIG 4C - Model Comparison Scatter Plot
# ============================================================================
print("Generating Fig 4C: Model Comparison Scatter Plot...")

# Load model comparison data
df_model = pd.read_csv(STAGE4_TABLES / "Stage4_Table2_Model_Comparison.csv")
df_model['SHD_AUROC_float'] = df_model['SHD AUROC'].astype(float)
df_model['VA_AUROC_float'] = df_model['VA AUROC'].astype(float)

fig, ax = plt.subplots(figsize=(6, 5.5))

# Define colors for centers and markers for models
center_colors = {'Chapman': '#e74c3c', 'Georgia': '#3498db',
                 'PTBXL': '#2ecc71', 'Zheng': '#f39c12'}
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
              s=100, alpha=0.7, edgecolors='black', linewidths=1)

# Add diagonal reference line
diag = np.linspace(0.3, 1.0, 100)
ax.plot(diag, diag, 'k--', alpha=0.3, linewidth=1, label='y=x')

# Set labels and limits
ax.set_xlabel('SHD AUROC', fontweight='bold', fontsize=10)
ax.set_ylabel('VA AUROC', fontweight='bold', fontsize=10)
ax.set_title('Model Performance: SHD vs VA Tasks', fontweight='bold', pad=15, fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_xlim([0.5, 1.0])
ax.set_ylim([0.35, 0.75])

# Create two separate legends
# Legend 1: Test Centers (colors)
center_handles = [plt.Line2D([0], [0], marker='o', color='w',
                            markerfacecolor=color, markersize=8,
                            markeredgecolor='black', label=center)
                 for center, color in center_colors.items()]
legend1 = ax.legend(handles=center_handles, title='Test Center',
                   loc='upper left', frameon=True, fontsize=8, title_fontsize=9)

# Legend 2: Models (markers)
model_handles = [plt.Line2D([0], [0], marker=marker, color='w',
                           markerfacecolor='gray', markersize=8,
                           markeredgecolor='black', label=model_labels[model])
                for model, marker in model_markers.items()]
ax.legend(handles=model_handles, title='Model',
         loc='lower right', frameon=True, fontsize=8, title_fontsize=9)
ax.add_artist(legend1)

plt.tight_layout()
fig.savefig(STAGE4_FIGURES / 'Fig4_C_Model_Comparison_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE4_FIGURES / 'Fig4_C_Model_Comparison_for_paper.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4_C_Model_Comparison_for_paper.png/pdf")

print()
print("=" * 100)
print("GENERATING PAPER-READY TABLES")
print("=" * 100)
print()

# ============================================================================
# PART 4: GENERATE TAB2 - Domain and Label Statistics (Stage2, Supplementary)
# ============================================================================
print("Generating Tab2: Domain and Label Statistics (supplementary)...")

# Load Stage2 tables
df_domain = pd.read_csv(STAGE2_TABLES / "Stage2_domain_statistics.csv")
df_domain = df_domain[['dataset_name', 'amplitude_median', 'amplitude_IQR',
                       'HR_median', 'HR_IQR']].copy()

df_labels = pd.read_csv(STAGE2_TABLES / "Stage2_label_statistics.csv")

# Pivot to get one row per dataset
label_pivot = df_labels.pivot(index='dataset_name', columns='label_name',
                               values='prevalence_percent').reset_index()

# Merge on dataset_name
tab2 = pd.merge(df_domain, label_pivot, on='dataset_name', how='outer')

# Clean column names - remove underscores, make human-readable
column_mapping = {
    'dataset_name': 'Dataset',
    'amplitude_median': 'Amplitude median (a.u.)',
    'amplitude_IQR': 'Amplitude IQR (a.u.)',
    'HR_median': 'Heart rate median (bpm)',
    'HR_IQR': 'Heart rate IQR (bpm)',
    'SHD_MI': 'MI prevalence (%)',
    'SHD_LVH': 'LVH prevalence (%)',
    'SHD_BBB': 'BBB prevalence (%)',
    'SHD_CD': 'CD prevalence (%)',
    'SHD_STTC': 'STTC prevalence (%)',
    'VA_PRESENT': 'VA prevalence (%)'
}

# Rename columns that exist
tab2 = tab2.rename(columns=column_mapping)

# Round numeric values
for col in tab2.columns:
    if col != 'Dataset' and col in tab2.columns:
        tab2[col] = tab2[col].round(2)

# Save
tab2.to_csv(STAGE2_TABLES / "Tab2_Domain_and_Label_Statistics_sup.csv", index=False)
print(f"✅ Saved: Tab2_Domain_and_Label_Statistics_sup.csv ({len(tab2)} rows)")

# ============================================================================
# PART 5: GENERATE TAB3 - Strategy Performance by Center (Stage4, Main Paper)
# ============================================================================
print("Generating Tab3: Strategy Performance by Center (main paper)...")

# Build comprehensive strategy table
tab3_rows = []

for center in centers:
    # Single-center (average across single-center experiments)
    single_data = df_main[(df_main['Experiment'].str.contains('Single')) &
                          (df_main['Experiment'].str.contains('Transformer')) &
                          (df_main['Test_Center'] == center)]
    if len(single_data) > 0:
        tab3_rows.append({
            'Strategy': 'Single',
            'Test Center': center,
            'SHD AUROC': f"{single_data['SHD_AUROC'].astype(str).str.strip().astype(float).mean():.4f}",
            'VA AUROC': f"{single_data['VA_AUROC'].astype(str).str.strip().astype(float).mean():.4f}",
            'Average AUROC': f"{single_data['Avg_AUROC_float'].mean():.4f}"
        })

    # Pooled ERM
    pooled_data = df_main[(df_main['Experiment'] == 'Transformer_PooledERM') &
                          (df_main['Test_Center'] == center)]
    if len(pooled_data) > 0:
        row = pooled_data.iloc[0]
        tab3_rows.append({
            'Strategy': 'Pooled ERM',
            'Test Center': center,
            'SHD AUROC': str(row['SHD_AUROC']),
            'VA AUROC': str(row['VA_AUROC']),
            'Average AUROC': str(row['Avg_AUROC'])
        })

    # LODO (average across LODO experiments where this is test center)
    lodo_data = df_main[(df_main['Experiment'].str.contains('LODO_target')) &
                        (df_main['Test_Center'] == center)]
    if len(lodo_data) > 0:
        tab3_rows.append({
            'Strategy': 'LODO',
            'Test Center': center,
            'SHD AUROC': f"{lodo_data['SHD_AUROC'].astype(str).str.strip().astype(float).mean():.4f}",
            'VA AUROC': f"{lodo_data['VA_AUROC'].astype(str).str.strip().astype(float).mean():.4f}",
            'Average AUROC': f"{lodo_data['Avg_AUROC_float'].mean():.4f}"
        })

    # DANN - ONLY lambda=0.05 (best)
    dann_data = df_main[(df_main['Experiment'] == 'Transformer_DANN_lambda0.05') &
                        (df_main['Test_Center'] == center)]
    if len(dann_data) > 0:
        row = dann_data.iloc[0]
        tab3_rows.append({
            'Strategy': 'DANN',
            'Test Center': center,
            'SHD AUROC': str(row['SHD_AUROC']),
            'VA AUROC': str(row['VA_AUROC']),
            'Average AUROC': str(row['Avg_AUROC'])
        })

tab3 = pd.DataFrame(tab3_rows)
tab3.to_csv(STAGE4_TABLES / "Tab3_Strategy_Performance_by_Center_for_paper.csv", index=False)
print(f"✅ Saved: Tab3_Strategy_Performance_by_Center_for_paper.csv ({len(tab3)} rows)")

# ============================================================================
# PART 6: GENERATE TAB4 - LODO Performance Matrix (Stage4, Supplementary)
# ============================================================================
print("Generating Tab4: LODO Performance (supplementary)...")

# Create matrix format
tab4_data = []
for held_out in centers:
    row_data = {'Held-Out Center': held_out}
    for test_center in centers:
        # Find LODO performance
        lodo_row = df_lodo[(df_lodo['Held-Out Center'] == held_out) &
                           (df_lodo['Test Center'] == test_center)]
        if len(lodo_row) > 0:
            auroc = float(lodo_row['Average'].values[0])
            row_data[test_center] = f"{auroc:.4f}"
        else:
            row_data[test_center] = "N/A"
    tab4_data.append(row_data)

tab4 = pd.DataFrame(tab4_data)
tab4.to_csv(STAGE4_TABLES / "Tab4_LODO_Performance_sup.csv", index=False)
print(f"✅ Saved: Tab4_LODO_Performance_sup.csv ({len(tab4)} rows)")

print()
print("=" * 100)
print("✅ ALL PAPER-READY OUTPUTS GENERATED SUCCESSFULLY")
print("=" * 100)
print()
print("Figures:")
print("  • Fig4_A_Strategy_Comparison_for_paper.png/pdf")
print("  • Fig4_B_LODO_Heatmap_for_paper.png/pdf")
print("  • Fig4_C_Model_Comparison_for_paper.png/pdf")
print()
print("Tables:")
print("  • Tab2_Domain_and_Label_Statistics_sup.csv (Stage2)")
print("  • Tab3_Strategy_Performance_by_Center_for_paper.csv (Stage4)")
print("  • Tab4_LODO_Performance_sup.csv (Stage4)")
