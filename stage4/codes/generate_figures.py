"""
Generate publication-ready figures for Stage 4
Fig 4A/B/C/D for main paper
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set publication style
plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

# Paths
TABLES_DIR = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")
FIGURES_DIR = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/figures")
FIGURES_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(TABLES_DIR / "Stage4_test_performance_with_CI.csv")
df['Avg_AUROC_float'] = df['Avg_AUROC'].apply(lambda x: float(x))
df['SHD_AUROC_float'] = df['SHD_AUROC'].apply(lambda x: float(x))
df['VA_AUROC_float'] = df['VA_AUROC'].apply(lambda x: float(x))

print("=" * 100)
print("GENERATING PUBLICATION FIGURES")
print("=" * 100)
print()

# ============================================================================
# Fig 4A: Strategy Comparison Across Test Centers
# ============================================================================
print("Generating Fig 4A: Strategy Comparison...")

fig, ax = plt.subplots(figsize=(12, 6))

# Prepare data for grouped bar chart
strategies = {
    'Single': df[df['Experiment'].str.contains('Transformer_Single')],
    'Pooled ERM': df[df['Experiment'] == 'Transformer_PooledERM'],
    'LODO': df[df['Experiment'].str.contains('LODO_target')],
    'DANN (λ=0.1)': df[df['Experiment'] == 'Transformer_DANN'],
    'DANN (λ=0.05)': df[df['Experiment'] == 'Transformer_DANN_lambda0.05']
}

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
x = np.arange(len(centers))
width = 0.15
colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']

for i, (strategy_name, strategy_df) in enumerate(strategies.items()):
    means = []
    for center in centers:
        center_data = strategy_df[strategy_df['Test_Center'] == center]
        if len(center_data) > 0:
            means.append(center_data['Avg_AUROC_float'].mean())
        else:
            means.append(0)

    ax.bar(x + i * width, means, width, label=strategy_name, color=colors[i], alpha=0.8)

ax.set_xlabel('Test Center', fontweight='bold')
ax.set_ylabel('Average AUROC', fontweight='bold')
ax.set_title('Fig 4A: Domain Generalization Strategy Comparison', fontweight='bold', pad=20)
ax.set_xticks(x + width * 2)
ax.set_xticklabels(centers)
ax.legend(loc='upper left', framealpha=0.9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim([0.4, 1.0])

# Add horizontal line at 0.8 for reference
ax.axhline(y=0.8, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='AUROC=0.8')

plt.tight_layout()
fig.savefig(FIGURES_DIR / 'Fig4A_Strategy_Comparison.png', dpi=300, bbox_inches='tight')
fig.savefig(FIGURES_DIR / 'Fig4A_Strategy_Comparison.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4A_Strategy_Comparison.png/pdf")

# ============================================================================
# Fig 4B: DANN Lambda Hyperparameter Tuning
# ============================================================================
print("Generating Fig 4B: DANN Lambda Tuning...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Get DANN results for different lambdas
dann_results = {
    'λ=0.05': df[df['Experiment'] == 'Transformer_DANN_lambda0.05'],
    'λ=0.1': df[df['Experiment'] == 'Transformer_DANN']
}

# Left panel: Performance by test center
for lambda_name, lambda_df in dann_results.items():
    center_aucs = []
    for center in centers:
        center_data = lambda_df[lambda_df['Test_Center'] == center]
        if len(center_data) > 0:
            center_aucs.append(center_data['Avg_AUROC_float'].values[0])
        else:
            center_aucs.append(0)

    marker = 'o' if lambda_name == 'λ=0.05' else 's'
    color = '#9b59b6' if lambda_name == 'λ=0.05' else '#e74c3c'
    ax1.plot(centers, center_aucs, marker=marker, linewidth=2, markersize=8,
             label=lambda_name, color=color, alpha=0.8)

ax1.set_xlabel('Test Center', fontweight='bold')
ax1.set_ylabel('Average AUROC', fontweight='bold')
ax1.set_title('DANN Performance by Lambda', fontweight='bold')
ax1.legend(framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylim([0.65, 0.95])

# Right panel: Average performance comparison
lambda_vals = [0.05, 0.1]
avg_aucs = []
for lambda_name, lambda_df in dann_results.items():
    avg_aucs.append(lambda_df['Avg_AUROC_float'].mean())

bars = ax2.bar(lambda_vals, avg_aucs, width=0.02, color=['#9b59b6', '#e74c3c'], alpha=0.8)
ax2.set_xlabel('Lambda (λ)', fontweight='bold')
ax2.set_ylabel('Average AUROC (All Centers)', fontweight='bold')
ax2.set_title('DANN Hyperparameter Tuning', fontweight='bold')
ax2.set_xticks(lambda_vals)
ax2.set_xticklabels(['0.05', '0.1'])
ax2.grid(axis='y', alpha=0.3, linestyle='--')
ax2.set_ylim([0.75, 0.82])

# Add value labels on bars
for bar, val in zip(bars, avg_aucs):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.002,
             f'{val:.4f}', ha='center', va='bottom', fontweight='bold')

plt.suptitle('Fig 4B: DANN Lambda Optimization', fontweight='bold', y=1.02, fontsize=14)
plt.tight_layout()
fig.savefig(FIGURES_DIR / 'Fig4B_DANN_Lambda_Tuning.png', dpi=300, bbox_inches='tight')
fig.savefig(FIGURES_DIR / 'Fig4B_DANN_Lambda_Tuning.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4B_DANN_Lambda_Tuning.png/pdf")

# ============================================================================
# Fig 4C: LODO Heatmap (Held-out vs Test Center)
# ============================================================================
print("Generating Fig 4C: LODO Heatmap...")

# Prepare LODO matrix
lodo_matrix = np.zeros((4, 4))
for i, held_out in enumerate(centers):
    for j, test_center in enumerate(centers):
        exp_name = f'Transformer_LODO_target_{held_out}'
        row = df[(df['Experiment'] == exp_name) & (df['Test_Center'] == test_center)]
        if len(row) > 0:
            lodo_matrix[i, j] = row['Avg_AUROC_float'].values[0]

fig, ax = plt.subplots(figsize=(10, 8))

# Create heatmap
im = ax.imshow(lodo_matrix, cmap='RdYlGn', aspect='auto', vmin=0.55, vmax=0.95)

# Set ticks and labels
ax.set_xticks(np.arange(4))
ax.set_yticks(np.arange(4))
ax.set_xticklabels(centers)
ax.set_yticklabels(centers)
ax.set_xlabel('Test Center', fontweight='bold', fontsize=12)
ax.set_ylabel('Held-Out Center (Training)', fontweight='bold', fontsize=12)
ax.set_title('Fig 4C: Leave-One-Dataset-Out (LODO) Analysis', fontweight='bold', pad=20, fontsize=14)

# Add colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Average AUROC', rotation=270, labelpad=20, fontweight='bold')

# Add text annotations
for i in range(4):
    for j in range(4):
        text_color = 'white' if lodo_matrix[i, j] < 0.7 else 'black'
        text = ax.text(j, i, f'{lodo_matrix[i, j]:.3f}',
                      ha="center", va="center", color=text_color, fontweight='bold')

        # Highlight diagonal (in-domain)
        if i == j:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1,
                                      fill=False, edgecolor='blue', linewidth=3))

# Add legend for diagonal
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='none', edgecolor='blue', linewidth=3,
                        label='In-Domain (Held-out = Test)')]
ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9)

plt.tight_layout()
fig.savefig(FIGURES_DIR / 'Fig4C_LODO_Heatmap.png', dpi=300, bbox_inches='tight')
fig.savefig(FIGURES_DIR / 'Fig4C_LODO_Heatmap.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4C_LODO_Heatmap.png/pdf")

# ============================================================================
# Fig 4D: Model Architecture Comparison
# ============================================================================
print("Generating Fig 4D: Model Architecture Comparison...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Get model comparison data (PTBXL Single-Center)
models = ['Transformer', 'ResNet', 'CNN_BiLSTM']
model_colors = ['#3498db', '#e74c3c', '#2ecc71']

# Left panel: Performance by test center
x_pos = np.arange(len(centers))
width = 0.25

for i, model in enumerate(models):
    exp_name = f'{model}_Single_PTBXL'
    model_data = df[df['Experiment'] == exp_name]

    aucs = []
    for center in centers:
        row = model_data[model_data['Test_Center'] == center]
        if len(row) > 0:
            aucs.append(row['Avg_AUROC_float'].values[0])
        else:
            aucs.append(0)

    ax1.bar(x_pos + i * width, aucs, width, label=model,
            color=model_colors[i], alpha=0.8)

ax1.set_xlabel('Test Center', fontweight='bold')
ax1.set_ylabel('Average AUROC', fontweight='bold')
ax1.set_title('Performance by Test Center', fontweight='bold')
ax1.set_xticks(x_pos + width)
ax1.set_xticklabels(centers)
ax1.legend(framealpha=0.9)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim([0.4, 1.0])

# Right panel: SHD vs VA performance
for i, model in enumerate(models):
    exp_name = f'{model}_Single_PTBXL'
    model_data = df[df['Experiment'] == exp_name]

    # Average across all test centers
    avg_shd = model_data['SHD_AUROC_float'].mean()
    avg_va = model_data['VA_AUROC_float'].mean()

    ax2.scatter(avg_shd, avg_va, s=200, color=model_colors[i],
               alpha=0.7, label=model, edgecolors='black', linewidths=1.5)

    # Add model name annotation
    ax2.annotate(model, (avg_shd, avg_va),
                xytext=(5, 5), textcoords='offset points',
                fontsize=9, fontweight='bold')

ax2.set_xlabel('SHD AUROC', fontweight='bold')
ax2.set_ylabel('VA AUROC', fontweight='bold')
ax2.set_title('SHD vs VA Performance', fontweight='bold')
ax2.legend(framealpha=0.9, loc='lower right')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlim([0.65, 0.95])
ax2.set_ylim([0.45, 0.75])

# Add diagonal reference line
diag_line = np.linspace(0.4, 1.0, 100)
ax2.plot(diag_line, diag_line, 'k--', alpha=0.3, linewidth=1)

plt.suptitle('Fig 4D: Model Architecture Comparison (Trained on PTBXL)',
             fontweight='bold', y=1.02, fontsize=14)
plt.tight_layout()
fig.savefig(FIGURES_DIR / 'Fig4D_Model_Comparison.png', dpi=300, bbox_inches='tight')
fig.savefig(FIGURES_DIR / 'Fig4D_Model_Comparison.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig4D_Model_Comparison.png/pdf")

# ============================================================================
# Bonus: Overall Summary Figure
# ============================================================================
print("Generating Bonus: Overall Summary Figure...")

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

# Panel 1: Best results per center
ax1 = fig.add_subplot(gs[0, 0])
best_per_center = []
for center in centers:
    center_data = df[df['Test_Center'] == center]
    best = center_data.loc[center_data['Avg_AUROC_float'].idxmax()]
    best_per_center.append(best['Avg_AUROC_float'])

bars1 = ax1.bar(centers, best_per_center, color='#2ecc71', alpha=0.7, edgecolor='black')
ax1.set_ylabel('Best AUROC', fontweight='bold')
ax1.set_title('(A) Best Performance per Test Center', fontweight='bold', loc='left')
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim([0.7, 1.0])

for bar, val in zip(bars1, best_per_center):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
             f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

# Panel 2: Strategy average performance
ax2 = fig.add_subplot(gs[0, 1])
strategy_names = ['Single', 'LODO', 'Pooled', 'DANN\n(λ=0.1)', 'DANN\n(λ=0.05)']
strategy_avgs = []
for strategy, strategy_df in strategies.items():
    strategy_avgs.append(strategy_df['Avg_AUROC_float'].mean())

bars2 = ax2.barh(strategy_names, strategy_avgs, color=['#3498db', '#f39c12', '#2ecc71', '#e74c3c', '#9b59b6'],
                alpha=0.7, edgecolor='black')
ax2.set_xlabel('Average AUROC (All Centers)', fontweight='bold')
ax2.set_title('(B) Strategy Comparison', fontweight='bold', loc='left')
ax2.grid(axis='x', alpha=0.3, linestyle='--')
ax2.set_xlim([0.65, 0.82])

for bar, val in zip(bars2, strategy_avgs):
    width = bar.get_width()
    ax2.text(width + 0.005, bar.get_y() + bar.get_height()/2.,
             f'{val:.4f}', ha='left', va='center', fontweight='bold')

# Panel 3: SHD vs VA scatter for all experiments
ax3 = fig.add_subplot(gs[1, 0])
transformer_df = df[df['Experiment'].str.contains('Transformer')]
ax3.scatter(transformer_df['SHD_AUROC_float'], transformer_df['VA_AUROC_float'],
           alpha=0.5, s=50, color='#3498db', edgecolors='black', linewidths=0.5)
ax3.set_xlabel('SHD AUROC', fontweight='bold')
ax3.set_ylabel('VA AUROC', fontweight='bold')
ax3.set_title('(C) Task Performance Distribution (Transformer)', fontweight='bold', loc='left')
ax3.grid(True, alpha=0.3, linestyle='--')

# Add diagonal
diag = np.linspace(0.3, 1.0, 100)
ax3.plot(diag, diag, 'k--', alpha=0.3, linewidth=1)

# Panel 4: Performance variation across centers
ax4 = fig.add_subplot(gs[1, 1])
center_performance = []
for center in centers:
    center_data = df[df['Test_Center'] == center]['Avg_AUROC_float'].values
    center_performance.append(center_data)

bp = ax4.boxplot(center_performance, labels=centers, patch_artist=True,
                 boxprops=dict(facecolor='#3498db', alpha=0.7),
                 medianprops=dict(color='red', linewidth=2),
                 whiskerprops=dict(linewidth=1.5),
                 capprops=dict(linewidth=1.5))

ax4.set_ylabel('AUROC Distribution', fontweight='bold')
ax4.set_title('(D) Performance Variability by Test Center', fontweight='bold', loc='left')
ax4.grid(axis='y', alpha=0.3, linestyle='--')
ax4.set_ylim([0.4, 1.0])

plt.suptitle('Stage 4: Comprehensive Performance Summary', fontweight='bold', fontsize=16, y=0.98)
fig.savefig(FIGURES_DIR / 'Fig_Summary_Overall.png', dpi=300, bbox_inches='tight')
fig.savefig(FIGURES_DIR / 'Fig_Summary_Overall.pdf', bbox_inches='tight')
plt.close()
print("✅ Saved: Fig_Summary_Overall.png/pdf")

print()
print("=" * 100)
print(f"✅ ALL FIGURES GENERATED SUCCESSFULLY!")
print(f"   Location: {FIGURES_DIR}/")
print(f"   Formats: PNG (300 DPI) + PDF (vector)")
print("=" * 100)
print()
print("Generated figures:")
print("  • Fig4A_Strategy_Comparison.png/pdf")
print("  • Fig4B_DANN_Lambda_Tuning.png/pdf")
print("  • Fig4C_LODO_Heatmap.png/pdf")
print("  • Fig4D_Model_Comparison.png/pdf")
print("  • Fig_Summary_Overall.png/pdf (Bonus)")
