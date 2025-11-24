"""
Stage 4: Generate Fig 4 for Paper

Generates:
- Fig 4A: SHD AUROC by Center & Strategy
- Fig 4B: VA AUROC by Center & Strategy
- Fig 4C: ΔAUROC Heatmap (LODO vs Internal)
- Fig 4D: Baseline vs Transformer Comparison
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"
FIGURES_DIR = STAGE4_DIR / "figures"
TABLES_DIR = STAGE4_DIR / "tables"

# Ensure directories exist
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Paper style settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.0


def load_performance_data():
    """Load performance tables"""
    perf_path = TABLES_DIR / "Tab4_Performance_by_Center_for_paper.csv"

    if not perf_path.exists():
        print(f"Performance table not found: {perf_path}")
        return None

    df = pd.read_csv(perf_path)
    return df


def create_fig4a_shd_auroc(df):
    """
    Fig 4A: SHD AUROC by Center & Strategy

    Grouped bar chart showing SHD AUROC for each center across different strategies
    """
    print("Creating Fig 4A: SHD AUROC by Center & Strategy...")

    # Filter to Transformer only, exclude LODO for this figure
    df_plot = df[
        (df['model_name'] == 'Transformer') &
        (df['strategy'].isin(['Single', 'PooledERM', 'AdaBN', 'DANN']))
    ].copy()

    if len(df_plot) == 0:
        print("  No data for Fig 4A")
        return

    # Pivot for plotting
    pivot_df = df_plot.pivot(index='center', columns='strategy', values='AUROC_SHD_macro')

    fig, ax = plt.subplots(figsize=(8, 5))

    centers = pivot_df.index.tolist()
    strategies = ['Single', 'PooledERM', 'AdaBN', 'DANN']

    # Filter to available strategies
    strategies = [s for s in strategies if s in pivot_df.columns]

    x = np.arange(len(centers))
    width = 0.2

    colors = ['#4472C4', '#ED7D31', '#70AD47', '#FFC000']

    for i, strategy in enumerate(strategies):
        if strategy not in pivot_df.columns:
            continue

        values = [pivot_df.loc[c, strategy] if c in pivot_df.index and not pd.isna(pivot_df.loc[c, strategy]) else 0
                  for c in centers]

        offset = (i - len(strategies)/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=strategy, color=colors[i % len(colors)], alpha=0.8)

    ax.set_xlabel('Center', fontsize=11, fontweight='bold')
    ax.set_ylabel('SHD AUROC (macro)', fontsize=11, fontweight='bold')
    ax.set_title('SHD AUROC by Center and Strategy', fontsize=12, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(centers, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=9, frameon=False)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig4_A_SHD_AUROC_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  Saved: {fig_path}")


def create_fig4b_va_auroc(df):
    """
    Fig 4B: VA AUROC by Center & Strategy

    Same as Fig 4A but for VA AUROC
    """
    print("Creating Fig 4B: VA AUROC by Center & Strategy...")

    # Filter to Transformer only, exclude LODO
    df_plot = df[
        (df['model_name'] == 'Transformer') &
        (df['strategy'].isin(['Single', 'PooledERM', 'AdaBN', 'DANN']))
    ].copy()

    if len(df_plot) == 0:
        print("  No data for Fig 4B")
        return

    # Pivot for plotting
    pivot_df = df_plot.pivot(index='center', columns='strategy', values='AUROC_VA')

    fig, ax = plt.subplots(figsize=(8, 5))

    centers = pivot_df.index.tolist()
    strategies = ['Single', 'PooledERM', 'AdaBN', 'DANN']

    # Filter to available strategies
    strategies = [s for s in strategies if s in pivot_df.columns]

    x = np.arange(len(centers))
    width = 0.2

    colors = ['#4472C4', '#ED7D31', '#70AD47', '#FFC000']

    for i, strategy in enumerate(strategies):
        if strategy not in pivot_df.columns:
            continue

        values = [pivot_df.loc[c, strategy] if c in pivot_df.index and not pd.isna(pivot_df.loc[c, strategy]) else 0
                  for c in centers]

        offset = (i - len(strategies)/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=strategy, color=colors[i % len(colors)], alpha=0.8)

    ax.set_xlabel('Center', fontsize=11, fontweight='bold')
    ax.set_ylabel('VA AUROC', fontsize=11, fontweight='bold')
    ax.set_title('VA AUROC by Center and Strategy', fontsize=12, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(centers, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=9, frameon=False)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig4_B_VA_AUROC_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  Saved: {fig_path}")


def create_fig4c_delta_auroc_heatmap(df):
    """
    Fig 4C: ΔAUROC Heatmap (LODO vs Pooled)

    Shows performance drop when testing on unseen domain
    """
    print("Creating Fig 4C: ΔAUROC Heatmap...")

    # Get LODO results
    lodo_df = df[df['strategy'] == 'LODO'].copy()

    # Get PooledERM results
    pooled_df = df[(df['model_name'] == 'Transformer') & (df['strategy'] == 'PooledERM')].copy()

    if len(lodo_df) == 0 or len(pooled_df) == 0:
        print("  No data for Fig 4C")
        return

    centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']

    # Create delta matrix
    delta_matrix = []

    for center in centers:
        lodo_row = lodo_df[lodo_df['center'] == center]
        pooled_row = pooled_df[pooled_df['center'] == center]

        if len(lodo_row) == 0 or len(pooled_row) == 0:
            delta_matrix.append([np.nan, np.nan])
            continue

        delta_shd = lodo_row['AUROC_SHD_macro'].values[0] - pooled_row['AUROC_SHD_macro'].values[0]
        delta_va = lodo_row['AUROC_VA'].values[0] - pooled_row['AUROC_VA'].values[0]

        delta_matrix.append([delta_shd, delta_va])

    delta_matrix = np.array(delta_matrix)

    fig, ax = plt.subplots(figsize=(5, 6))

    # Heatmap
    im = ax.imshow(delta_matrix, cmap='RdBu_r', aspect='auto', vmin=-0.2, vmax=0.2)

    # Set ticks
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(['SHD AUROC', 'VA AUROC'], fontsize=10)
    ax.set_yticks(np.arange(len(centers)))
    ax.set_yticklabels(centers, fontsize=10)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    for i in range(len(centers)):
        for j in range(2):
            if not np.isnan(delta_matrix[i, j]):
                text = ax.text(j, i, f'{delta_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=9)

    ax.set_title('ΔAUROC: LODO - PooledERM\n(negative = performance drop on unseen domain)',
                fontsize=11, fontweight='bold', pad=10)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('ΔAUROC', rotation=270, labelpad=15, fontsize=10)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig4_C_DeltaAUROC_LODO_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  Saved: {fig_path}")


def create_fig4d_baseline_comparison(df):
    """
    Fig 4D: Baseline vs Transformer Comparison

    Average AUROC across centers for different models
    """
    print("Creating Fig 4D: Baseline vs Transformer Comparison...")

    # Filter to PooledERM only
    df_plot = df[df['strategy'] == 'PooledERM'].copy()

    if len(df_plot) == 0:
        print("  No data for Fig 4D")
        return

    # Compute average across centers for each model
    avg_scores = df_plot.groupby('model_name').agg({
        'AUROC_VA': 'mean',
        'AUROC_SHD_macro': 'mean'
    }).reset_index()

    if len(avg_scores) == 0:
        print("  No data for Fig 4D")
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    models = avg_scores['model_name'].tolist()
    va_scores = avg_scores['AUROC_VA'].tolist()
    shd_scores = avg_scores['AUROC_SHD_macro'].tolist()

    x = np.arange(len(models))
    width = 0.35

    ax.bar(x - width/2, va_scores, width, label='VA AUROC', color='#4472C4', alpha=0.8)
    ax.bar(x + width/2, shd_scores, width, label='SHD AUROC', color='#ED7D31', alpha=0.8)

    ax.set_xlabel('Model', fontsize=11, fontweight='bold')
    ax.set_ylabel('Average AUROC', fontsize=11, fontweight='bold')
    ax.set_title('Model Comparison (Pooled ERM, averaged across centers)',
                fontsize=12, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9, frameon=False)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "Fig4_D_Baselines_vs_Transformer_for_paper.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  Saved: {fig_path}")


def main():
    """Generate all Fig 4 panels"""
    print("="*70)
    print("GENERATING FIG 4 FOR PAPER")
    print("="*70)

    # Load data
    df = load_performance_data()

    if df is None:
        print("\nERROR: Performance data not found!")
        print("Please run stage4_main_training.py first.")
        return

    print(f"\nLoaded performance data: {len(df)} rows")
    print(f"Models: {df['model_name'].unique()}")
    print(f"Strategies: {df['strategy'].unique()}")
    print(f"Centers: {df['center'].unique()}")

    # Generate figures
    create_fig4a_shd_auroc(df)
    create_fig4b_va_auroc(df)
    create_fig4c_delta_auroc_heatmap(df)
    create_fig4d_baseline_comparison(df)

    print("\n" + "="*70)
    print("ALL FIG 4 PANELS CREATED")
    print("="*70)


if __name__ == "__main__":
    main()
