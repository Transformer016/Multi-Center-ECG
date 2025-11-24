"""
Summarize all Stage 4 training results
"""

import pandas as pd
from pathlib import Path
import glob

# Find all training log CSV files
stage4_dir = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")
csv_files = glob.glob(str(stage4_dir / "Stage4_training_log_*.csv"))
csv_files = [f for f in csv_files if "TEST" not in f]

results = []

for csv_file in sorted(csv_files):
    name = Path(csv_file).stem.replace("Stage4_training_log_", "")

    # Read CSV
    df = pd.read_csv(csv_file)

    # Find best epoch (highest avg of SHD and VA AUROC)
    df['avg_auroc'] = (df['val_shd_auroc'] + df['val_va_auroc']) / 2
    best_idx = df['avg_auroc'].idxmax()
    best_row = df.loc[best_idx]

    results.append({
        'Experiment': name,
        'Best Epoch': int(best_row['epoch']),
        'SHD AUROC': f"{best_row['val_shd_auroc']:.4f}",
        'VA AUROC': f"{best_row['val_va_auroc']:.4f}",
        'Avg AUROC': f"{best_row['avg_auroc']:.4f}"
    })

# Create DataFrame
results_df = pd.DataFrame(results)

# Categorize experiments
def get_category(name):
    if 'Single' in name:
        if 'Transformer' in name:
            return '1. Transformer Single-domain'
        elif 'ResNet' in name:
            return '4. ResNet Baseline'
        elif 'CNN' in name:
            return '5. CNN-BiLSTM Baseline'
    elif 'PooledERM' in name:
        return '2. Transformer Pooled'
    elif 'DANN' in name:
        return '2. Transformer Pooled'
    elif 'LODO' in name:
        return '3. Transformer LODO'
    return 'Other'

results_df['Category'] = results_df['Experiment'].apply(get_category)

# Print results by category
print("=" * 100)
print("STAGE 4 训练实验结果汇总")
print("=" * 100)
print()

for category in sorted(results_df['Category'].unique()):
    cat_df = results_df[results_df['Category'] == category].copy()
    cat_df = cat_df.drop('Category', axis=1)

    print(f"{category}")
    print("-" * 100)
    print(cat_df.to_string(index=False))
    print()

# Summary statistics
print("=" * 100)
print("汇总统计")
print("=" * 100)

# Convert AUROC strings to float for statistics
results_df['avg_auroc_num'] = results_df['Avg AUROC'].astype(float)

print(f"\n总实验数: {len(results_df)}")
print(f"平均 AUROC: {results_df['avg_auroc_num'].mean():.4f}")
print(f"最高 AUROC: {results_df['avg_auroc_num'].max():.4f} ({results_df.loc[results_df['avg_auroc_num'].idxmax(), 'Experiment']})")
print(f"最低 AUROC: {results_df['avg_auroc_num'].min():.4f} ({results_df.loc[results_df['avg_auroc_num'].idxmin(), 'Experiment']})")

print("\n" + "=" * 100)
