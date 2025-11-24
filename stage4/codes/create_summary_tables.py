"""
Create publication-ready summary tables from Stage 4 results
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Read CI results
TABLES_DIR = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")
df = pd.read_csv(TABLES_DIR / "Stage4_test_performance_with_CI.csv")

print("=" * 100)
print("STAGE 4: SUMMARY TABLES FOR PUBLICATION")
print("=" * 100)
print()

# ============================================================================
# Table 1: Main results - Transformer models only (for main paper)
# ============================================================================
print("TABLE 1: Main Results - Transformer Models with 95% CI")
print("-" * 100)

transformer_df = df[df['Experiment'].str.contains('Transformer')].copy()

# Group by strategy
strategies = {
    'Single-Center': transformer_df[transformer_df['Experiment'].str.contains('Single')],
    'Pooled ERM': transformer_df[transformer_df['Experiment'] == 'Transformer_PooledERM'],
    'LODO': transformer_df[transformer_df['Experiment'].str.contains('LODO_target')],
    'DANN (λ=0.1)': transformer_df[transformer_df['Experiment'] == 'Transformer_DANN'],
    'DANN (λ=0.05)': transformer_df[transformer_df['Experiment'] == 'Transformer_DANN_lambda0.05']
}

summary_rows = []

for strategy_name, strategy_df in strategies.items():
    if len(strategy_df) == 0:
        continue

    # For single-center, show each center's in-domain result
    if strategy_name == 'Single-Center':
        for center in ['Chapman', 'Georgia', 'PTBXL', 'Zheng']:
            exp_name = f'Transformer_Single_{center}'
            row_data = strategy_df[(strategy_df['Experiment'] == exp_name) &
                                  (strategy_df['Test_Center'] == center)]
            if len(row_data) > 0:
                row = row_data.iloc[0]
                summary_rows.append({
                    'Strategy': f'Single ({center})',
                    'Test Center': center,
                    'SHD AUROC': f"{row['SHD_AUROC']} {row['SHD_95CI']}",
                    'VA AUROC': f"{row['VA_AUROC']} {row['VA_95CI']}",
                    'Average': row['Avg_AUROC']
                })

    # For multi-center strategies, show average across all test centers
    else:
        for center in ['Chapman', 'Georgia', 'PTBXL', 'Zheng']:
            center_data = strategy_df[strategy_df['Test_Center'] == center]
            if len(center_data) > 0:
                # Average across experiments for this test center
                avg_row = {
                    'Strategy': strategy_name,
                    'Test Center': center,
                    'SHD AUROC': f"{center_data['SHD_AUROC'].apply(lambda x: float(x)).mean():.4f}",
                    'VA AUROC': f"{center_data['VA_AUROC'].apply(lambda x: float(x)).mean():.4f}",
                    'Average': f"{center_data['Avg_AUROC'].apply(lambda x: float(x)).mean():.4f}"
                }
                summary_rows.append(avg_row)

summary_table1 = pd.DataFrame(summary_rows)
print(summary_table1.to_string(index=False))
print()

# Save Table 1
summary_table1.to_csv(TABLES_DIR / "Stage4_Table1_Main_Results.csv", index=False)
print(f"✅ Saved: Stage4_Table1_Main_Results.csv")
print()

# ============================================================================
# Table 2: Baseline model comparison (Transformer vs ResNet vs CNN-BiLSTM)
# ============================================================================
print("TABLE 2: Model Architecture Comparison on PTBXL Single-Center")
print("-" * 100)

model_comparison = []
for model in ['Transformer', 'ResNet', 'CNN_BiLSTM']:
    exp_name = f'{model}_Single_PTBXL'
    model_data = df[df['Experiment'] == exp_name]

    for center in ['Chapman', 'Georgia', 'PTBXL', 'Zheng']:
        row = model_data[model_data['Test_Center'] == center]
        if len(row) > 0:
            row = row.iloc[0]
            model_comparison.append({
                'Model': model,
                'Test Center': center,
                'SHD AUROC': row['SHD_AUROC'],
                'VA AUROC': row['VA_AUROC'],
                'Average': row['Avg_AUROC']
            })

table2 = pd.DataFrame(model_comparison)
print(table2.to_string(index=False))
print()

# Save Table 2
table2.to_csv(TABLES_DIR / "Stage4_Table2_Model_Comparison.csv", index=False)
print(f"✅ Saved: Stage4_Table2_Model_Comparison.csv")
print()

# ============================================================================
# Table 3: LODO detailed results (leave-one-dataset-out analysis)
# ============================================================================
print("TABLE 3: Leave-One-Dataset-Out (LODO) Analysis")
print("-" * 100)

lodo_rows = []
for target_center in ['Chapman', 'Georgia', 'PTBXL', 'Zheng']:
    exp_name = f'Transformer_LODO_target_{target_center}'
    lodo_data = df[df['Experiment'] == exp_name]

    for test_center in ['Chapman', 'Georgia', 'PTBXL', 'Zheng']:
        row = lodo_data[lodo_data['Test_Center'] == test_center]
        if len(row) > 0:
            row = row.iloc[0]
            lodo_rows.append({
                'Held-Out Center': target_center,
                'Test Center': test_center,
                'SHD AUROC': row['SHD_AUROC'],
                'VA AUROC': row['VA_AUROC'],
                'Average': row['Avg_AUROC'],
                'In-Domain': '✓' if target_center == test_center else ''
            })

table3 = pd.DataFrame(lodo_rows)
print(table3.to_string(index=False))
print()

# Save Table 3
table3.to_csv(TABLES_DIR / "Stage4_Table3_LODO_Analysis.csv", index=False)
print(f"✅ Saved: Stage4_Table3_LODO_Analysis.csv")
print()

# ============================================================================
# Table 4: Best results per test center (highlight top performer)
# ============================================================================
print("TABLE 4: Best Performance per Test Center")
print("-" * 100)

best_results = []
for center in ['Chapman', 'Georgia', 'PTBXL', 'Zheng']:
    center_data = df[df['Test_Center'] == center].copy()
    center_data['Avg_AUROC_float'] = center_data['Avg_AUROC'].apply(lambda x: float(x))

    # Get top 3 for this center
    top3 = center_data.nlargest(3, 'Avg_AUROC_float')

    for idx, row in top3.iterrows():
        best_results.append({
            'Test Center': center,
            'Rank': len(best_results) % 3 + 1,
            'Experiment': row['Experiment'],
            'SHD AUROC': row['SHD_AUROC'],
            'VA AUROC': row['VA_AUROC'],
            'Average': row['Avg_AUROC']
        })

table4 = pd.DataFrame(best_results)
print(table4.to_string(index=False))
print()

# Save Table 4
table4.to_csv(TABLES_DIR / "Stage4_Table4_Best_Results.csv", index=False)
print(f"✅ Saved: Stage4_Table4_Best_Results.csv")
print()

# ============================================================================
# Summary Statistics
# ============================================================================
print("=" * 100)
print("SUMMARY STATISTICS")
print("=" * 100)

# Overall best
df['Avg_AUROC_float'] = df['Avg_AUROC'].apply(lambda x: float(x))
best_overall = df.loc[df['Avg_AUROC_float'].idxmax()]
print(f"\n🏆 Best Overall Performance:")
print(f"   Experiment: {best_overall['Experiment']}")
print(f"   Test Center: {best_overall['Test_Center']}")
print(f"   Average AUROC: {best_overall['Avg_AUROC']}")
print(f"   SHD AUROC: {best_overall['SHD_AUROC']} {best_overall['SHD_95CI']}")
print(f"   VA AUROC: {best_overall['VA_AUROC']} {best_overall['VA_95CI']}")

# Average performance by strategy
print("\n📊 Average Performance by Strategy:")
for strategy in ['DANN_lambda0.05', 'DANN', 'PooledERM', 'LODO', 'Single']:
    if strategy == 'DANN_lambda0.05':
        strategy_data = df[df['Experiment'] == 'Transformer_DANN_lambda0.05']
        display_name = 'DANN (λ=0.05)'
    elif strategy == 'DANN':
        strategy_data = df[df['Experiment'] == 'Transformer_DANN']
        display_name = 'DANN (λ=0.1)'
    elif strategy == 'PooledERM':
        strategy_data = df[df['Experiment'] == 'Transformer_PooledERM']
        display_name = 'Pooled ERM'
    elif strategy == 'LODO':
        strategy_data = df[df['Experiment'].str.contains('LODO_target')]
        display_name = 'LODO (avg)'
    else:
        strategy_data = df[df['Experiment'].str.contains('Single')]
        display_name = 'Single-Center (avg)'

    if len(strategy_data) > 0:
        avg_auroc = strategy_data['Avg_AUROC_float'].mean()
        print(f"   {display_name:20s}: {avg_auroc:.4f}")

print("\n" + "=" * 100)
print("✅ All summary tables generated successfully!")
print("=" * 100)
