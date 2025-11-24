"""
Generate Tab2, Tab3, Tab4 for paper
"""

import pandas as pd
import numpy as np
from pathlib import Path

STAGE2_TABLES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage2/tables")
STAGE4_TABLES = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")

print("Generating paper-ready tables...")
print()

# ============================================================================
# TAB2 - Domain and Label Statistics (Stage2, Supplementary)
# ============================================================================
print("Tab2: Domain and Label Statistics (supplementary)...")

# Load domain statistics
df_domain = pd.read_csv(STAGE2_TABLES / "Stage2_domain_statistics.csv")
df_domain = df_domain[['dataset_name', 'amplitude_median', 'amplitude_IQR',
                       'HR_median', 'HR_IQR']].copy()

# Load label statistics and pivot
df_labels = pd.read_csv(STAGE2_TABLES / "Stage2_label_statistics.csv")

# Pivot to get one row per dataset
label_pivot = df_labels.pivot(index='dataset_name', columns='label_name',
                               values='prevalence_percent').reset_index()

# Merge
tab2 = pd.merge(df_domain, label_pivot, on='dataset_name', how='outer')

# Rename columns to human-readable format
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

tab2 = tab2.rename(columns=column_mapping)

# Round numeric values
for col in tab2.columns:
    if col != 'Dataset' and col in tab2.columns:
        tab2[col] = tab2[col].round(2)

# Save
tab2.to_csv(STAGE2_TABLES / "Tab2_Domain_and_Label_Statistics_sup.csv", index=False)
print(f"✅ Saved: Tab2_Domain_and_Label_Statistics_sup.csv ({len(tab2)} rows, {len(tab2.columns)} columns)")

# ============================================================================
# TAB3 - Strategy Performance by Center (Stage4, Main Paper)
# ============================================================================
print("Tab3: Strategy Performance by Center (main paper)...")

# Load full results with CI
df_main = pd.read_csv(STAGE4_TABLES / "Stage4_test_performance_with_CI.csv")
df_main['Avg_AUROC_float'] = df_main['Avg_AUROC'].astype(float)

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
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

    # LODO (average across LODO experiments)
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
# TAB4 - LODO Performance Matrix (Stage4, Supplementary)
# ============================================================================
print("Tab4: LODO Performance (supplementary)...")

# Load LODO detailed results
df_lodo = pd.read_csv(STAGE4_TABLES / "Stage4_Table3_LODO_Analysis.csv")

# Create matrix
tab4_data = []
for held_out in centers:
    row_data = {'Held-Out Center': held_out}
    for test_center in centers:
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
print("=" * 80)
print("✅ ALL TABLES GENERATED SUCCESSFULLY")
print("=" * 80)
