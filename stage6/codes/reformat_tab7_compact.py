"""
Reformat Tab7 to be more compact with CI in brackets format
"""

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE6_TABLES = PROJECT_ROOT / "stage6" / "tables"

print("Reformatting Tab7 to compact format with bracketed CIs...")

# Load the table
tab7 = pd.read_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv')

print(f"Original shape: {tab7.shape}")
print(f"Original columns: {tab7.columns.tolist()}")

# Create new dataframe with compact format
compact_data = []

for _, row in tab7.iterrows():
    # Format CI as [lower, upper]
    qrs_ci = f"[{row['QRS_ratio_CI_lower']:.3f}, {row['QRS_ratio_CI_upper']:.3f}]"
    stt_ci = f"[{row['STT_ratio_CI_lower']:.3f}, {row['STT_ratio_CI_upper']:.3f}]"

    compact_data.append({
        'Center': row['Center'],
        'Strategy': row['Model'],  # Rename Model to Strategy
        'Task': row['Task'],
        'QRS ratio': round(row['QRS_ratio_mean'], 3),
        'QRS 95% CI': qrs_ci,
        'ST-T ratio': round(row['STT_ratio_mean'], 3),
        'ST-T 95% CI': stt_ci,
        'N': int(row['N_samples'])
    })

# Create new dataframe
tab7_compact = pd.DataFrame(compact_data)

print(f"\nNew shape: {tab7_compact.shape}")
print(f"New columns: {tab7_compact.columns.tolist()}")

# Save the updated table
tab7_compact.to_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv', index=False)

print("\n✅ Tab7 reformatted to compact format")
print("\nSample rows:")
print(tab7_compact.head(3))
