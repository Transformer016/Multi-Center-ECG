"""
Reformat Stage 6 tables to keep 3 decimal places
"""

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE6_TABLES = PROJECT_ROOT / "stage6" / "tables"

print("Reformatting Stage 6 tables to 3 decimal places...")

# Tab7: Attention Ratio by Center
print("\nProcessing Tab7_Attention_Ratio_by_Center_for_paper.csv...")
tab7 = pd.read_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv')

# Columns to round (all numeric columns except N_samples)
numeric_cols = ['QRS_ratio_mean', 'QRS_ratio_CI_lower', 'QRS_ratio_CI_upper',
                'STT_ratio_mean', 'STT_ratio_CI_lower', 'STT_ratio_CI_upper']

for col in numeric_cols:
    tab7[col] = tab7[col].round(3)

tab7.to_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv', index=False)
print(f"✅ Tab7 updated: {len(tab7)} rows")

# Tab8: IDSS by Strategy
print("\nProcessing Tab8_IDSS_by_Strategy_sup.csv...")
tab8 = pd.read_csv(STAGE6_TABLES / 'Tab8_IDSS_by_Strategy_sup.csv')

# Round IDSS column to 3 decimal places
tab8['IDSS'] = tab8['IDSS'].round(3)

tab8.to_csv(STAGE6_TABLES / 'Tab8_IDSS_by_Strategy_sup.csv', index=False)
print(f"✅ Tab8 updated: {len(tab8)} rows")

print("\n✅ All tables reformatted to 3 decimal places")
