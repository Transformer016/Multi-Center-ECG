"""
Reformat Stage 4 tables to keep 3 decimal places
"""

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_TABLES = PROJECT_ROOT / "stage4" / "tables"

print("Reformatting Stage 4 tables to 3 decimal places...")

# Tab3: Strategy Performance by Center
print("\nProcessing Tab3_Strategy_Performance_by_Center_for_paper.csv...")
tab3 = pd.read_csv(STAGE4_TABLES / 'Tab3_Strategy_Performance_by_Center_for_paper.csv')

print(f"Original shape: {tab3.shape}")
print(f"Columns: {tab3.columns.tolist()}")

# Numeric columns to round (all AUROC columns)
numeric_cols_tab3 = ['SHD AUROC', 'VA AUROC', 'Average AUROC']

for col in numeric_cols_tab3:
    if col in tab3.columns:
        tab3[col] = tab3[col].round(3)
        print(f"  ✓ Rounded {col} to 3 decimals")

tab3.to_csv(STAGE4_TABLES / 'Tab3_Strategy_Performance_by_Center_for_paper.csv', index=False)
print(f"✅ Tab3 updated: {len(tab3)} rows")

# Tab4: LODO Performance
print("\nProcessing Tab4_LODO_Performance_sup.csv...")
tab4 = pd.read_csv(STAGE4_TABLES / 'Tab4_LODO_Performance_sup.csv')

print(f"Original shape: {tab4.shape}")
print(f"Columns: {tab4.columns.tolist()}")

# All columns except the first one (Held-Out Center) are numeric
numeric_cols_tab4 = tab4.columns[1:].tolist()

for col in numeric_cols_tab4:
    tab4[col] = tab4[col].round(3)
    print(f"  ✓ Rounded {col} to 3 decimals")

tab4.to_csv(STAGE4_TABLES / 'Tab4_LODO_Performance_sup.csv', index=False)
print(f"✅ Tab4 updated: {len(tab4)} rows")

print("\n✅ All Stage 4 tables reformatted to 3 decimal places")
