"""
Reformat Stage 5 Tab5 to keep 3 decimal places
"""

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE5_TABLES = PROJECT_ROOT / "stage5" / "tables"

print("Reformatting Tab5_Calibration_Metrics_for_paper.csv to 3 decimal places...")

# Load the table
tab5 = pd.read_csv(STAGE5_TABLES / 'Tab5_Calibration_Metrics_for_paper.csv')

print(f"Original shape: {tab5.shape}")
print(f"Columns: {tab5.columns.tolist()}")

# Numeric columns to round
numeric_cols = ['Brier score', 'Calibration slope', 'Calibration intercept', 'ECE']

# Round all numeric columns to 3 decimal places
for col in numeric_cols:
    if col in tab5.columns:
        tab5[col] = tab5[col].round(3)
        print(f"  ✓ Rounded {col} to 3 decimals")

# Save the updated table
tab5.to_csv(STAGE5_TABLES / 'Tab5_Calibration_Metrics_for_paper.csv', index=False)

print(f"\n✅ Tab5 updated: {len(tab5)} rows")
print("\nSample rows:")
print(tab5.head(3))
