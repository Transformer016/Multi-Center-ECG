"""
Update Tab4 to include metric description in column headers
"""

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_TABLES = PROJECT_ROOT / "stage4" / "tables"

print("Updating Tab4 to include metric description...")

# Load the table
tab4 = pd.read_csv(STAGE4_TABLES / 'Tab4_LODO_Performance_sup.csv')

print(f"Original columns: {tab4.columns.tolist()}")

# Rename columns to include metric description
# Option 1: Add "(Avg AUROC)" to test center columns
new_columns = {
    'Held-Out Center': 'Held-Out Center (Training)',
    'Chapman': 'Chapman (Avg AUROC)',
    'Georgia': 'Georgia (Avg AUROC)',
    'PTBXL': 'PTBXL (Avg AUROC)',
    'Zheng': 'Zheng (Avg AUROC)'
}

tab4 = tab4.rename(columns=new_columns)

print(f"New columns: {tab4.columns.tolist()}")

# Save the updated table
tab4.to_csv(STAGE4_TABLES / 'Tab4_LODO_Performance_sup.csv', index=False)

print("\n✅ Tab4 updated with metric descriptions")
print("\nTable preview:")
print(tab4)
