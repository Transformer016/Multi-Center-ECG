"""
Reformat Tab7 to be more compact with CI in brackets format (no quotes)
Using dash instead of comma to avoid CSV quoting
"""

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE6_TABLES = PROJECT_ROOT / "stage6" / "tables"

print("Reformatting Tab7 to compact format with bracketed CIs (no quotes)...")

# Load the table
tab7 = pd.read_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv')

print(f"Original shape: {tab7.shape}")
print(f"Original columns: {tab7.columns.tolist()}")

# Create new dataframe with compact format using dash separator to avoid quotes
compact_data = []

for _, row in tab7.iterrows():
    # Parse existing CI format and reformat with dash
    qrs_ci_str = row['QRS 95% CI']
    stt_ci_str = row['ST-T 95% CI']

    # Extract lower and upper bounds
    qrs_lower = float(qrs_ci_str.split(',')[0].strip('[').strip('"'))
    qrs_upper = float(qrs_ci_str.split(',')[1].strip(']').strip('"').strip())
    stt_lower = float(stt_ci_str.split(',')[0].strip('[').strip('"'))
    stt_upper = float(stt_ci_str.split(',')[1].strip(']').strip('"').strip())

    # Format with dash instead of comma
    qrs_ci = f"[{qrs_lower:.3f}-{qrs_upper:.3f}]"
    stt_ci = f"[{stt_lower:.3f}-{stt_upper:.3f}]"

    compact_data.append({
        'Center': row['Center'],
        'Strategy': row['Strategy'],
        'Task': row['Task'],
        'QRS ratio': round(row['QRS ratio'], 3),
        'QRS 95% CI': qrs_ci,
        'ST-T ratio': round(row['ST-T ratio'], 3),
        'ST-T 95% CI': stt_ci,
        'N': int(row['N'])
    })

# Create new dataframe
tab7_compact = pd.DataFrame(compact_data)

print(f"\nNew shape: {tab7_compact.shape}")
print(f"New columns: {tab7_compact.columns.tolist()}")

# Save normally - no commas in CI so no quotes
tab7_compact.to_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv', index=False)

print("\n✅ Tab7 reformatted to compact format (no quotes, using dash)")
print("\nSample rows:")
print(tab7_compact.head(3))
