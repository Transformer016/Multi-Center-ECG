"""
Quick verification of LODO_Chapman data pipeline using metadata only
"""

import pandas as pd
from pathlib import Path

# Load metadata
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE1_DIR = PROJECT_ROOT / "stage1"
metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
metadata_df = pd.read_csv(metadata_path)

print("="*70)
print("VERIFYING LODO_CHAPMAN DATA PIPELINE (METADATA ONLY)")
print("="*70)

# LODO_Chapman configuration
target_dataset = 'Chapman'
source_datasets = ['Georgia', 'PTBXL', 'Zheng']

print(f"\nTarget dataset: {target_dataset}")
print(f"Source datasets: {source_datasets}")

# Expected training data: source datasets, train split
train_expected = metadata_df[
    (metadata_df['dataset_name'].isin(source_datasets)) &
    (metadata_df['split'] == 'train')
]

print("\n" + "-"*70)
print("EXPECTED TRAINING DATA:")
print("-"*70)
print(f"Total records: {len(train_expected)}")
for dataset in source_datasets:
    count = len(train_expected[train_expected['dataset_name'] == dataset])
    print(f"  {dataset}: {count}")

# Expected validation data: target dataset, val split
val_expected = metadata_df[
    (metadata_df['dataset_name'] == target_dataset) &
    (metadata_df['split'] == 'val')
]

print("\n" + "-"*70)
print("EXPECTED VALIDATION DATA:")
print("-"*70)
print(f"Total records: {len(val_expected)}")
print(f"  {target_dataset}: {len(val_expected)}")

# Critical check: verify no Chapman in training
chapman_in_training = metadata_df[
    (metadata_df['dataset_name'] == target_dataset) &
    (metadata_df['split'] == 'train')
]

print("\n" + "="*70)
print("DATA LEAKAGE CHECK:")
print("="*70)
if len(chapman_in_training) > 0:
    print(f"⚠️  WARNING: Chapman has {len(chapman_in_training)} train records")
    print(f"    These records should NOT be used in LODO_Chapman training")
    print(f"    LODO should only use: {source_datasets}")
else:
    print("ℹ️  Chapman has no train split (using other datasets)")

# Compare Chapman train vs val statistics
print("\n" + "-"*70)
print("CHAPMAN DATA DISTRIBUTION:")
print("-"*70)
chapman_splits = metadata_df[metadata_df['dataset_name'] == 'Chapman']['split'].value_counts()
print(f"Total Chapman records: {len(metadata_df[metadata_df['dataset_name'] == 'Chapman'])}")
for split, count in chapman_splits.items():
    print(f"  {split}: {count}")

# Check label distribution in Chapman val vs train
chapman_train = metadata_df[
    (metadata_df['dataset_name'] == 'Chapman') &
    (metadata_df['split'] == 'train')
]
chapman_val = metadata_df[
    (metadata_df['dataset_name'] == 'Chapman') &
    (metadata_df['split'] == 'val')
]

if len(chapman_train) > 0:
    print("\n" + "-"*70)
    print("CHAPMAN LABEL COMPARISON (Train vs Val):")
    print("-"*70)

    # Compare SHD labels
    shd_labels = ['SHD_MI', 'SHD_LVH', 'SHD_BBB', 'SHD_CD', 'SHD_STTC']
    print("\nSHD Labels:")
    print(f"{'Label':<15} {'Train %':>10} {'Val %':>10} {'Difference':>12}")
    print("-" * 50)
    for label in shd_labels:
        train_pct = chapman_train[label].mean() * 100
        val_pct = chapman_val[label].mean() * 100
        diff = val_pct - train_pct
        print(f"{label:<15} {train_pct:>9.2f}% {val_pct:>9.2f}% {diff:>+11.2f}%")

print("\n" + "="*70)
print("CONCLUSION:")
print("="*70)
print("✅ LODO_Chapman training uses: Georgia + PTBXL + Zheng (train split)")
print("✅ LODO_Chapman validation uses: Chapman (val split)")
print(f"   Training size: {len(train_expected)} records")
print(f"   Validation size: {len(val_expected)} records")
print("\n❓ Question: Why does LODO_Chapman (0.9726) perform better than")
print("   Single_Chapman (0.8650) on the same Chapman val split?")
print("\nPossible explanations:")
print("  1. Multi-center training learns more robust features")
print("  2. Single_Chapman overfits to Chapman training distribution")
print("  3. Chapman val split is easier than train split (check label dist above)")
print("  4. Larger training set (21K vs 2.8K) provides better generalization")
print("="*70)
