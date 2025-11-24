"""
Verify LODO_Chapman data pipeline - check for data leakage
"""

import sys
import pandas as pd
from pathlib import Path

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_data_pipeline import create_dataloaders

# Load metadata
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE1_DIR = PROJECT_ROOT / "stage1"
metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
metadata_df = pd.read_csv(metadata_path)

print("="*70)
print("VERIFYING LODO_CHAPMAN DATA PIPELINE")
print("="*70)

# Create LODO_Chapman dataloaders
print("\nCreating LODO_Chapman dataloaders...")
dataloaders = create_dataloaders(
    strategy='lodo',
    target_dataset='Chapman',
    batch_size=32,
    num_workers=0
)

train_loader = dataloaders['train']
val_loader = dataloaders['val']

print(f"\nTraining loader: {len(train_loader.dataset)} samples")
print(f"Validation loader: {len(val_loader.dataset)} samples")

# Check training dataset composition
print("\n" + "-"*70)
print("TRAINING SET COMPOSITION:")
print("-"*70)

train_dataset_counts = {}
for idx in range(len(train_loader.dataset)):
    sample = train_loader.dataset[idx]
    dataset_name = sample['metadata']['dataset_name']
    train_dataset_counts[dataset_name] = train_dataset_counts.get(dataset_name, 0) + 1

for dataset, count in sorted(train_dataset_counts.items()):
    print(f"  {dataset}: {count} records")

# Check validation dataset composition
print("\n" + "-"*70)
print("VALIDATION SET COMPOSITION:")
print("-"*70)

val_dataset_counts = {}
for idx in range(len(val_loader.dataset)):
    sample = val_loader.dataset[idx]
    dataset_name = sample['metadata']['dataset_name']
    val_dataset_counts[dataset_name] = val_dataset_counts.get(dataset_name, 0) + 1

for dataset, count in sorted(val_dataset_counts.items()):
    print(f"  {dataset}: {count} records")

# Critical check: Chapman should NOT be in training set
print("\n" + "="*70)
if 'Chapman' in train_dataset_counts:
    print("❌ ERROR: Chapman found in LODO training set! DATA LEAKAGE!")
    print(f"   Chapman training records: {train_dataset_counts['Chapman']}")
else:
    print("✅ VERIFIED: No Chapman records in LODO training set")

# Critical check: Chapman should be the ONLY dataset in validation
if val_dataset_counts.keys() == {'Chapman'}:
    print("✅ VERIFIED: Only Chapman in validation set")
    print(f"   Chapman validation records: {val_dataset_counts['Chapman']}")
else:
    print("❌ ERROR: Multiple datasets in validation!")
    print(f"   Datasets: {list(val_dataset_counts.keys())}")

print("="*70)

# Additional check: verify expected counts from metadata
print("\n" + "-"*70)
print("METADATA VERIFICATION:")
print("-"*70)

# Expected: Train on Georgia+PTBXL+Zheng train split
source_train = metadata_df[
    (metadata_df['dataset_name'].isin(['Georgia', 'PTBXL', 'Zheng'])) &
    (metadata_df['split'] == 'train')
]
print(f"Expected source training records: {len(source_train)}")
print(f"  Breakdown: {source_train.groupby('dataset_name').size().to_dict()}")

# Expected: Validate on Chapman val split
chapman_val = metadata_df[
    (metadata_df['dataset_name'] == 'Chapman') &
    (metadata_df['split'] == 'val')
]
print(f"\nExpected Chapman validation records: {len(chapman_val)}")

print("\n" + "="*70)
print("VERIFICATION COMPLETE")
print("="*70)
