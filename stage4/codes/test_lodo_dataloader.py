"""
Quick test to verify LODO data loading works
"""

import sys
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_data_pipeline import create_dataloaders
import time

print("="*70)
print("Testing LODO dataloader creation")
print("="*70)

try:
    print("\nCreating LODO dataloaders with target=PTBXL...")
    start = time.time()

    dataloaders = create_dataloaders(
        strategy='lodo',
        target_dataset='PTBXL',
        batch_size=32,
        num_workers=0
    )

    elapsed = time.time() - start
    print(f"✓ Dataloaders created in {elapsed:.2f}s")

    print(f"\nTrain loader batches: {len(dataloaders['train'])}")
    print(f"Val loader batches: {len(dataloaders['val'])}")

    print("\nLoading first training batch...")
    start = time.time()
    batch = next(iter(dataloaders['train']))
    elapsed = time.time() - start

    print(f"✓ First batch loaded in {elapsed:.2f}s")
    print(f"  Batch signal shape: {batch['signal'].shape}")
    print(f"  Batch center_ids: {batch['center_id'].unique()}")

    print("\nLoading first validation batch...")
    start = time.time()
    val_batch = next(iter(dataloaders['val']))
    elapsed = time.time() - start

    print(f"✓ First val batch loaded in {elapsed:.2f}s")
    print(f"  Val batch signal shape: {val_batch['signal'].shape}")
    print(f"  Val batch center_ids: {val_batch['center_id'].unique()}")

    print("\n" + "="*70)
    print("LODO DATA LOADING: OK")
    print("="*70)

except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
