"""
Test Script: Compare batch_size=64 vs batch_size=32

Run a few experiments with larger batch_size to evaluate:
- Training speed (should be ~1.5x faster)
- Stability (check for NaN)
- Final performance (AUROC)
"""

import torch
import sys
from pathlib import Path
import warnings
import gc
from datetime import datetime

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_transformer_model import MultiTaskECGTransformer
from stage3_data_pipeline import create_dataloaders
from stage4_training_framework import Trainer
from stage4_evaluation import Evaluator

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"

warnings.filterwarnings('ignore')

# TEST CONFIG: batch_size=64
TEST_CONFIG = {
    'batch_size': 64,  # Testing larger batch
    'learning_rate_transformer': 1.4e-4,  # Scaled by sqrt(2)
    'weight_decay': 1e-4,
    'max_epochs': 15,
    'early_stopping_patience': 5,
    'num_workers': 0
}


def run_test_experiment(exp_type, center, device='cuda'):
    """Run single test experiment with batch_size=64"""

    print(f"\n{'='*70}")
    print(f"TEST: {exp_type.upper()}")
    if center:
        print(f"CENTER: {center}")
    print(f"Config: batch_size={TEST_CONFIG['batch_size']}, lr={TEST_CONFIG['learning_rate_transformer']}")
    print(f"{'='*70}")

    # Create model
    model = MultiTaskECGTransformer(
        n_leads=12, input_length=2500, patch_size=50, stride=25,
        d_model=256, n_heads=8, n_layers=6, d_ff=1024, dropout=0.1
    ).to(device)

    # Create dataloaders
    if exp_type == 'single':
        run_name = f"TEST_BS64_Single_{center}"
        dataloaders = create_dataloaders(
            strategy='single',
            target_dataset=center,
            batch_size=TEST_CONFIG['batch_size'],
            num_workers=TEST_CONFIG['num_workers']
        )
    elif exp_type == 'lodo':
        run_name = f"TEST_BS64_LODO_{center}"
        dataloaders = create_dataloaders(
            strategy='lodo',
            target_dataset=center,
            batch_size=TEST_CONFIG['batch_size'],
            num_workers=TEST_CONFIG['num_workers']
        )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name=run_name,
        device=device,
        learning_rate=TEST_CONFIG['learning_rate_transformer'],
        weight_decay=TEST_CONFIG['weight_decay'],
        max_epochs=TEST_CONFIG['max_epochs'],
        early_stopping_patience=TEST_CONFIG['early_stopping_patience'],
        use_dann=False,
        lambda_domain=0.0
    )

    # Train
    print("\nStarting training...")
    start_time = datetime.now()
    history = trainer.train()
    elapsed = (datetime.now() - start_time).total_seconds() / 60

    print(f"\n✓ Training complete!")
    print(f"  Best epoch: {trainer.best_epoch}")
    print(f"  Best val AUROC: {trainer.best_val_metric:.4f}")
    print(f"  Total time: {elapsed:.1f} minutes")

    # Clean up
    del model, trainer, dataloaders
    torch.cuda.empty_cache()
    gc.collect()

    return {
        'exp_type': exp_type,
        'center': center,
        'best_epoch': trainer.best_epoch,
        'best_auroc': trainer.best_val_metric,
        'time_minutes': elapsed
    }


def main():
    """Run test experiments with batch_size=64"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"{'='*70}")
    print(f"BATCH SIZE COMPARISON TEST")
    print(f"{'='*70}")
    print(f"Testing batch_size=64 with lr=1.4e-4")
    print(f"Compare against baseline: batch_size=32, lr=1e-4")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    test_experiments = [
        ('single', 'PTBXL'),
        ('single', 'Zheng'),
        ('lodo', 'PTBXL'),
    ]

    results = []

    for exp_type, center in test_experiments:
        try:
            result = run_test_experiment(exp_type, center, device)
            results.append(result)

            print(f"\n{'='*70}")
            print(f"RESULT: {exp_type}_{center}")
            print(f"  Best AUROC: {result['best_auroc']:.4f}")
            print(f"  Time: {result['time_minutes']:.1f} min")
            print(f"{'='*70}\n")

        except Exception as e:
            print(f"\n❌ ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print(f"\n{'='*70}")
    print("TEST SUMMARY - batch_size=64")
    print(f"{'='*70}")
    for r in results:
        print(f"{r['exp_type']}_{r['center']:8s}: AUROC={r['best_auroc']:.4f}, Time={r['time_minutes']:.1f}min")
    print(f"{'='*70}")
    print("Compare these results with batch_size=32 baseline")
    print("Check for: speed improvement, stability, performance")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
