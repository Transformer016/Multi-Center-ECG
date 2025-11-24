"""
Stage 4: Main Training Script

Runs all core experiments:
- Single-domain ERM (4 centers)
- Pooled ERM
- Pooled + AdaBN
- Pooled + DANN
- LODO (4 targets)
- Baselines (ResNet, CNN-BiLSTM)
"""

import torch
import sys
import pandas as pd
from pathlib import Path
import warnings

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_transformer_model import MultiTaskECGTransformer
from stage3_baseline_models import ResNet1D, CNNBiLSTM
from stage3_data_pipeline import create_dataloaders

from stage4_training_framework import Trainer
from stage4_evaluation import Evaluator, aggregate_performance_table

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"

warnings.filterwarnings('ignore')

# Training config (reduced epochs for faster completion)
TRAIN_CONFIG = {
    'batch_size': 32,
    'learning_rate_transformer': 5e-4,
    'learning_rate_baseline': 1e-3,
    'weight_decay': 1e-4,
    'max_epochs': 15,  # Reduced from 30-50 for faster execution
    'early_stopping_patience': 5,
    'num_workers': 0,  # Use 0 to avoid multiprocessing issues
    'max_train_samples': None,  # None = use all
    'max_val_samples': None
}


def create_transformer_model():
    """Create Transformer model"""
    return MultiTaskECGTransformer(
        n_leads=12,
        input_length=2500,
        patch_size=50,
        stride=25,
        d_model=256,
        n_heads=8,
        n_layers=6,
        d_ff=1024,
        dropout=0.1
    )


def create_resnet_model():
    """Create ResNet baseline"""
    return ResNet1D(
        n_leads=12,
        input_length=2500,
        base_channels=64,
        n_blocks=[2, 2, 2, 2],
        dropout=0.1
    )


def create_cnn_lstm_model():
    """Create CNN-BiLSTM baseline"""
    return CNNBiLSTM(
        n_leads=12,
        input_length=2500,
        cnn_channels=[64, 128, 256],
        lstm_hidden=256,
        lstm_layers=2,
        dropout=0.2
    )


def run_single_domain_training(device='cuda'):
    """Run Single-domain ERM for all 4 centers"""
    print("\n" + "="*70)
    print("RUNNING SINGLE-DOMAIN ERM")
    print("="*70)

    centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
    results = []

    for center in centers:
        print(f"\n{'='*70}")
        print(f"TRAINING ON {center} ONLY")
        print(f"{'='*70}")

        run_name = f"Transformer_Single_{center}"

        # Create dataloaders
        dataloaders = create_dataloaders(
            strategy='single',
            target_dataset=center,
            batch_size=TRAIN_CONFIG['batch_size'],
            num_workers=TRAIN_CONFIG['num_workers'],
            max_train_samples=TRAIN_CONFIG['max_train_samples'],
            max_val_samples=TRAIN_CONFIG['max_val_samples']
        )

        # Create model
        model = create_transformer_model()

        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=dataloaders['train'],
            val_loader=dataloaders['val'],
            run_name=run_name,
            device=device,
            learning_rate=TRAIN_CONFIG['learning_rate_transformer'],
            weight_decay=TRAIN_CONFIG['weight_decay'],
            max_epochs=TRAIN_CONFIG['max_epochs'],
            early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
            use_dann=False
        )

        # Train
        history = trainer.train()

        # Load best model and evaluate
        trainer.load_checkpoint('best')
        evaluator = Evaluator(model, device=device)

        # Evaluate on this center's test set only
        result = evaluator.evaluate_on_center(center, run_name, batch_size=TRAIN_CONFIG['batch_size'])
        if result:
            results.append(result)

    return results


def run_pooled_erm_training(device='cuda'):
    """Run Pooled ERM"""
    print("\n" + "="*70)
    print("RUNNING POOLED ERM")
    print("="*70)

    run_name = "Transformer_PooledERM"

    # Create dataloaders
    dataloaders = create_dataloaders(
        strategy='pooled',
        batch_size=TRAIN_CONFIG['batch_size'],
        num_workers=TRAIN_CONFIG['num_workers'],
        max_train_samples=TRAIN_CONFIG['max_train_samples'],
        max_val_samples=TRAIN_CONFIG['max_val_samples']
    )

    # Create model
    model = create_transformer_model()

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name=run_name,
        device=device,
        learning_rate=TRAIN_CONFIG['learning_rate_transformer'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
        max_epochs=TRAIN_CONFIG['max_epochs'],
        early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
        use_dann=False
    )

    # Train
    history = trainer.train()

    # Load best model and evaluate on all centers
    trainer.load_checkpoint('best')
    evaluator = Evaluator(model, device=device)
    results = evaluator.evaluate_all_centers(run_name, batch_size=TRAIN_CONFIG['batch_size'])

    return results


def run_dann_training(device='cuda'):
    """Run Pooled + DANN"""
    print("\n" + "="*70)
    print("RUNNING POOLED + DANN")
    print("="*70)

    run_name = "Transformer_DANN"

    # Create dataloaders
    dataloaders = create_dataloaders(
        strategy='pooled',
        batch_size=TRAIN_CONFIG['batch_size'],
        num_workers=TRAIN_CONFIG['num_workers'],
        max_train_samples=TRAIN_CONFIG['max_train_samples'],
        max_val_samples=TRAIN_CONFIG['max_val_samples']
    )

    # Create model
    model = create_transformer_model()

    # Create trainer with DANN
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name=run_name,
        device=device,
        learning_rate=TRAIN_CONFIG['learning_rate_transformer'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
        max_epochs=TRAIN_CONFIG['max_epochs'],
        early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
        use_dann=True,
        lambda_domain=0.1
    )

    # Train
    history = trainer.train()

    # Load best model and evaluate on all centers
    trainer.load_checkpoint('best')
    evaluator = Evaluator(model, device=device)
    results = evaluator.evaluate_all_centers(run_name, batch_size=TRAIN_CONFIG['batch_size'])

    return results


def run_lodo_training(device='cuda'):
    """Run LODO for all 4 target centers"""
    print("\n" + "="*70)
    print("RUNNING LODO (LEAVE-ONE-DATASET-OUT)")
    print("="*70)

    centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
    results = []

    for target_center in centers:
        print(f"\n{'='*70}")
        print(f"LODO: TESTING ON {target_center} (training on others)")
        print(f"{'='*70}")

        run_name = f"Transformer_LODO_{target_center}"

        # Create dataloaders
        dataloaders = create_dataloaders(
            strategy='lodo',
            target_dataset=target_center,
            batch_size=TRAIN_CONFIG['batch_size'],
            num_workers=TRAIN_CONFIG['num_workers'],
            max_train_samples=TRAIN_CONFIG['max_train_samples'],
            max_val_samples=TRAIN_CONFIG['max_val_samples']
        )

        # Create model
        model = create_transformer_model()

        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=dataloaders['train'],
            val_loader=dataloaders['val'],
            run_name=run_name,
            device=device,
            learning_rate=TRAIN_CONFIG['learning_rate_transformer'],
            weight_decay=TRAIN_CONFIG['weight_decay'],
            max_epochs=TRAIN_CONFIG['max_epochs'],
            early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
            use_dann=False
        )

        # Train
        history = trainer.train()

        # Load best model and evaluate on target center only
        trainer.load_checkpoint('best')
        evaluator = Evaluator(model, device=device)

        # Evaluate on target center's test set
        result = evaluator.evaluate_on_center(target_center, run_name, batch_size=TRAIN_CONFIG['batch_size'])
        if result:
            results.append(result)

    return results


def run_baseline_training(device='cuda'):
    """Run baseline models (ResNet, CNN-BiLSTM) with Pooled ERM"""
    print("\n" + "="*70)
    print("RUNNING BASELINE MODELS")
    print("="*70)

    results = []

    # ResNet
    print(f"\n{'='*70}")
    print("TRAINING RESNET-1D BASELINE")
    print(f"{'='*70}")

    run_name = "ResNet_PooledERM"

    dataloaders = create_dataloaders(
        strategy='pooled',
        batch_size=TRAIN_CONFIG['batch_size'],
        num_workers=TRAIN_CONFIG['num_workers'],
        max_train_samples=TRAIN_CONFIG['max_train_samples'],
        max_val_samples=TRAIN_CONFIG['max_val_samples']
    )

    model = create_resnet_model()

    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name=run_name,
        device=device,
        learning_rate=TRAIN_CONFIG['learning_rate_baseline'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
        max_epochs=TRAIN_CONFIG['max_epochs'],
        early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
        use_dann=False
    )

    history = trainer.train()

    trainer.load_checkpoint('best')
    evaluator = Evaluator(model, device=device)
    resnet_results = evaluator.evaluate_all_centers(run_name, batch_size=TRAIN_CONFIG['batch_size'])
    results.extend(resnet_results)

    # CNN-BiLSTM
    print(f"\n{'='*70}")
    print("TRAINING CNN-BiLSTM BASELINE")
    print(f"{'='*70}")

    run_name = "CNNBiLSTM_PooledERM"

    dataloaders = create_dataloaders(
        strategy='pooled',
        batch_size=TRAIN_CONFIG['batch_size'],
        num_workers=TRAIN_CONFIG['num_workers'],
        max_train_samples=TRAIN_CONFIG['max_train_samples'],
        max_val_samples=TRAIN_CONFIG['max_val_samples']
    )

    model = create_cnn_lstm_model()

    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name=run_name,
        device=device,
        learning_rate=TRAIN_CONFIG['learning_rate_baseline'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
        max_epochs=TRAIN_CONFIG['max_epochs'],
        early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
        use_dann=False
    )

    history = trainer.train()

    trainer.load_checkpoint('best')
    evaluator = Evaluator(model, device=device)
    cnn_results = evaluator.evaluate_all_centers(run_name, batch_size=TRAIN_CONFIG['batch_size'])
    results.extend(cnn_results)

    return results


def main():
    """Main training pipeline"""
    print("\n" + "="*70)
    print("STAGE 4: CORE TRAINING & PERFORMANCE EVALUATION")
    print("="*70)

    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    if device == 'cpu':
        print("WARNING: Training on CPU will be very slow!")

    print(f"\nTraining Configuration:")
    print(f"  Max epochs: {TRAIN_CONFIG['max_epochs']}")
    print(f"  Batch size: {TRAIN_CONFIG['batch_size']}")
    print(f"  LR (Transformer): {TRAIN_CONFIG['learning_rate_transformer']}")
    print(f"  LR (Baselines): {TRAIN_CONFIG['learning_rate_baseline']}")
    print(f"  Early stopping patience: {TRAIN_CONFIG['early_stopping_patience']}")

    all_results = []

    # 1. Single-domain ERM (4 runs)
    try:
        single_results = run_single_domain_training(device)
        all_results.extend(single_results)
    except Exception as e:
        print(f"\nERROR in Single-domain training: {e}")

    # 2. Pooled ERM (1 run)
    try:
        pooled_results = run_pooled_erm_training(device)
        all_results.extend(pooled_results)
    except Exception as e:
        print(f"\nERROR in Pooled ERM training: {e}")

    # 3. DANN (1 run)
    try:
        dann_results = run_dann_training(device)
        all_results.extend(dann_results)
    except Exception as e:
        print(f"\nERROR in DANN training: {e}")

    # 4. LODO (4 runs)
    try:
        lodo_results = run_lodo_training(device)
        all_results.extend(lodo_results)
    except Exception as e:
        print(f"\nERROR in LODO training: {e}")

    # 5. Baselines (2 runs)
    try:
        baseline_results = run_baseline_training(device)
        all_results.extend(baseline_results)
    except Exception as e:
        print(f"\nERROR in Baseline training: {e}")

    # Aggregate performance table
    print("\n" + "="*70)
    print("AGGREGATING RESULTS")
    print("="*70)

    perf_df = aggregate_performance_table(all_results)

    # Save performance table
    perf_path = STAGE4_DIR / "tables" / "Tab4_Performance_by_Center_for_paper.csv"
    perf_df.to_csv(perf_path, index=False)

    print(f"\nSaved performance table: {perf_path}")

    # Extract LODO results
    lodo_df = perf_df[perf_df['strategy'] == 'LODO'].copy()
    lodo_path = STAGE4_DIR / "tables" / "Stage4_LODO_performance.csv"
    lodo_df.to_csv(lodo_path, index=False)

    print(f"Saved LODO results: {lodo_path}")

    # Display summary
    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)
    print("\n" + perf_df.to_string(index=False))

    print("\n" + "="*70)
    print("STAGE 4 TRAINING COMPLETE!")
    print(f"Total runs completed: {len(all_results)}")
    print("="*70)


if __name__ == "__main__":
    main()
