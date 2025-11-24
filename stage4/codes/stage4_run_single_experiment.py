"""
Stage 4: Run Single Experiment

Run one training experiment at a time to avoid memory issues
"""

import torch
import sys
import argparse
from pathlib import Path
import warnings
import gc

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_transformer_model import MultiTaskECGTransformer
from stage3_baseline_models import ResNet1D, CNNBiLSTM
from stage3_data_pipeline import create_dataloaders

from stage4_training_framework import Trainer
from stage4_evaluation import Evaluator

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"

warnings.filterwarnings('ignore')

# Training config
TRAIN_CONFIG = {
    'batch_size': 32,  # Keep at 32 for stability
    'learning_rate_transformer': 1e-4,  # Conservative LR for LODO stability
    'learning_rate_baseline': 1e-4,  # Reduced from 1e-3 to prevent NaN
    'weight_decay': 1e-4,
    'max_epochs': 15,
    'early_stopping_patience': 5,
    'num_workers': 0
}


def create_model(model_type='transformer'):
    """Create model based on type"""
    if model_type == 'transformer':
        return MultiTaskECGTransformer(
            n_leads=12, input_length=2500, patch_size=50, stride=25,
            d_model=256, n_heads=8, n_layers=6, d_ff=1024, dropout=0.1
        )
    elif model_type == 'resnet':
        return ResNet1D(
            n_leads=12, input_length=2500, base_channels=64,
            n_blocks=[2, 2, 2, 2], dropout=0.1
        )
    elif model_type == 'cnn_lstm':
        return CNNBiLSTM(
            n_leads=12, input_length=2500, cnn_channels=[64, 128, 256],
            lstm_hidden=256, lstm_layers=2, dropout=0.2
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_experiment(exp_type, center=None, model_type='transformer', device='cuda', lambda_domain=None):
    """
    Run single experiment

    Args:
        exp_type: 'single', 'pooled', 'dann', or 'lodo'
        center: Center name (required for 'single' and 'lodo')
        model_type: 'transformer', 'resnet', or 'cnn_lstm'
        device: Device to use
        lambda_domain: Domain adversarial weight (for DANN experiments)
    """
    print("\n" + "="*70)
    print(f"EXPERIMENT: {exp_type.upper()}")
    if center:
        print(f"CENTER: {center}")
    print(f"MODEL: {model_type.upper()}")
    print("="*70)

    # Create model
    model = create_model(model_type).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Model name prefix
    model_prefix = {
        'transformer': 'Transformer',
        'resnet': 'ResNet',
        'cnn_lstm': 'CNN_BiLSTM'
    }[model_type]

    # Create dataloaders based on experiment type
    if exp_type == 'single':
        if not center:
            raise ValueError("Center required for single-domain training")
        run_name = f"{model_prefix}_Single_{center}"
        dataloaders = create_dataloaders(
            strategy='single',
            target_dataset=center,
            batch_size=TRAIN_CONFIG['batch_size'],
            num_workers=TRAIN_CONFIG['num_workers']
        )
        use_dann = False

    elif exp_type == 'pooled':
        run_name = f"{model_prefix}_PooledERM"
        dataloaders = create_dataloaders(
            strategy='pooled',
            batch_size=TRAIN_CONFIG['batch_size'],
            num_workers=TRAIN_CONFIG['num_workers']
        )
        use_dann = False

    elif exp_type == 'dann':
        # Use lambda_domain in run_name if specified
        if lambda_domain is not None and lambda_domain != 0.1:
            run_name = f"{model_prefix}_DANN_lambda{lambda_domain}"
        else:
            run_name = f"{model_prefix}_DANN"
        dataloaders = create_dataloaders(
            strategy='pooled',
            batch_size=TRAIN_CONFIG['batch_size'],
            num_workers=TRAIN_CONFIG['num_workers']
        )
        use_dann = True

    elif exp_type == 'lodo':
        if not center:
            raise ValueError("Target center required for LODO")
        run_name = f"{model_prefix}_LODO_target_{center}"
        dataloaders = create_dataloaders(
            strategy='lodo',
            target_dataset=center,
            batch_size=TRAIN_CONFIG['batch_size'],
            num_workers=TRAIN_CONFIG['num_workers']
        )
        use_dann = False

    else:
        raise ValueError(f"Unknown experiment type: {exp_type}")

    # Create trainer
    lr = TRAIN_CONFIG['learning_rate_transformer'] if model_type == 'transformer' else TRAIN_CONFIG['learning_rate_baseline']

    # Set lambda_domain
    if use_dann:
        if lambda_domain is None:
            lambda_domain = 0.1  # Default value
    else:
        lambda_domain = 0.0

    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name=run_name,
        device=device,
        learning_rate=lr,
        weight_decay=TRAIN_CONFIG['weight_decay'],
        max_epochs=TRAIN_CONFIG['max_epochs'],
        early_stopping_patience=TRAIN_CONFIG['early_stopping_patience'],
        use_dann=use_dann,
        lambda_domain=lambda_domain
    )

    # Train
    print("\nStarting training...")
    history = trainer.train()

    # Training log is already saved in trainer.train()

    print(f"\nTraining complete!")
    print(f"Best epoch: {trainer.best_epoch}")
    print(f"Best val AUROC: {trainer.best_val_metric:.4f}")

    # Evaluate on all centers
    print("\nEvaluating on all test centers...")
    evaluator = Evaluator(model, device=device)

    # Load best checkpoint
    checkpoint_path = STAGE4_DIR / "others" / f"{run_name}_best.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate
    results = evaluator.evaluate_all_centers(run_name=run_name, batch_size=TRAIN_CONFIG['batch_size'])

    print("\nTest Results:")
    for result in results:
        print(f"  {result['center']}: SHD AUROC={result['shd_auroc_macro']:.4f}, VA AUROC={result['va_auroc_macro']:.4f}")

    # Clean up
    del model, trainer, dataloaders
    torch.cuda.empty_cache()
    gc.collect()

    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)

    return results


def main():
    parser = argparse.ArgumentParser(description='Run single Stage 4 experiment')
    parser.add_argument('--exp_type', type=str, required=True,
                       choices=['single', 'pooled', 'dann', 'lodo'],
                       help='Experiment type')
    parser.add_argument('--center', type=str, default=None,
                       help='Center name (required for single and lodo)')
    parser.add_argument('--model', type=str, default='transformer',
                       choices=['transformer', 'resnet', 'cnn_lstm'],
                       help='Model type')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')

    args = parser.parse_args()

    # Check CUDA
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    # Run experiment
    results = run_experiment(
        exp_type=args.exp_type,
        center=args.center,
        model_type=args.model,
        device=args.device
    )

    print("\nAll done!")


if __name__ == "__main__":
    main()
