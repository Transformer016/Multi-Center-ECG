"""
Stage 3: Training Utilities and Strategies

Implements:
1. Multi-task loss computation with masking
2. Training utilities (optimizer, scheduler, metrics)
3. Training strategies: Pooled ERM, Single-domain, AdaBN, DANN, LODO
4. Sanity-check training loops
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import pandas as pd
import sys

# Import our modules
from stage3_transformer_model import (
    MultiTaskECGTransformer, DomainClassifier, gradient_reversal
)
from stage3_baseline_models import ResNet1D, CNNBiLSTM
from stage3_data_pipeline import create_dataloaders

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE3_DIR = PROJECT_ROOT / "stage3"


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss with masking for missing labels

    Computes weighted sum of BCE losses for SHD, VA, and Rhythm tasks,
    using masks to ignore missing labels.
    """

    def __init__(self, w_shd=1.0, w_va=1.0, w_rhythm=0.5):
        super().__init__()
        self.w_shd = w_shd
        self.w_va = w_va
        self.w_rhythm = w_rhythm

        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, outputs, labels):
        """
        Args:
            outputs: dict with 'shd', 'va', 'rhythm' logits
            labels: dict with 'shd', 'va', 'rhythm' targets and masks

        Returns:
            dict with 'total', 'shd', 'va', 'rhythm' losses
        """
        losses = {}

        # SHD loss
        shd_loss = self.bce(outputs['shd'], labels['shd'])
        shd_loss = (shd_loss * labels['shd_mask']).sum() / (labels['shd_mask'].sum() + 1e-8)
        losses['shd'] = shd_loss

        # VA loss
        va_loss = self.bce(outputs['va'], labels['va'])
        va_loss = (va_loss * labels['va_mask']).sum() / (labels['va_mask'].sum() + 1e-8)
        losses['va'] = va_loss

        # Rhythm loss
        rhythm_loss = self.bce(outputs['rhythm'], labels['rhythm'])
        rhythm_loss = (rhythm_loss * labels['rhythm_mask']).sum() / (labels['rhythm_mask'].sum() + 1e-8)
        losses['rhythm'] = rhythm_loss

        # Total loss
        losses['total'] = (self.w_shd * losses['shd'] +
                          self.w_va * losses['va'] +
                          self.w_rhythm * losses['rhythm'])

        return losses


class DANNTrainer:
    """
    Trainer for Domain-Adversarial Neural Network (DANN)

    Combines task loss with domain classifier loss using gradient reversal.
    """

    def __init__(self, model, domain_classifier, device='cuda', lambda_domain=0.1):
        self.model = model
        self.domain_classifier = domain_classifier
        self.device = device
        self.lambda_domain = lambda_domain

        self.task_loss_fn = MultiTaskLoss()
        self.domain_loss_fn = nn.CrossEntropyLoss()

    def compute_loss(self, batch):
        """
        Compute combined DANN loss

        Returns:
            dict with losses
        """
        signals = batch['signal'].to(self.device)
        labels = {k: v.to(self.device) for k, v in batch['labels'].items()}
        center_ids = batch['center_id'].to(self.device)

        # Forward pass
        outputs = self.model(signals, return_features=True)

        # Task loss
        task_losses = self.task_loss_fn(outputs, labels)

        # Domain loss (with gradient reversal)
        features = outputs['features']
        reversed_features = gradient_reversal(features, self.lambda_domain)
        domain_logits = self.domain_classifier(reversed_features)
        domain_loss = self.domain_loss_fn(domain_logits, center_ids)

        # Combined loss
        total_loss = task_losses['total'] + domain_loss

        return {
            'total': total_loss,
            'task': task_losses['total'],
            'domain': domain_loss,
            **task_losses
        }


def train_epoch(model, dataloader, optimizer, criterion, device='cuda',
               domain_classifier=None, lambda_domain=0.0):
    """
    Train for one epoch

    Args:
        model: Model to train
        dataloader: Training DataLoader
        optimizer: Optimizer
        criterion: Loss function
        device: Device
        domain_classifier: Optional domain classifier for DANN
        lambda_domain: Weight for domain loss

    Returns:
        dict with average losses
    """
    model.train()
    if domain_classifier is not None:
        domain_classifier.train()

    epoch_losses = {
        'total': [],
        'shd': [],
        'va': [],
        'rhythm': []
    }
    if domain_classifier is not None:
        epoch_losses['domain'] = []

    for batch_idx, batch in enumerate(dataloader):
        # Move to device
        signals = batch['signal'].to(device)
        labels = {k: v.to(device) for k, v in batch['labels'].items()}

        # Forward pass
        outputs = model(signals, return_features=domain_classifier is not None)
        losses = criterion(outputs, labels)

        # Domain loss (DANN)
        if domain_classifier is not None:
            center_ids = batch['center_id'].to(device)
            features = outputs['features']
            reversed_features = gradient_reversal(features, lambda_domain)
            domain_logits = domain_classifier(reversed_features)
            domain_loss = nn.CrossEntropyLoss()(domain_logits, center_ids)

            total_loss = losses['total'] + domain_loss
            epoch_losses['domain'].append(domain_loss.item())
        else:
            total_loss = losses['total']

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Record losses
        epoch_losses['total'].append(total_loss.item())
        epoch_losses['shd'].append(losses['shd'].item())
        epoch_losses['va'].append(losses['va'].item())
        epoch_losses['rhythm'].append(losses['rhythm'].item())

    # Average losses
    avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}

    return avg_losses


def validate_epoch(model, dataloader, criterion, device='cuda'):
    """
    Validate for one epoch

    Returns:
        dict with average losses
    """
    model.eval()

    epoch_losses = {
        'total': [],
        'shd': [],
        'va': [],
        'rhythm': []
    }

    with torch.no_grad():
        for batch in dataloader:
            signals = batch['signal'].to(device)
            labels = {k: v.to(device) for k, v in batch['labels'].items()}

            outputs = model(signals)
            losses = criterion(outputs, labels)

            epoch_losses['total'].append(losses['total'].item())
            epoch_losses['shd'].append(losses['shd'].item())
            epoch_losses['va'].append(losses['va'].item())
            epoch_losses['rhythm'].append(losses['rhythm'].item())

    # Average losses
    avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}

    return avg_losses


def sanity_train(model_name='transformer',
                strategy='pooled',
                target_dataset=None,
                n_epochs=3,
                batch_size=16,
                max_train_samples=200,
                max_val_samples=50,
                device='cuda'):
    """
    Sanity-check training on small subset

    Args:
        model_name: 'transformer', 'resnet', or 'cnn_lstm'
        strategy: 'pooled', 'single', or 'dann'
        target_dataset: For 'single' strategy
        n_epochs: Number of epochs
        batch_size: Batch size
        max_train_samples: Max training samples
        max_val_samples: Max validation samples
        device: Device

    Returns:
        dict with training history
    """
    print(f"\n{'='*70}")
    print(f"SANITY TRAINING: {model_name.upper()} with {strategy.upper()}")
    print(f"{'='*70}")

    # Create model
    if model_name == 'transformer':
        model = MultiTaskECGTransformer(
            n_leads=12,
            input_length=2500,
            patch_size=50,
            stride=25,
            d_model=256,
            n_heads=8,
            n_layers=4,
            d_ff=1024,
            dropout=0.1
        )
    elif model_name == 'resnet':
        model = ResNet1D(
            n_leads=12,
            input_length=2500,
            base_channels=64,
            n_blocks=[2, 2, 2, 2],
            dropout=0.1
        )
    elif model_name == 'cnn_lstm':
        model = CNNBiLSTM(
            n_leads=12,
            input_length=2500,
            cnn_channels=[64, 128, 256],
            lstm_hidden=256,
            lstm_layers=2,
            dropout=0.2
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create dataloaders
    if strategy in ['pooled', 'dann']:
        dataloaders = create_dataloaders(
            strategy='pooled',
            batch_size=batch_size,
            num_workers=0,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples
        )
    elif strategy == 'single':
        if target_dataset is None:
            target_dataset = 'PTBXL'
        dataloaders = create_dataloaders(
            strategy='single',
            target_dataset=target_dataset,
            batch_size=batch_size,
            num_workers=0,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    train_loader = dataloaders['train']
    val_loader = dataloaders['val']

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Create optimizer and criterion
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = MultiTaskLoss(w_shd=1.0, w_va=1.0, w_rhythm=0.5)

    # DANN-specific setup
    domain_classifier = None
    lambda_domain = 0.0
    if strategy == 'dann':
        domain_classifier = DomainClassifier(d_model=model.d_model, n_domains=4).to(device)
        optimizer = optim.Adam(
            list(model.parameters()) + list(domain_classifier.parameters()),
            lr=1e-3
        )
        lambda_domain = 0.1
        print("Using DANN with domain classifier")

    # Training loop
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_shd': [],
        'train_va': [],
        'train_rhythm': []
    }

    for epoch in range(n_epochs):
        print(f"\nEpoch {epoch+1}/{n_epochs}")

        # Train
        train_losses = train_epoch(model, train_loader, optimizer, criterion,
                                  device, domain_classifier, lambda_domain)

        # Validate
        val_losses = validate_epoch(model, val_loader, criterion, device)

        # Record
        history['train_loss'].append(train_losses['total'])
        history['val_loss'].append(val_losses['total'])
        history['train_shd'].append(train_losses['shd'])
        history['train_va'].append(train_losses['va'])
        history['train_rhythm'].append(train_losses['rhythm'])

        # Print
        print(f"  Train Loss: {train_losses['total']:.4f} "
              f"(SHD: {train_losses['shd']:.4f}, VA: {train_losses['va']:.4f}, "
              f"Rhythm: {train_losses['rhythm']:.4f})")
        if domain_classifier is not None:
            print(f"  Domain Loss: {train_losses['domain']:.4f}")
        print(f"  Val Loss: {val_losses['total']:.4f}")

    # Summary
    print(f"\n{'='*70}")
    print("SANITY TRAINING SUMMARY:")
    print(f"  Initial train loss: {history['train_loss'][0]:.4f}")
    print(f"  Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"  Initial val loss: {history['val_loss'][0]:.4f}")
    print(f"  Final val loss: {history['val_loss'][-1]:.4f}")

    # Check for issues
    if np.isnan(history['train_loss'][-1]):
        print("  WARNING: NaN detected in final loss!")
    elif history['train_loss'][-1] > history['train_loss'][0]:
        print("  WARNING: Loss increased (possible instability)")
    else:
        print("  STATUS: OK (loss decreased)")

    print(f"{'='*70}")

    return history


def run_all_sanity_checks(device='cuda'):
    """Run all sanity-check training runs"""
    print("\n" + "="*70)
    print("RUNNING ALL SANITY-CHECK TRAINING")
    print("="*70)

    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'

    results = []

    # 1. Transformer + Pooled ERM
    history = sanity_train(
        model_name='transformer',
        strategy='pooled',
        n_epochs=3,
        batch_size=16,
        max_train_samples=200,
        max_val_samples=50,
        device=device
    )
    results.append({
        'run_name': 'Transformer_PooledERM',
        'model_name': 'Transformer',
        'strategy': 'Pooled ERM',
        'n_samples_used': 200,
        'batch_size': 16,
        'n_epochs': 3,
        'initial_loss': history['train_loss'][0],
        'final_loss': history['train_loss'][-1],
        'any_warnings': 'NaN' if np.isnan(history['train_loss'][-1]) else 'None'
    })

    # 2. ResNet + Pooled ERM
    history = sanity_train(
        model_name='resnet',
        strategy='pooled',
        n_epochs=2,
        batch_size=16,
        max_train_samples=100,
        max_val_samples=30,
        device=device
    )
    results.append({
        'run_name': 'ResNet_PooledERM',
        'model_name': 'ResNet1D',
        'strategy': 'Pooled ERM',
        'n_samples_used': 100,
        'batch_size': 16,
        'n_epochs': 2,
        'initial_loss': history['train_loss'][0],
        'final_loss': history['train_loss'][-1],
        'any_warnings': 'NaN' if np.isnan(history['train_loss'][-1]) else 'None'
    })

    # 3. Transformer + DANN (tiny run)
    history = sanity_train(
        model_name='transformer',
        strategy='dann',
        n_epochs=2,
        batch_size=8,
        max_train_samples=50,
        max_val_samples=20,
        device=device
    )
    results.append({
        'run_name': 'Transformer_DANN_small',
        'model_name': 'Transformer',
        'strategy': 'DANN',
        'n_samples_used': 50,
        'batch_size': 8,
        'n_epochs': 2,
        'initial_loss': history['train_loss'][0],
        'final_loss': history['train_loss'][-1],
        'any_warnings': 'NaN' if np.isnan(history['train_loss'][-1]) else 'None'
    })

    # Save results
    results_df = pd.DataFrame(results)
    results_path = STAGE3_DIR / "tables" / "Stage3_sanity_training_summary.csv"
    results_df.to_csv(results_path, index=False)

    print(f"\n{'='*70}")
    print("ALL SANITY CHECKS COMPLETE")
    print(f"Results saved to: {results_path}")
    print(f"{'='*70}")

    return results_df


if __name__ == "__main__":
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Run all sanity checks
    results = run_all_sanity_checks(device=device)

    print("\n" + "="*70)
    print("SANITY TRAINING RESULTS:")
    print("="*70)
    print(results.to_string(index=False))
