"""
Stage 4: Full Training Framework

Implements complete training pipeline with:
- Checkpointing (best & last models)
- Training logs (CSV)
- Performance metrics (AUROC, AUPRC)
- Early stopping
- Prediction generation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
from sklearn.metrics import roc_auc_score, average_precision_score
import sys
import warnings
from tqdm import tqdm

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

# Import from Stage 3
from stage3_transformer_model import MultiTaskECGTransformer, DomainClassifier, gradient_reversal
from stage3_baseline_models import ResNet1D, CNNBiLSTM

# Import stable loss
from stable_loss import StableMultiTaskLoss
from stage3_data_pipeline import create_dataloaders
from stage3_training import MultiTaskLoss

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"
CHECKPOINT_DIR = STAGE4_DIR / "others"
LOG_DIR = STAGE4_DIR / "tables"
PRED_DIR = STAGE4_DIR / "tables"

# Ensure directories exist
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

# Suppress warnings
warnings.filterwarnings('ignore')


class PerformanceMetrics:
    """Compute AUROC and AUPRC for multi-task predictions"""

    @staticmethod
    def compute_metrics(y_true, y_pred, y_mask, task_name='SHD'):
        """
        Compute AUROC and AUPRC

        Args:
            y_true: (N, n_classes) ground truth labels
            y_pred: (N, n_classes) predicted probabilities
            y_mask: (N, n_classes) mask (1=valid, 0=missing)
            task_name: Name for logging

        Returns:
            dict with 'auroc_macro', 'auprc_macro', 'auroc_per_class', 'auprc_per_class'
        """
        n_classes = y_true.shape[1]

        aurocs = []
        auprcs = []

        for i in range(n_classes):
            # Get valid samples for this class
            valid_mask = y_mask[:, i] == 1

            if valid_mask.sum() == 0:
                continue

            y_true_i = y_true[valid_mask, i]
            y_pred_i = y_pred[valid_mask, i]

            # Need at least one positive and one negative
            if len(np.unique(y_true_i)) < 2:
                continue

            try:
                auroc_i = roc_auc_score(y_true_i, y_pred_i)
                auprc_i = average_precision_score(y_true_i, y_pred_i)

                aurocs.append(auroc_i)
                auprcs.append(auprc_i)
            except:
                continue

        if len(aurocs) == 0:
            return {
                'auroc_macro': 0.0,
                'auprc_macro': 0.0,
                'auroc_per_class': [],
                'auprc_per_class': []
            }

        return {
            'auroc_macro': np.mean(aurocs),
            'auprc_macro': np.mean(auprcs),
            'auroc_per_class': aurocs,
            'auprc_per_class': auprcs
        }


class Trainer:
    """Complete training framework with all bells and whistles"""

    def __init__(self,
                 model,
                 train_loader,
                 val_loader,
                 run_name,
                 device='cuda',
                 learning_rate=1e-3,
                 weight_decay=1e-4,
                 max_epochs=30,
                 early_stopping_patience=5,
                 use_dann=False,
                 lambda_domain=0.1):
        """
        Args:
            model: Model to train
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            run_name: Unique name for this run (e.g., 'Transformer_PooledERM')
            device: Device
            learning_rate: Learning rate
            weight_decay: Weight decay
            max_epochs: Maximum epochs
            early_stopping_patience: Early stopping patience
            use_dann: Whether to use DANN
            lambda_domain: DANN domain weight
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.run_name = run_name
        self.device = device
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.use_dann = use_dann
        self.lambda_domain = lambda_domain

        # Optimizer
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        # Loss (use stable version to prevent NaN in LODO training)
        self.criterion = StableMultiTaskLoss(w_shd=1.0, w_va=1.0, w_rhythm=0.5)

        # DANN components
        if use_dann:
            self.domain_classifier = DomainClassifier(d_model=model.d_model, n_domains=4).to(device)
            self.domain_criterion = nn.CrossEntropyLoss()
            # Add domain classifier parameters to optimizer
            self.optimizer = optim.AdamW(
                list(model.parameters()) + list(self.domain_classifier.parameters()),
                lr=learning_rate, weight_decay=weight_decay
            )
        else:
            self.domain_classifier = None

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )

        # Training history
        self.history = {
            'epoch': [],
            'train_loss': [],
            'train_shd_loss': [],
            'train_va_loss': [],
            'train_rhythm_loss': [],
            'val_loss': [],
            'val_shd_auroc': [],
            'val_va_auroc': [],
            'lr': [],
            'time_per_epoch': []
        }

        # Best model tracking
        self.best_val_metric = 0.0
        self.best_epoch = 0
        self.epochs_no_improve = 0

        print(f"\n{'='*70}")
        print(f"TRAINER INITIALIZED: {run_name}")
        print(f"{'='*70}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Max epochs: {max_epochs}")
        print(f"Learning rate: {learning_rate}")
        print(f"DANN: {use_dann}")
        print(f"{'='*70}\n")

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        if self.domain_classifier is not None:
            self.domain_classifier.train()

        epoch_losses = {
            'total': [],
            'shd': [],
            'va': [],
            'rhythm': []
        }
        if self.domain_classifier is not None:
            epoch_losses['domain'] = []

        # Progress bar for training
        pbar = tqdm(self.train_loader, desc='Training', leave=False)

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            signals = batch['signal'].to(self.device)
            labels = {k: v.to(self.device) for k, v in batch['labels'].items()}

            # Forward pass
            outputs = self.model(signals, return_features=self.domain_classifier is not None)

            # Task loss
            losses = self.criterion(outputs, labels)
            total_loss = losses['total']

            # Domain loss (DANN)
            if self.domain_classifier is not None:
                center_ids = batch['center_id'].to(self.device)
                features = outputs['features']
                reversed_features = gradient_reversal(features, self.lambda_domain)
                domain_logits = self.domain_classifier(reversed_features)
                domain_loss = self.domain_criterion(domain_logits, center_ids)

                total_loss = total_loss + domain_loss
                epoch_losses['domain'].append(domain_loss.item())

            # Check for NaN before backward
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                # print(f"\n⚠️  WARNING: NaN/Inf detected in batch {batch_idx}, skipping...")
                continue

            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()

            # Clip gradients
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Check gradients for NaN
            if torch.isnan(grad_norm):
                # print(f"\n⚠️  WARNING: NaN gradients in batch {batch_idx}, skipping...")
                continue

            self.optimizer.step()

            # Record losses
            epoch_losses['total'].append(total_loss.item())
            epoch_losses['shd'].append(losses['shd'].item())
            epoch_losses['va'].append(losses['va'].item())
            epoch_losses['rhythm'].append(losses['rhythm'].item())

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'shd': f"{losses['shd'].item():.4f}",
                'va': f"{losses['va'].item():.4f}"
            })

        # Average losses
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}

        return avg_losses

    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()

        epoch_losses = {
            'total': [],
            'shd': [],
            'va': [],
            'rhythm': []
        }

        # Collect predictions and ground truth
        all_preds_shd = []
        all_true_shd = []
        all_mask_shd = []

        all_preds_va = []
        all_true_va = []
        all_mask_va = []

        # Progress bar for validation
        pbar = tqdm(self.val_loader, desc='Validating', leave=False)

        with torch.no_grad():
            for batch in pbar:
                signals = batch['signal'].to(self.device)
                labels = {k: v.to(self.device) for k, v in batch['labels'].items()}

                outputs = self.model(signals)
                losses = self.criterion(outputs, labels)

                # Skip NaN batches in validation too
                if torch.isnan(losses['total']) or torch.isinf(losses['total']):
                    continue

                epoch_losses['total'].append(losses['total'].item())
                epoch_losses['shd'].append(losses['shd'].item())
                epoch_losses['va'].append(losses['va'].item())
                epoch_losses['rhythm'].append(losses['rhythm'].item())

                # Collect predictions (sigmoid for probabilities)
                preds_shd = torch.sigmoid(outputs['shd']).cpu().numpy()
                true_shd = labels['shd'].cpu().numpy()
                mask_shd = labels['shd_mask'].cpu().numpy()

                preds_va = torch.sigmoid(outputs['va']).cpu().numpy()
                true_va = labels['va'].cpu().numpy()
                mask_va = labels['va_mask'].cpu().numpy()

                all_preds_shd.append(preds_shd)
                all_true_shd.append(true_shd)
                all_mask_shd.append(mask_shd)

                all_preds_va.append(preds_va)
                all_true_va.append(true_va)
                all_mask_va.append(mask_va)

                # Update progress bar
                pbar.set_postfix({'val_loss': f"{losses['total'].item():.4f}"})

        # Concatenate all batches
        if len(all_preds_shd) == 0:
            # All batches were NaN, return default metrics
            print("\n⚠️  WARNING: All validation batches had NaN losses!")
            return {
                'total': float('inf'),
                'shd': float('inf'),
                'va': float('inf'),
                'rhythm': float('inf')
            }, {'auroc_macro': 0.0}, {'auroc_macro': 0.0}

        all_preds_shd = np.vstack(all_preds_shd)
        all_true_shd = np.vstack(all_true_shd)
        all_mask_shd = np.vstack(all_mask_shd)

        all_preds_va = np.vstack(all_preds_va)
        all_true_va = np.vstack(all_true_va)
        all_mask_va = np.vstack(all_mask_va)

        # Compute metrics
        shd_metrics = PerformanceMetrics.compute_metrics(all_true_shd, all_preds_shd, all_mask_shd, 'SHD')
        va_metrics = PerformanceMetrics.compute_metrics(all_true_va, all_preds_va, all_mask_va, 'VA')

        # Average losses
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}

        return avg_losses, shd_metrics, va_metrics

    def train(self):
        """Main training loop"""
        print(f"\nStarting training for {self.run_name}...")

        # Epoch-level progress bar
        epoch_pbar = tqdm(range(self.max_epochs), desc=f'Training {self.run_name}')

        for epoch in epoch_pbar:
            epoch_start_time = time.time()

            # Train
            train_losses = self.train_epoch()

            # Validate
            val_losses, shd_metrics, va_metrics = self.validate_epoch()

            epoch_time = time.time() - epoch_start_time

            # Update learning rate
            current_val_metric = (shd_metrics['auroc_macro'] + va_metrics['auroc_macro']) / 2
            self.scheduler.step(current_val_metric)

            # Record history
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_losses['total'])
            self.history['train_shd_loss'].append(train_losses['shd'])
            self.history['train_va_loss'].append(train_losses['va'])
            self.history['train_rhythm_loss'].append(train_losses['rhythm'])
            self.history['val_loss'].append(val_losses['total'])
            self.history['val_shd_auroc'].append(shd_metrics['auroc_macro'])
            self.history['val_va_auroc'].append(va_metrics['auroc_macro'])
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
            self.history['time_per_epoch'].append(epoch_time)

            # Update epoch progress bar
            epoch_pbar.set_postfix({
                'loss': f"{train_losses['total']:.4f}",
                'val_auroc': f"{current_val_metric:.4f}",
                'best': f"{self.best_val_metric:.4f}"
            })

            # Print detailed progress
            print(f"\nEpoch {epoch+1}/{self.max_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_losses['total']:.4f} "
                  f"(SHD: {train_losses['shd']:.4f}, VA: {train_losses['va']:.4f}, "
                  f"Rhythm: {train_losses['rhythm']:.4f})")
            if 'domain' in train_losses:
                print(f"  Domain Loss: {train_losses['domain']:.4f}")
            print(f"  Val Loss: {val_losses['total']:.4f}")
            print(f"  Val SHD AUROC: {shd_metrics['auroc_macro']:.4f}")
            print(f"  Val VA AUROC: {va_metrics['auroc_macro']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.2e}")

            # Check for best model
            if current_val_metric > self.best_val_metric:
                self.best_val_metric = current_val_metric
                self.best_epoch = epoch + 1
                self.epochs_no_improve = 0

                # Save best model
                self.save_checkpoint('best')
                print(f"  ✓ New best model! (Avg AUROC: {current_val_metric:.4f})")
            else:
                self.epochs_no_improve += 1
                print(f"  No improvement for {self.epochs_no_improve} epoch(s)")

            # Early stopping
            if self.epochs_no_improve >= self.early_stopping_patience:
                print(f"\n{'='*70}")
                print(f"EARLY STOPPING at epoch {epoch+1}")
                print(f"Best epoch: {self.best_epoch} (Avg AUROC: {self.best_val_metric:.4f})")
                print(f"{'='*70}\n")
                break

        # Close progress bar
        epoch_pbar.close()

        # Save final model
        self.save_checkpoint('final')

        # Save training log
        self.save_training_log()

        print(f"\n{'='*70}")
        print(f"TRAINING COMPLETE: {self.run_name}")
        print(f"Best epoch: {self.best_epoch}")
        print(f"Best val metric: {self.best_val_metric:.4f}")
        print(f"Total epochs: {len(self.history['epoch'])}")
        print(f"{'='*70}\n")

        return self.history

    def save_checkpoint(self, tag='best'):
        """Save model checkpoint"""
        checkpoint_path = CHECKPOINT_DIR / f"{self.run_name}_{tag}.pth"

        checkpoint = {
            'epoch': self.history['epoch'][-1] if self.history['epoch'] else 0,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_metric': self.best_val_metric,
            'history': self.history
        }

        if self.domain_classifier is not None:
            checkpoint['domain_classifier_state_dict'] = self.domain_classifier.state_dict()

        torch.save(checkpoint, checkpoint_path)
        # print(f"Saved checkpoint: {checkpoint_path}")

    def save_training_log(self):
        """Save training history to CSV"""
        log_path = LOG_DIR / f"Stage4_training_log_{self.run_name}.csv"

        df = pd.DataFrame(self.history)
        df.to_csv(log_path, index=False)

        print(f"Saved training log: {log_path}")

    def load_checkpoint(self, tag='best'):
        """Load model checkpoint"""
        checkpoint_path = CHECKPOINT_DIR / f"{self.run_name}_{tag}.pth"

        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            return False

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])

        if self.domain_classifier is not None and 'domain_classifier_state_dict' in checkpoint:
            self.domain_classifier.load_state_dict(checkpoint['domain_classifier_state_dict'])

        print(f"Loaded checkpoint: {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Best val metric: {checkpoint['best_val_metric']:.4f}")

        return True


def test_trainer():
    """Test the trainer with a tiny run"""
    print("="*70)
    print("TESTING TRAINER")
    print("="*70)

    # Create model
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

    # Create dataloaders
    dataloaders = create_dataloaders(
        strategy='pooled',
        batch_size=16,
        num_workers=0,
        max_train_samples=100,
        max_val_samples=30
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        run_name='Test_Trainer',
        device='cuda' if torch.cuda.is_available() else 'cpu',
        learning_rate=1e-3,
        max_epochs=2,
        early_stopping_patience=5,
        use_dann=False
    )

    # Train
    history = trainer.train()

    print("\n" + "="*70)
    print("TRAINER TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    test_trainer()
