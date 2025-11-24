"""
Stage 4: Evaluation and Prediction Generation

Implements:
- Test set evaluation
- Prediction CSV generation
- Performance metric computation
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
from sklearn.metrics import roc_auc_score, average_precision_score
import sys

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_data_pipeline import create_dataloaders, ECGDataset
from stage4_training_framework import PerformanceMetrics

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE1_DIR = PROJECT_ROOT / "stage1"
STAGE4_DIR = PROJECT_ROOT / "stage4"
PRED_DIR = STAGE4_DIR / "tables"

# Label names
SHD_LABELS = ['SHD_MI', 'SHD_LVH', 'SHD_BBB', 'SHD_CD', 'SHD_STTC']
VA_LABELS = ['VA_PRESENT', 'VA_VT', 'VA_VF', 'VA_PVC']
RHYTHM_LABELS = ['RHYTHM_AF', 'RHYTHM_AFL', 'RHYTHM_SINUS', 'RHYTHM_BRADY', 'RHYTHM_TACHY']


class Evaluator:
    """Evaluate model on test sets and generate predictions"""

    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device

    def evaluate_on_center(self, center_name, run_name, batch_size=32):
        """
        Evaluate model on a specific center's test set

        Args:
            center_name: Center name (PTBXL, Chapman, Georgia, Zheng)
            run_name: Run name for logging
            batch_size: Batch size

        Returns:
            dict with metrics and predictions DataFrame
        """
        print(f"\nEvaluating {run_name} on {center_name} test set...")

        # Load metadata
        metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
        metadata_df = pd.read_csv(metadata_path)

        # Filter to this center's test set
        test_df = metadata_df[
            (metadata_df['dataset_name'] == center_name) &
            (metadata_df['split'] == 'test')
        ].reset_index(drop=True)

        if len(test_df) == 0:
            print(f"  No test records for {center_name}")
            return None

        print(f"  Test records: {len(test_df)}")

        # Create dataset
        test_dataset = ECGDataset(test_df, split=None, dataset_filter=None)

        # Create dataloader
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0  # Use 0 to avoid issues
        )

        # Collect predictions and ground truth
        all_record_ids = []
        all_patient_ids = []

        all_preds_shd = []
        all_true_shd = []
        all_mask_shd = []

        all_preds_va = []
        all_true_va = []
        all_mask_va = []

        all_preds_rhythm = []
        all_true_rhythm = []
        all_mask_rhythm = []

        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                signals = batch['signal'].to(self.device)
                labels = {k: v.to(self.device) for k, v in batch['labels'].items()}

                # Forward pass
                outputs = self.model(signals)

                # Collect predictions (sigmoid for probabilities)
                preds_shd = torch.sigmoid(outputs['shd']).cpu().numpy()
                true_shd = labels['shd'].cpu().numpy()
                mask_shd = labels['shd_mask'].cpu().numpy()

                preds_va = torch.sigmoid(outputs['va']).cpu().numpy()
                true_va = labels['va'].cpu().numpy()
                mask_va = labels['va_mask'].cpu().numpy()

                preds_rhythm = torch.sigmoid(outputs['rhythm']).cpu().numpy()
                true_rhythm = labels['rhythm'].cpu().numpy()
                mask_rhythm = labels['rhythm_mask'].cpu().numpy()

                all_preds_shd.append(preds_shd)
                all_true_shd.append(true_shd)
                all_mask_shd.append(mask_shd)

                all_preds_va.append(preds_va)
                all_true_va.append(true_va)
                all_mask_va.append(mask_va)

                all_preds_rhythm.append(preds_rhythm)
                all_true_rhythm.append(true_rhythm)
                all_mask_rhythm.append(mask_rhythm)

                # Collect metadata (batch['metadata'] is dict of lists, not list of dicts)
                all_record_ids.extend(batch['metadata']['record_id'])
                all_patient_ids.extend(batch['metadata']['patient_id'])

        # Concatenate all batches
        all_preds_shd = np.vstack(all_preds_shd)
        all_true_shd = np.vstack(all_true_shd)
        all_mask_shd = np.vstack(all_mask_shd)

        all_preds_va = np.vstack(all_preds_va)
        all_true_va = np.vstack(all_true_va)
        all_mask_va = np.vstack(all_mask_va)

        all_preds_rhythm = np.vstack(all_preds_rhythm)
        all_true_rhythm = np.vstack(all_true_rhythm)
        all_mask_rhythm = np.vstack(all_mask_rhythm)

        # Compute metrics
        shd_metrics = PerformanceMetrics.compute_metrics(all_true_shd, all_preds_shd, all_mask_shd, 'SHD')
        va_metrics = PerformanceMetrics.compute_metrics(all_true_va, all_preds_va, all_mask_va, 'VA')

        print(f"  SHD AUROC: {shd_metrics['auroc_macro']:.4f}")
        print(f"  VA AUROC: {va_metrics['auroc_macro']:.4f}")

        # Create predictions DataFrame
        pred_data = {
            'dataset_name': [center_name] * len(all_record_ids),
            'center': [center_name] * len(all_record_ids),
            'run_name': [run_name] * len(all_record_ids),
            'record_id': all_record_ids,
            'patient_id': all_patient_ids,
            'split': ['test'] * len(all_record_ids)
        }

        # Add true labels
        for i, label in enumerate(SHD_LABELS):
            pred_data[f'true_{label}'] = all_true_shd[:, i]

        for i, label in enumerate(VA_LABELS):
            pred_data[f'true_{label}'] = all_true_va[:, i]

        # Add predictions
        for i, label in enumerate(SHD_LABELS):
            pred_data[f'pred_{label}'] = all_preds_shd[:, i]

        for i, label in enumerate(VA_LABELS):
            pred_data[f'pred_{label}'] = all_preds_va[:, i]

        pred_df = pd.DataFrame(pred_data)

        # Save predictions
        pred_path = PRED_DIR / f"Stage4_predictions_{run_name}_{center_name}.csv"
        pred_df.to_csv(pred_path, index=False)
        print(f"  Saved predictions: {pred_path}")

        return {
            'center': center_name,
            'run_name': run_name,
            'n_test_records': len(test_df),
            'shd_auroc_macro': shd_metrics['auroc_macro'],
            'shd_auprc_macro': shd_metrics['auprc_macro'],
            'va_auroc_macro': va_metrics['auroc_macro'],
            'va_auprc_macro': va_metrics['auprc_macro'],
            'shd_auroc_per_class': shd_metrics['auroc_per_class'],
            'shd_auprc_per_class': shd_metrics['auprc_per_class'],
            'va_auroc_per_class': va_metrics['auroc_per_class'],
            'va_auprc_per_class': va_metrics['auprc_per_class'],
            'pred_df': pred_df
        }

    def evaluate_all_centers(self, run_name, batch_size=32):
        """
        Evaluate model on all centers' test sets

        Returns:
            List of result dicts
        """
        centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
        results = []

        for center in centers:
            result = self.evaluate_on_center(center, run_name, batch_size)
            if result is not None:
                results.append(result)

        return results


def aggregate_performance_table(all_results):
    """
    Create aggregated performance table for paper

    Args:
        all_results: List of result dicts from multiple runs

    Returns:
        DataFrame with performance by center & strategy
    """
    rows = []

    for result in all_results:
        row = {
            'run_name': result['run_name'],
            'center': result['center'],
            'n_test_records': result['n_test_records'],
            'AUROC_SHD_macro': result['shd_auroc_macro'],
            'AUPRC_SHD_macro': result['shd_auprc_macro'],
            'AUROC_VA': result['va_auroc_macro'],
            'AUPRC_VA': result['va_auprc_macro']
        }

        # Parse model name and strategy from run_name
        # e.g., "Transformer_PooledERM" -> model="Transformer", strategy="PooledERM"
        parts = result['run_name'].split('_')
        row['model_name'] = parts[0]

        if 'Single' in result['run_name']:
            row['strategy'] = 'Single'
            row['setting'] = 'Internal'
        elif 'PooledERM' in result['run_name']:
            row['strategy'] = 'PooledERM'
            row['setting'] = 'Pooled'
        elif 'AdaBN' in result['run_name']:
            row['strategy'] = 'AdaBN'
            row['setting'] = 'Pooled'
        elif 'DANN' in result['run_name']:
            row['strategy'] = 'DANN'
            row['setting'] = 'Pooled'
        elif 'LODO' in result['run_name']:
            row['strategy'] = 'LODO'
            row['setting'] = 'External'
        else:
            row['strategy'] = 'Unknown'
            row['setting'] = 'Unknown'

        rows.append(row)

    df = pd.DataFrame(rows)

    # Reorder columns
    column_order = [
        'model_name', 'strategy', 'center', 'setting',
        'AUROC_VA', 'AUPRC_VA', 'AUROC_SHD_macro', 'AUPRC_SHD_macro',
        'n_test_records', 'run_name'
    ]

    df = df[column_order]

    return df


def test_evaluator():
    """Test the evaluator"""
    print("="*70)
    print("TESTING EVALUATOR")
    print("="*70)

    from stage3_transformer_model import MultiTaskECGTransformer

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

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    evaluator = Evaluator(model, device=device)

    # Evaluate on PTBXL test set (small batch for testing)
    result = evaluator.evaluate_on_center('PTBXL', 'Test_Run', batch_size=32)

    if result:
        print("\n" + "="*70)
        print("EVALUATION RESULT:")
        print(f"  Center: {result['center']}")
        print(f"  N test: {result['n_test_records']}")
        print(f"  SHD AUROC: {result['shd_auroc_macro']:.4f}")
        print(f"  VA AUROC: {result['va_auroc_macro']:.4f}")
        print("="*70)

    print("\nEVALUATOR TEST COMPLETE")


if __name__ == "__main__":
    test_evaluator()
