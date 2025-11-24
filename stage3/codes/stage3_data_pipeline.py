"""
Stage 3: Data Pipeline for Multi-Center ECG Study

This module implements:
1. ECG Dataset class that loads signals and labels from Stage 1 metadata
2. Resampling to unified sampling rate (250 Hz)
3. DataLoaders for different training strategies
4. Support for domain/center IDs for DG methods
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import scipy.signal as signal
import scipy.io as sio
from collections import defaultdict

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
DATA_ROOT = PROJECT_ROOT / "data"
STAGE1_DIR = PROJECT_ROOT / "stage1"

# Unified sampling rate (Hz)
TARGET_FS = 250

# Canonical lead order
CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]

# Label groups
SHD_LABELS = ['SHD_MI', 'SHD_LVH', 'SHD_BBB', 'SHD_CD', 'SHD_STTC']
VA_LABELS = ['VA_PRESENT', 'VA_VT', 'VA_VF', 'VA_PVC']
RHYTHM_LABELS = ['RHYTHM_AF', 'RHYTHM_AFL', 'RHYTHM_SINUS', 'RHYTHM_BRADY', 'RHYTHM_TACHY']
ALL_TASK_LABELS = SHD_LABELS + VA_LABELS + RHYTHM_LABELS

# Dataset-specific configurations
DATASET_CONFIG = {
    "PTBXL": {
        "data_root": DATA_ROOT / "ptb-xl",
        "native_fs": 100,
        "loader_type": "wfdb"
    },
    "Chapman": {
        "data_root": DATA_ROOT / "chapman_shaoxing",
        "native_fs": 500,
        "loader_type": "wfdb"
    },
    "Georgia": {
        "data_root": DATA_ROOT / "georgia",
        "native_fs": 500,
        "loader_type": "mat"  # Custom MAT loader
    },
    "Zheng": {
        "data_root": DATA_ROOT / "zheng_large12lead" / "WFDBRecords",
        "native_fs": 500,
        "loader_type": "wfdb"
    }
}


class ECGDataset(Dataset):
    """
    Multi-center ECG Dataset

    Loads 12-lead ECG signals and multi-task labels from Stage 1 metadata.
    Resamples all signals to unified TARGET_FS (250 Hz).
    """

    def __init__(self,
                 metadata_df: pd.DataFrame,
                 split: str = None,
                 dataset_filter: List[str] = None,
                 max_samples: int = None):
        """
        Args:
            metadata_df: DataFrame from Stage1_all_records_metadata.csv
            split: Filter by split ('train', 'val', 'test'). None = all splits.
            dataset_filter: List of dataset names to include. None = all datasets.
            max_samples: Maximum number of samples to use (for sanity checks).
        """
        self.metadata_df = metadata_df.copy()

        # Apply filters
        if split is not None:
            self.metadata_df = self.metadata_df[self.metadata_df['split'] == split]

        if dataset_filter is not None:
            self.metadata_df = self.metadata_df[
                self.metadata_df['dataset_name'].isin(dataset_filter)
            ]

        if max_samples is not None:
            self.metadata_df = self.metadata_df.head(max_samples)

        # Reset index
        self.metadata_df = self.metadata_df.reset_index(drop=True)

        # Create dataset name to ID mapping
        self.dataset_names = sorted(self.metadata_df['dataset_name'].unique())
        self.dataset_to_id = {name: i for i, name in enumerate(self.dataset_names)}

        print(f"ECGDataset initialized: {len(self.metadata_df)} records")
        print(f"  Datasets: {self.dataset_names}")
        print(f"  Split: {split if split else 'all'}")

    def __len__(self):
        return len(self.metadata_df)

    def __getitem__(self, idx):
        """
        Returns:
            signal: (12, num_samples) tensor at TARGET_FS
            labels: dict with keys 'shd', 'va', 'rhythm' (each a tensor)
            center_id: int (dataset ID for domain adaptation)
            metadata: dict with dataset_name, record_id, etc.
        """
        row = self.metadata_df.iloc[idx]

        dataset_name = row['dataset_name']
        record_id = row['record_id']

        # Load signal
        signal_data = self._load_signal(dataset_name, record_id)

        if signal_data is None:
            # Return zeros if loading fails
            signal_data = np.zeros((12, int(10 * TARGET_FS)))

        # Convert to tensor
        signal_tensor = torch.from_numpy(signal_data).float()

        # Extract labels
        labels = self._extract_labels(row)

        # Center ID
        center_id = self.dataset_to_id[dataset_name]

        # Metadata
        metadata = {
            'dataset_name': dataset_name,
            'record_id': record_id,
            'patient_id': row.get('patient_id', -1),
            'age': row.get('age', -1),
            'sex': row.get('sex', -1)
        }

        return {
            'signal': signal_tensor,
            'labels': labels,
            'center_id': center_id,
            'metadata': metadata
        }

    def _load_signal(self, dataset_name: str, record_id: str) -> Optional[np.ndarray]:
        """
        Load ECG signal and resample to TARGET_FS

        Returns:
            signal: (12, num_samples) array at TARGET_FS, or None if failed
        """
        config = DATASET_CONFIG[dataset_name]
        data_root = config['data_root']
        native_fs = config['native_fs']

        try:
            if config['loader_type'] == 'wfdb':
                import wfdb
                record_path = data_root / record_id
                record = wfdb.rdrecord(str(record_path))
                signal_data = record.p_signal.T  # (n_leads, n_samples)
                fs = record.fs
                lead_names = record.sig_name

            elif config['loader_type'] == 'mat':
                # Georgia custom loader
                mat_file = data_root / f"{record_id}.mat"
                mat_data = sio.loadmat(str(mat_file))
                signal_data = mat_data['val'].astype(np.float64)
                fs = native_fs

                # Read lead names from .hea
                hea_file = data_root / f"{record_id}.hea"
                with open(hea_file, 'r') as f:
                    lines = f.readlines()
                first_line = lines[0].strip().split()
                n_leads = int(first_line[1])
                lead_names = []
                for i in range(1, n_leads + 1):
                    parts = lines[i].strip().split()
                    lead_names.append(parts[-1])

            else:
                return None

            # Normalize lead order to canonical
            signal_data = self._normalize_lead_order(signal_data, lead_names)

            # Resample to TARGET_FS if needed
            if fs != TARGET_FS:
                signal_data = self._resample_signal(signal_data, fs, TARGET_FS)

            # Normalize duration to 10 seconds at TARGET_FS
            signal_data = self._normalize_duration(signal_data, TARGET_FS)

            # Apply same preprocessing as Stage 0
            signal_data = self._apply_filters(signal_data, TARGET_FS)

            return signal_data

        except Exception as e:
            print(f"Error loading {dataset_name}/{record_id}: {e}")
            return None

    def _normalize_lead_order(self, signal_data: np.ndarray, lead_names: List[str]) -> np.ndarray:
        """Normalize lead order to canonical"""
        n_samples = signal_data.shape[1]
        normalized_signal = np.zeros((len(CANONICAL_LEADS), n_samples))

        for i, canonical_lead in enumerate(CANONICAL_LEADS):
            for j, raw_lead_name in enumerate(lead_names):
                # Handle both 'aVR' and 'AVR' formats
                if raw_lead_name.upper().replace('AV', 'aV') == canonical_lead:
                    normalized_signal[i] = signal_data[j]
                    break

        return normalized_signal

    def _resample_signal(self, signal_data: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
        """Resample signal from fs_in to fs_out"""
        n_leads, n_samples_in = signal_data.shape
        n_samples_out = int(n_samples_in * fs_out / fs_in)

        resampled_signal = np.zeros((n_leads, n_samples_out))
        for i in range(n_leads):
            resampled_signal[i] = signal.resample(signal_data[i], n_samples_out)

        return resampled_signal

    def _normalize_duration(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """Normalize duration to 10 seconds"""
        n_leads, n_samples = signal_data.shape
        target_samples = int(10 * fs)

        if n_samples == target_samples:
            return signal_data
        elif n_samples > target_samples:
            # Center crop
            start = (n_samples - target_samples) // 2
            end = start + target_samples
            return signal_data[:, start:end]
        else:
            # Zero-pad
            padded_signal = np.zeros((n_leads, target_samples))
            padded_signal[:, :n_samples] = signal_data
            return padded_signal

    def _apply_filters(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """Apply bandpass and notch filters (same as Stage 0)"""
        # Bandpass filter (0.5-40 Hz)
        nyquist = fs / 2
        low = 0.5 / nyquist
        high = 40.0 / nyquist
        b, a = signal.butter(4, [low, high], btype='band')

        filtered_signal = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered_signal[i] = signal.filtfilt(b, a, signal_data[i])

        # Notch filter (50 Hz)
        f0 = 50.0 / nyquist
        Q = 30
        b_notch, a_notch = signal.iirnotch(f0, Q)

        for i in range(filtered_signal.shape[0]):
            filtered_signal[i] = signal.filtfilt(b_notch, a_notch, filtered_signal[i])

        return filtered_signal

    def _extract_labels(self, row: pd.Series) -> Dict[str, torch.Tensor]:
        """
        Extract multi-task labels

        Returns:
            dict with keys:
                'shd': (5,) binary tensor
                'va': (4,) binary tensor
                'rhythm': (5,) binary tensor
                'shd_mask': (5,) mask (1=valid, 0=missing)
                'va_mask': (4,) mask
                'rhythm_mask': (5,) mask
        """
        labels = {}

        # SHD labels
        shd_labels = []
        shd_mask = []
        for label in SHD_LABELS:
            val = row.get(label, -1)
            if pd.isna(val) or val == -1:
                shd_labels.append(0)
                shd_mask.append(0)  # Missing
            else:
                shd_labels.append(int(val))
                shd_mask.append(1)  # Valid

        labels['shd'] = torch.tensor(shd_labels, dtype=torch.float32)
        labels['shd_mask'] = torch.tensor(shd_mask, dtype=torch.float32)

        # VA labels
        va_labels = []
        va_mask = []
        for label in VA_LABELS:
            val = row.get(label, -1)
            if pd.isna(val) or val == -1:
                va_labels.append(0)
                va_mask.append(0)
            else:
                va_labels.append(int(val))
                va_mask.append(1)

        labels['va'] = torch.tensor(va_labels, dtype=torch.float32)
        labels['va_mask'] = torch.tensor(va_mask, dtype=torch.float32)

        # Rhythm labels
        rhythm_labels = []
        rhythm_mask = []
        for label in RHYTHM_LABELS:
            val = row.get(label, -1)
            if pd.isna(val) or val == -1:
                rhythm_labels.append(0)
                rhythm_mask.append(0)
            else:
                rhythm_labels.append(int(val))
                rhythm_mask.append(1)

        labels['rhythm'] = torch.tensor(rhythm_labels, dtype=torch.float32)
        labels['rhythm_mask'] = torch.tensor(rhythm_mask, dtype=torch.float32)

        return labels


def create_dataloaders(strategy: str = 'pooled',
                      target_dataset: str = None,
                      batch_size: int = 32,
                      num_workers: int = 4,
                      max_train_samples: int = None,
                      max_val_samples: int = None) -> Dict[str, DataLoader]:
    """
    Create DataLoaders for different training strategies

    Args:
        strategy: 'pooled', 'single', or 'lodo'
        target_dataset: For 'single' or 'lodo' strategy
        batch_size: Batch size
        num_workers: Number of workers
        max_train_samples: Limit training samples (for sanity checks)
        max_val_samples: Limit validation samples

    Returns:
        dict with 'train' and 'val' DataLoaders
    """
    # Load metadata
    metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
    metadata_df = pd.read_csv(metadata_path)

    if strategy == 'pooled':
        # Pooled: use all datasets
        train_dataset = ECGDataset(metadata_df, split='train', max_samples=max_train_samples)
        val_dataset = ECGDataset(metadata_df, split='val', max_samples=max_val_samples)

    elif strategy == 'single':
        # Single-domain: use only target_dataset
        if target_dataset is None:
            raise ValueError("target_dataset must be specified for 'single' strategy")

        train_dataset = ECGDataset(metadata_df, split='train',
                                   dataset_filter=[target_dataset],
                                   max_samples=max_train_samples)
        val_dataset = ECGDataset(metadata_df, split='val',
                                dataset_filter=[target_dataset],
                                max_samples=max_val_samples)

    elif strategy == 'lodo':
        # LODO: train on all except target_dataset, validate on target_dataset
        if target_dataset is None:
            raise ValueError("target_dataset must be specified for 'lodo' strategy")

        all_datasets = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
        source_datasets = [d for d in all_datasets if d != target_dataset]

        train_dataset = ECGDataset(metadata_df, split='train',
                                   dataset_filter=source_datasets,
                                   max_samples=max_train_samples)
        val_dataset = ECGDataset(metadata_df, split='val',
                                dataset_filter=[target_dataset],
                                max_samples=max_val_samples)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=num_workers,
                             pin_memory=True)

    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=num_workers,
                           pin_memory=True)

    return {
        'train': train_loader,
        'val': val_loader
    }


def test_data_pipeline():
    """Test the data pipeline with a small sample"""
    print("="*70)
    print("TESTING DATA PIPELINE")
    print("="*70)

    # Load metadata
    metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
    metadata_df = pd.read_csv(metadata_path)

    print(f"\nTotal records in Stage 1: {len(metadata_df)}")
    print(f"Datasets: {metadata_df['dataset_name'].unique()}")
    print(f"Splits: {metadata_df['split'].value_counts().to_dict()}")

    # Create small dataset
    print("\n" + "-"*70)
    print("Creating small test dataset...")
    test_dataset = ECGDataset(metadata_df, split='train', max_samples=10)

    print(f"\nTest dataset size: {len(test_dataset)}")

    # Load one sample
    print("\nLoading sample 0...")
    sample = test_dataset[0]

    print(f"  Signal shape: {sample['signal'].shape}")
    print(f"  Center ID: {sample['center_id']}")
    print(f"  Dataset: {sample['metadata']['dataset_name']}")
    print(f"  SHD labels: {sample['labels']['shd']}")
    print(f"  VA labels: {sample['labels']['va']}")
    print(f"  Rhythm labels: {sample['labels']['rhythm']}")

    # Test DataLoader
    print("\n" + "-"*70)
    print("Testing DataLoader...")
    dataloaders = create_dataloaders(strategy='pooled', batch_size=4,
                                    num_workers=0, max_train_samples=20,
                                    max_val_samples=10)

    train_loader = dataloaders['train']
    print(f"Train loader: {len(train_loader)} batches")

    # Load one batch
    for batch in train_loader:
        print(f"\nFirst batch:")
        print(f"  Signal: {batch['signal'].shape}")
        print(f"  Center IDs: {batch['center_id']}")
        print(f"  SHD labels: {batch['labels']['shd'].shape}")
        print(f"  SHD masks: {batch['labels']['shd_mask'].shape}")
        break

    print("\n" + "="*70)
    print("DATA PIPELINE TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    test_data_pipeline()
