"""
Stage 0: Data Audit & Preprocessing Prototype
Multi-center ECG Study Data Preprocessing

This script performs:
1. Data audit across multiple ECG datasets
2. Unified preprocessing pipeline
3. Quality control checks
4. Generation of QC figures and tables
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import scipy.signal as signal
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import traceback
from collections import defaultdict
import wfdb

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_SEED = 2025
np.random.seed(RANDOM_SEED)

# Define canonical lead order
CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]

# Target duration and QC parameters
TARGET_DURATION_SEC = 10
QC_N_SAMPLES = 50  # Number of records to sample for QC
EPSILON = 1e-8  # Small value to avoid division by zero

# Filter parameters
FILTER_LOWCUT = 0.5  # Hz
FILTER_HIGHCUT = 40  # Hz
NOTCH_FREQ = 50  # Hz (European standard; use 60 for US)
FILTER_ORDER = 4

# Project root
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
DATA_ROOT = PROJECT_ROOT / "data"

# Dataset configuration
DATASET_CONFIG = {
    "PTBXL": {
        "data_root": DATA_ROOT / "ptb-xl",
        "type": "wfdb_hierarchical",
        "metadata_file": "ptbxl_database.csv",
        "records_subdir": "records100",  # Use 100 Hz version
        "sampling_rate": 100,
        "lead_mapping": {
            "I": "I", "II": "II", "III": "III",
            "aVR": "aVR", "aVL": "aVL", "aVF": "aVF",
            "V1": "V1", "V2": "V2", "V3": "V3",
            "V4": "V4", "V5": "V5", "V6": "V6"
        }
    },
    "Chapman": {
        "data_root": DATA_ROOT / "chapman_shaoxing",
        "type": "wfdb_flat",
        "sampling_rate": 500,
        "lead_mapping": {
            "I": "I", "II": "II", "III": "III",
            "aVR": "aVR", "aVL": "aVL", "aVF": "aVF",
            "V1": "V1", "V2": "V2", "V3": "V3",
            "V4": "V4", "V5": "V5", "V6": "V6"
        }
    },
    "Georgia": {
        "data_root": DATA_ROOT / "georgia",
        "type": "wfdb_flat",
        "sampling_rate": 500,
        "lead_mapping": {
            "I": "I", "II": "II", "III": "III",
            "aVR": "aVR", "aVL": "aVL", "aVF": "aVF",
            "V1": "V1", "V2": "V2", "V3": "V3",
            "V4": "V4", "V5": "V5", "V6": "V6"
        }
    },
    "Zheng": {
        "data_root": DATA_ROOT / "zheng_large12lead" / "WFDBRecords",
        "type": "wfdb_nested",
        "sampling_rate": 500,
        "lead_mapping": {
            "I": "I", "II": "II", "III": "III",
            "aVR": "aVR", "aVL": "aVL", "aVF": "aVF",
            "V1": "V1", "V2": "V2", "V3": "V3",
            "V4": "V4", "V5": "V5", "V6": "V6"
        }
    }
}


class ECGPreprocessor:
    """Main class for ECG data preprocessing"""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.codes_dir = output_dir / "codes"
        self.figures_dir = output_dir / "figures"
        self.tables_dir = output_dir / "tables"
        self.others_dir = output_dir / "others"

        # Statistics storage
        self.dataset_stats = {}
        self.processing_logs = []

    def log(self, message: str):
        """Log message to console and storage"""
        print(message)
        self.processing_logs.append(message)

    def discover_datasets(self) -> Dict:
        """Discover which datasets are actually available"""
        available_datasets = {}

        for dataset_name, config in DATASET_CONFIG.items():
            data_root = Path(config["data_root"])
            if data_root.exists():
                available_datasets[dataset_name] = config
                self.log(f"✓ Found dataset: {dataset_name} at {data_root}")
            else:
                self.log(f"✗ Dataset not found: {dataset_name} (expected at {data_root})")

        return available_datasets

    def get_record_list(self, dataset_name: str, config: Dict) -> List[str]:
        """Get list of record IDs for a dataset"""
        data_root = Path(config["data_root"])
        record_list = []

        if config["type"] == "wfdb_hierarchical":
            # PTBXL structure
            metadata_file = data_root / config["metadata_file"]
            if metadata_file.exists():
                df = pd.read_csv(metadata_file)
                # Get record paths from filename_lr column
                record_list = df["filename_lr"].tolist()
                self.log(f"  Found {len(record_list)} records from metadata CSV")
            else:
                self.log(f"  Warning: Metadata file not found at {metadata_file}")

        elif config["type"] == "wfdb_flat":
            # Chapman/Georgia structure - flat directory with .hea files
            hea_files = list(data_root.glob("*.hea"))
            record_list = [f.stem for f in hea_files]
            self.log(f"  Found {len(record_list)} .hea files")

        elif config["type"] == "wfdb_nested":
            # Zheng structure - nested directories
            for subdir1 in sorted(data_root.iterdir()):
                if subdir1.is_dir():
                    for subdir2 in sorted(subdir1.iterdir()):
                        if subdir2.is_dir():
                            for hea_file in subdir2.glob("*.hea"):
                                # Store relative path from WFDBRecords
                                rel_path = hea_file.relative_to(data_root)
                                record_list.append(str(rel_path.parent / hea_file.stem))
            self.log(f"  Found {len(record_list)} nested records")

        return record_list

    def load_ecg_signal(self, dataset_name: str, config: Dict, record_id: str) -> Optional[Tuple[np.ndarray, int, List[str]]]:
        """
        Load ECG signal from disk
        Returns: (signal, sampling_rate, lead_names) or None if failed
        signal shape: (n_leads, n_samples)
        """
        data_root = Path(config["data_root"])

        try:
            if config["type"] == "wfdb_hierarchical":
                # PTBXL: record_id is a path like "records100/00000/00001_lr"
                record_path = data_root / record_id
                record = wfdb.rdrecord(str(record_path))

            elif config["type"] == "wfdb_flat":
                # Chapman/Georgia: record_id is just the filename stem
                record_path = data_root / record_id
                record = wfdb.rdrecord(str(record_path))

            elif config["type"] == "wfdb_nested":
                # Zheng: record_id includes subdirectory structure
                record_path = data_root / record_id
                record = wfdb.rdrecord(str(record_path))

            # Extract signal and metadata
            signal = record.p_signal.T  # Transpose to (n_leads, n_samples)
            fs = record.fs
            lead_names = record.sig_name

            return signal, fs, lead_names

        except Exception as e:
            self.log(f"  Error loading {record_id}: {str(e)}")
            return None

    def analyze_raw_data(self, dataset_name: str, config: Dict, record_list: List[str],
                        sample_size: int = 1000) -> Dict:
        """Analyze raw data statistics"""
        self.log(f"\nAnalyzing raw data for {dataset_name}...")

        stats = {
            "dataset_name": dataset_name,
            "n_records_total": len(record_list),
            "n_records_sampled": 0,
            "n_records_loaded": 0,
            "sampling_rates": [],
            "durations_sec": [],
            "n_leads_list": [],
            "lead_names_seen": set(),
            "errors": []
        }

        # Sample records for analysis
        if len(record_list) > sample_size:
            sampled_records = np.random.choice(record_list, sample_size, replace=False)
        else:
            sampled_records = record_list

        stats["n_records_sampled"] = len(sampled_records)

        for i, record_id in enumerate(sampled_records):
            if i % 100 == 0 and i > 0:
                self.log(f"  Analyzed {i}/{len(sampled_records)} records...")

            result = self.load_ecg_signal(dataset_name, config, record_id)
            if result is None:
                stats["errors"].append(f"Failed to load {record_id}")
                continue

            signal, fs, lead_names = result
            n_leads, n_samples = signal.shape
            duration_sec = n_samples / fs

            stats["sampling_rates"].append(fs)
            stats["durations_sec"].append(duration_sec)
            stats["n_leads_list"].append(n_leads)
            stats["lead_names_seen"].update(lead_names)
            stats["n_records_loaded"] += 1

        # Compute summary statistics
        if stats["n_records_loaded"] > 0:
            stats["fs_mean"] = np.mean(stats["sampling_rates"])
            stats["fs_std"] = np.std(stats["sampling_rates"])
            stats["fs_unique"] = sorted(list(set(stats["sampling_rates"])))
            stats["duration_mean"] = np.mean(stats["durations_sec"])
            stats["duration_std"] = np.std(stats["durations_sec"])
            stats["duration_min"] = np.min(stats["durations_sec"])
            stats["duration_max"] = np.max(stats["durations_sec"])
            stats["n_leads_median"] = int(np.median(stats["n_leads_list"]))
            stats["n_leads_min"] = int(np.min(stats["n_leads_list"]))
            stats["n_leads_max"] = int(np.max(stats["n_leads_list"]))

        self.log(f"  Successfully analyzed {stats['n_records_loaded']} records")
        return stats

    def apply_bandpass_filter(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """Apply band-pass filter to ECG signal"""
        nyquist = fs / 2
        low = FILTER_LOWCUT / nyquist
        high = FILTER_HIGHCUT / nyquist

        # Design Butterworth filter
        b, a = signal.butter(FILTER_ORDER, [low, high], btype='band')

        # Apply filter to each lead
        filtered_signal = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered_signal[i] = signal.filtfilt(b, a, signal_data[i])

        return filtered_signal

    def apply_notch_filter(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """Apply notch filter to remove power line interference"""
        nyquist = fs / 2
        f0 = NOTCH_FREQ / nyquist
        Q = 30  # Quality factor

        # Design notch filter
        b, a = signal.iirnotch(f0, Q)

        # Apply filter to each lead
        filtered_signal = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered_signal[i] = signal.filtfilt(b, a, signal_data[i])

        return filtered_signal

    def normalize_lead_order(self, signal_data: np.ndarray, lead_names: List[str],
                            lead_mapping: Dict) -> np.ndarray:
        """
        Normalize lead order to canonical order
        Returns: (n_canonical_leads, n_samples) array
        """
        n_samples = signal_data.shape[1]
        normalized_signal = np.zeros((len(CANONICAL_LEADS), n_samples))

        # Map each canonical lead
        for i, canonical_lead in enumerate(CANONICAL_LEADS):
            found = False
            for j, raw_lead_name in enumerate(lead_names):
                # Check if this raw lead maps to the canonical lead
                if lead_mapping.get(raw_lead_name, raw_lead_name) == canonical_lead:
                    normalized_signal[i] = signal_data[j]
                    found = True
                    break

            # If lead not found, leave as zeros (already initialized)
            if not found:
                pass  # Already zeros

        return normalized_signal

    def normalize_duration(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """
        Normalize duration to 10 seconds
        - If longer: center crop
        - If shorter: zero-pad at end
        """
        n_leads, n_samples = signal_data.shape
        target_samples = int(TARGET_DURATION_SEC * fs)

        if n_samples == target_samples:
            return signal_data

        elif n_samples > target_samples:
            # Center crop
            start = (n_samples - target_samples) // 2
            end = start + target_samples
            return signal_data[:, start:end]

        else:
            # Zero-pad at end
            padded_signal = np.zeros((n_leads, target_samples))
            padded_signal[:, :n_samples] = signal_data
            return padded_signal

    def normalize_amplitude(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Normalize amplitude using median and IQR for robustness
        """
        normalized_signal = np.zeros_like(signal_data)

        for i in range(signal_data.shape[0]):
            lead_signal = signal_data[i]

            # Compute robust statistics
            median = np.median(lead_signal)
            q75, q25 = np.percentile(lead_signal, [75, 25])
            iqr = q75 - q25

            # Normalize: subtract median, divide by IQR (+ epsilon)
            normalized_signal[i] = (lead_signal - median) / (iqr + EPSILON)

        return normalized_signal

    def preprocess_record(self, dataset_name: str, config: Dict, record_id: str) -> Optional[np.ndarray]:
        """
        Complete preprocessing pipeline for one record
        Returns: preprocessed signal (n_leads, target_samples) or None if failed
        """
        # Load signal
        result = self.load_ecg_signal(dataset_name, config, record_id)
        if result is None:
            return None

        signal_data, fs, lead_names = result

        # Step 1: Normalize lead order
        signal_data = self.normalize_lead_order(signal_data, lead_names, config["lead_mapping"])

        # Step 2: Normalize duration to 10 seconds
        signal_data = self.normalize_duration(signal_data, fs)

        # Step 3: Apply filters (before amplitude normalization to preserve signal characteristics)
        signal_data = self.apply_bandpass_filter(signal_data, fs)
        signal_data = self.apply_notch_filter(signal_data, fs)

        # Step 4: Normalize amplitude
        signal_data = self.normalize_amplitude(signal_data)

        # Step 5: Check for NaN/Inf
        if np.any(np.isnan(signal_data)) or np.any(np.isinf(signal_data)):
            return None

        return signal_data

    def process_dataset(self, dataset_name: str, config: Dict) -> Dict:
        """Process entire dataset"""
        self.log(f"\n{'='*60}")
        self.log(f"Processing dataset: {dataset_name}")
        self.log(f"{'='*60}")

        # Get record list
        record_list = self.get_record_list(dataset_name, config)

        if len(record_list) == 0:
            self.log(f"No records found for {dataset_name}")
            return None

        # Analyze raw data
        raw_stats = self.analyze_raw_data(dataset_name, config, record_list, sample_size=1000)

        # Process records (sample for speed)
        max_records_to_process = 500  # Limit for Stage 0 prototype
        if len(record_list) > max_records_to_process:
            self.log(f"\nProcessing sample of {max_records_to_process} records (out of {len(record_list)})")
            records_to_process = np.random.choice(record_list, max_records_to_process, replace=False).tolist()
        else:
            records_to_process = record_list

        processing_stats = {
            "n_records_attempted": len(records_to_process),
            "n_records_success": 0,
            "n_records_failed": 0,
            "successful_record_ids": [],
            "failed_record_ids": []
        }

        self.log(f"\nPreprocessing {len(records_to_process)} records...")

        for i, record_id in enumerate(records_to_process):
            if i % 50 == 0 and i > 0:
                self.log(f"  Processed {i}/{len(records_to_process)} records...")

            preprocessed = self.preprocess_record(dataset_name, config, record_id)

            if preprocessed is not None:
                processing_stats["n_records_success"] += 1
                processing_stats["successful_record_ids"].append(record_id)
            else:
                processing_stats["n_records_failed"] += 1
                processing_stats["failed_record_ids"].append(record_id)

        self.log(f"\nPreprocessing complete:")
        self.log(f"  Success: {processing_stats['n_records_success']}")
        self.log(f"  Failed: {processing_stats['n_records_failed']}")

        # Combine statistics
        stats = {
            **raw_stats,
            **processing_stats
        }

        return stats

    def generate_qc_figure_single(self, dataset_name: str, config: Dict,
                                  record_id: str, signal: np.ndarray, fs: int):
        """Generate QC figure for a single record"""
        fig, axes = plt.subplots(12, 1, figsize=(10, 14), sharex=True)
        fig.suptitle(f"{dataset_name} - {record_id}", fontsize=14, fontweight='bold')

        time_axis = np.arange(signal.shape[1]) / fs

        for i, lead_name in enumerate(CANONICAL_LEADS):
            axes[i].plot(time_axis, signal[i], 'k-', linewidth=0.5)
            axes[i].set_ylabel(lead_name, fontsize=10)
            axes[i].grid(True, alpha=0.3)
            axes[i].tick_params(labelsize=9)

        axes[-1].set_xlabel('Time (seconds)', fontsize=11)

        plt.tight_layout()

        # Save figure
        safe_record_id = record_id.replace('/', '_').replace('\\', '_')
        fig_path = self.figures_dir / f"Stage0_QC_{dataset_name}_record_{safe_record_id}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()

    def generate_qc_figure_montage(self, dataset_name: str, config: Dict,
                                   record_ids: List[str], signals: List[np.ndarray], fs: int):
        """Generate montage QC figure with multiple records"""
        n_records = len(record_ids)
        n_cols = 3
        n_rows = (n_records + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle(f"{dataset_name} - Sample Records (Montage)", fontsize=16, fontweight='bold')

        for idx, (record_id, signal) in enumerate(zip(record_ids, signals)):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]

            time_axis = np.arange(signal.shape[1]) / fs

            # Plot first 3 leads only for compact view
            for i in range(min(3, len(CANONICAL_LEADS))):
                ax.plot(time_axis, signal[i] + i*2, linewidth=0.5, label=CANONICAL_LEADS[i])

            safe_record_id = str(record_id).replace('/', '_')[:20]
            ax.set_title(safe_record_id, fontsize=9)
            ax.set_xlabel('Time (s)', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6, loc='upper right')

        # Hide empty subplots
        for idx in range(n_records, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')

        plt.tight_layout()

        fig_path = self.figures_dir / f"Stage0_QC_{dataset_name}_montage.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()

    def generate_qc_figures(self, dataset_name: str, config: Dict, stats: Dict):
        """Generate all QC figures for a dataset"""
        self.log(f"\nGenerating QC figures for {dataset_name}...")

        if stats["n_records_success"] == 0:
            self.log(f"  No successful records to visualize")
            return

        # Sample records for QC
        successful_records = stats["successful_record_ids"]
        n_to_sample = min(QC_N_SAMPLES, len(successful_records))
        sampled_record_ids = np.random.choice(successful_records, n_to_sample, replace=False)

        # Generate individual QC figures (sample fewer for individual plots)
        n_individual = min(10, n_to_sample)
        self.log(f"  Generating {n_individual} individual QC figures...")

        for i, record_id in enumerate(sampled_record_ids[:n_individual]):
            preprocessed = self.preprocess_record(dataset_name, config, record_id)
            if preprocessed is not None:
                fs = config.get("sampling_rate", 500)
                self.generate_qc_figure_single(dataset_name, config, record_id, preprocessed, fs)

        # Generate montage figure
        self.log(f"  Generating montage figure...")
        n_montage = min(9, n_to_sample)
        montage_signals = []
        montage_ids = []

        for record_id in sampled_record_ids[:n_montage]:
            preprocessed = self.preprocess_record(dataset_name, config, record_id)
            if preprocessed is not None:
                montage_signals.append(preprocessed)
                montage_ids.append(record_id)

        if len(montage_signals) > 0:
            fs = config.get("sampling_rate", 500)
            self.generate_qc_figure_montage(dataset_name, config, montage_ids, montage_signals, fs)

        self.log(f"  QC figures generated")

    def create_overview_table(self, all_stats: Dict):
        """Create dataset overview CSV table"""
        self.log(f"\nCreating dataset overview table...")

        rows = []
        for dataset_name, stats in all_stats.items():
            if stats is None:
                continue

            row = {
                "dataset_name": dataset_name,
                "data_root": str(DATASET_CONFIG[dataset_name]["data_root"]),
                "n_records_raw": stats.get("n_records_total", 0),
                "n_records_processed": stats.get("n_records_attempted", 0),
                "n_records_success": stats.get("n_records_success", 0),
                "n_records_failed": stats.get("n_records_failed", 0),
                "mean_fs": f"{stats.get('fs_mean', 0):.1f}",
                "std_fs": f"{stats.get('fs_std', 0):.2f}",
                "fs_unique_values": ",".join([str(int(x)) for x in stats.get("fs_unique", [])]),
                "mean_duration_sec_raw": f"{stats.get('duration_mean', 0):.2f}",
                "std_duration_sec_raw": f"{stats.get('duration_std', 0):.2f}",
                "min_duration_sec_raw": f"{stats.get('duration_min', 0):.2f}",
                "max_duration_sec_raw": f"{stats.get('duration_max', 0):.2f}",
                "n_leads_median_raw": stats.get("n_leads_median", 0),
                "n_leads_min_raw": stats.get("n_leads_min", 0),
                "n_leads_max_raw": stats.get("n_leads_max", 0),
                "missing_lead_strategy": "filled with zeros",
                "notes": f"{len(stats.get('errors', []))} loading errors"
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        table_path = self.tables_dir / "Stage0_dataset_overview.csv"
        df.to_csv(table_path, index=False, encoding='utf-8')

        self.log(f"  Table saved to {table_path}")

    def generate_summary_markdown(self, all_stats: Dict, available_datasets: Dict):
        """Generate the single markdown summary file for Stage 0"""
        self.log(f"\nGenerating Stage 0 summary markdown...")

        md_lines = []

        # Header
        md_lines.append("# Stage 0 Summary: Data Audit & Preprocessing Prototype\n")
        md_lines.append("**Objective**: Verify raw ECG data consistency across multiple datasets and implement a unified preprocessing prototype.\n")
        md_lines.append(f"**Random Seed**: {RANDOM_SEED}\n")
        md_lines.append(f"**Date**: 2025-11-18\n")
        md_lines.append("\n---\n")

        # Assumptions & Configuration
        md_lines.append("## Assumptions & Configuration\n")
        md_lines.append("### Datasets Discovery\n")

        for dataset_name, config in DATASET_CONFIG.items():
            if dataset_name in available_datasets:
                md_lines.append(f"- ✓ **{dataset_name}**: Found at `{config['data_root']}`\n")
            else:
                md_lines.append(f"- ✗ **{dataset_name}**: Not found (expected at `{config['data_root']}`)\n")

        md_lines.append("\n### Canonical Lead Order\n")
        md_lines.append(f"```\n{CANONICAL_LEADS}\n```\n")

        md_lines.append("\n### Preprocessing Configuration\n")
        md_lines.append(f"- **Target Duration**: {TARGET_DURATION_SEC} seconds\n")
        md_lines.append(f"- **Duration Normalization Strategy**:\n")
        md_lines.append(f"  - If > 10s: center crop\n")
        md_lines.append(f"  - If < 10s: zero-pad at end\n")
        md_lines.append(f"- **Amplitude Normalization**: Median subtraction + IQR scaling (robust method)\n")
        md_lines.append(f"- **Filtering**:\n")
        md_lines.append(f"  - Band-pass filter: {FILTER_LOWCUT}-{FILTER_HIGHCUT} Hz (Butterworth, order {FILTER_ORDER})\n")
        md_lines.append(f"  - Notch filter: {NOTCH_FREQ} Hz (Q=30)\n")
        md_lines.append(f"- **Missing Leads Strategy**: Fill with zeros\n")
        md_lines.append("\n---\n")

        # Per-dataset sections
        for dataset_name in available_datasets.keys():
            stats = all_stats.get(dataset_name)
            if stats is None:
                continue

            md_lines.append(f"## Dataset: {dataset_name}\n")
            md_lines.append(f"- **Data Root**: `{DATASET_CONFIG[dataset_name]['data_root']}`\n")
            md_lines.append(f"- **Number of Records (raw)**: {stats.get('n_records_total', 'N/A')}\n")
            md_lines.append(f"- **Number of Records Sampled for Analysis**: {stats.get('n_records_sampled', 'N/A')}\n")
            md_lines.append(f"- **Number of Records Successfully Loaded**: {stats.get('n_records_loaded', 'N/A')}\n")
            md_lines.append(f"- **Number of Records Attempted for Preprocessing**: {stats.get('n_records_attempted', 'N/A')}\n")
            md_lines.append(f"- **Number of Records Successfully Preprocessed**: {stats.get('n_records_success', 'N/A')}\n")
            md_lines.append(f"- **Number of Records Failed**: {stats.get('n_records_failed', 'N/A')}\n")

            md_lines.append(f"\n### Sampling Rate Summary (Hz)\n")
            fs_mean = stats.get('fs_mean', None)
            fs_std = stats.get('fs_std', None)
            fs_unique = stats.get('fs_unique', None)
            md_lines.append(f"- Mean: {f'{fs_mean:.2f}' if fs_mean is not None else 'N/A'}\n")
            md_lines.append(f"- Std: {f'{fs_std:.2f}' if fs_std is not None else 'N/A'}\n")
            md_lines.append(f"- Unique values: {fs_unique if fs_unique is not None else 'N/A'}\n")

            md_lines.append(f"\n### Duration (raw, seconds)\n")
            duration_mean = stats.get('duration_mean', None)
            duration_std = stats.get('duration_std', None)
            duration_min = stats.get('duration_min', None)
            duration_max = stats.get('duration_max', None)
            md_lines.append(f"- Mean: {f'{duration_mean:.2f}' if duration_mean is not None else 'N/A'}\n")
            md_lines.append(f"- Std: {f'{duration_std:.2f}' if duration_std is not None else 'N/A'}\n")
            md_lines.append(f"- Min: {f'{duration_min:.2f}' if duration_min is not None else 'N/A'}\n")
            md_lines.append(f"- Max: {f'{duration_max:.2f}' if duration_max is not None else 'N/A'}\n")

            md_lines.append(f"\n### Number of Leads (raw)\n")
            md_lines.append(f"- Median: {stats.get('n_leads_median', 'N/A')}\n")
            md_lines.append(f"- Min: {stats.get('n_leads_min', 'N/A')}\n")
            md_lines.append(f"- Max: {stats.get('n_leads_max', 'N/A')}\n")

            md_lines.append(f"\n### Lead Names Observed\n")
            lead_names = sorted(list(stats.get('lead_names_seen', set())))
            md_lines.append(f"```\n{lead_names}\n```\n")

            md_lines.append(f"\n### Missing Leads Handling\n")
            md_lines.append(f"- Strategy: Fill missing leads with zeros\n")

            if len(stats.get('errors', [])) > 0:
                md_lines.append(f"\n### Anomalies Detected\n")
                md_lines.append(f"- {len(stats['errors'])} records failed to load during initial analysis\n")

            md_lines.append(f"\n### QC Figures\n")
            # List figures
            fig_files = sorted(self.figures_dir.glob(f"Stage0_QC_{dataset_name}_*.png"))
            for fig_file in fig_files:
                rel_path = fig_file.relative_to(self.output_dir.parent)
                md_lines.append(f"- `{rel_path}`\n")

            md_lines.append("\n---\n")

        # Tables section
        md_lines.append("## Tables\n")
        table_files = sorted(self.tables_dir.glob("*.csv"))
        for table_file in table_files:
            rel_path = table_file.relative_to(self.output_dir.parent)
            md_lines.append(f"- `{rel_path}`\n")
        md_lines.append("\n---\n")

        # Data Integrity & QC Results
        md_lines.append("## Data Integrity & QC Results\n")
        md_lines.append("\n### Post-Preprocessing Checks\n")
        md_lines.append("- **NaN/Inf Values**: All preprocessed records are checked for NaN/Inf; records with these values are excluded.\n")
        md_lines.append("- **Duration Consistency**: All preprocessed records have exactly 10 seconds duration.\n")
        md_lines.append("- **Lead Order Consistency**: All preprocessed records follow the canonical lead order with 12 leads.\n")
        md_lines.append("- **Sampling Rate**: Each dataset maintains its native sampling rate (PTBXL: 100 Hz, others: 500 Hz).\n")

        total_success = sum(stats.get('n_records_success', 0) for stats in all_stats.values() if stats)
        total_failed = sum(stats.get('n_records_failed', 0) for stats in all_stats.values() if stats)

        md_lines.append(f"\n### Overall Statistics\n")
        md_lines.append(f"- **Total Records Successfully Preprocessed**: {total_success}\n")
        md_lines.append(f"- **Total Records Failed**: {total_failed}\n")
        md_lines.append(f"- **Success Rate**: {100*total_success/(total_success+total_failed):.1f}%\n")
        md_lines.append("\n---\n")

        # Stage 0 Status
        md_lines.append("## Stage 0 Status\n")

        n_datasets_found = len(available_datasets)
        n_datasets_processed = sum(1 for stats in all_stats.values() if stats and stats.get('n_records_success', 0) > 0)

        if n_datasets_processed >= 3 and total_success > 100:
            status = "PASS"
            notes = f"Successfully preprocessed {n_datasets_processed} datasets with {total_success} total records. No blocking issues for Stage 1."
        elif n_datasets_processed >= 1:
            status = "PARTIAL"
            notes = f"Preprocessed {n_datasets_processed} out of {n_datasets_found} available datasets. Some datasets may have issues but core pipeline is functional."
        else:
            status = "FAIL"
            notes = "No datasets successfully preprocessed. Cannot proceed to Stage 1."

        md_lines.append(f"- **STATUS**: **{status}**\n")
        md_lines.append(f"- **Notes**: {notes}\n")

        # Write to file
        summary_path = self.output_dir / "stage0_summary.md"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.writelines(md_lines)

        self.log(f"  Summary saved to {summary_path}")

    def run(self):
        """Main execution flow"""
        self.log("="*70)
        self.log("STAGE 0: DATA AUDIT & PREPROCESSING PROTOTYPE")
        self.log("="*70)

        # Discover datasets
        available_datasets = self.discover_datasets()

        if len(available_datasets) == 0:
            self.log("\nERROR: No datasets found!")
            # Still create summary
            self.generate_summary_markdown({}, {})
            return

        # Process each dataset
        all_stats = {}
        for dataset_name, config in available_datasets.items():
            try:
                stats = self.process_dataset(dataset_name, config)
                all_stats[dataset_name] = stats

                # Generate QC figures
                if stats and stats.get('n_records_success', 0) > 0:
                    self.generate_qc_figures(dataset_name, config, stats)

            except Exception as e:
                self.log(f"\nERROR processing {dataset_name}: {str(e)}")
                self.log(traceback.format_exc())
                all_stats[dataset_name] = None

        # Create overview table
        self.create_overview_table(all_stats)

        # Generate summary markdown
        self.generate_summary_markdown(all_stats, available_datasets)

        self.log("\n" + "="*70)
        self.log("STAGE 0 COMPLETE")
        self.log("="*70)


def main():
    """Main entry point"""
    output_dir = PROJECT_ROOT / "stage0"

    preprocessor = ECGPreprocessor(output_dir)
    preprocessor.run()


if __name__ == "__main__":
    main()
