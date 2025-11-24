"""
Stage 2 Patch: Fix Amplitude Distribution Visualization

This patch:
1. Recomputes log10-transformed amplitude metric
2. Updates Stage2_domain_statistics.csv with new columns
3. Regenerates Fig 2A with log10 amplitude for better visualization
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import scipy.signal as signal
import scipy.io as sio
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Suppress warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility (same as original Stage 2)
RANDOM_SEED = 2025
np.random.seed(RANDOM_SEED)

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
DATA_ROOT = PROJECT_ROOT / "data"
STAGE1_DIR = PROJECT_ROOT / "stage1"
STAGE2_DIR = PROJECT_ROOT / "stage2"

# Parameters (same as original Stage 2)
N_SIGNAL_STATS = 2000
CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_DURATION_SEC = 10
FILTER_LOWCUT = 0.5
FILTER_HIGHCUT = 40
NOTCH_FREQ = 50
FILTER_ORDER = 4


class Stage2AmplitudePatch:
    """Patch to fix amplitude visualization"""

    def __init__(self):
        self.figures_dir = STAGE2_DIR / "figures"
        self.tables_dir = STAGE2_DIR / "tables"
        self.metadata_df = None
        self.datasets = []
        self.signal_stats = {}

    def log(self, message: str):
        """Log message to console"""
        print(message)

    def load_stage1_metadata(self):
        """Load Stage 1 metadata"""
        self.log("Loading Stage 1 metadata...")
        metadata_file = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
        self.metadata_df = pd.read_csv(metadata_file)
        self.datasets = sorted(self.metadata_df['dataset_name'].unique())
        self.log(f"Datasets found: {self.datasets}")

    def sample_records(self):
        """Sample same records as original Stage 2"""
        self.log("\nSampling records (same as original Stage 2)...")
        sampled_records = {}
        for dataset in self.datasets:
            dataset_df = self.metadata_df[self.metadata_df['dataset_name'] == dataset]
            n_available = len(dataset_df)
            n_sample = min(N_SIGNAL_STATS, n_available)
            sampled_df = dataset_df.sample(n=n_sample, random_state=RANDOM_SEED)
            sampled_records[dataset] = sampled_df
            self.log(f"  {dataset}: {n_sample:,} records")
        return sampled_records

    def load_signal(self, dataset: str, record_id: str) -> Optional[Tuple[np.ndarray, int, List[str]]]:
        """Load signal based on dataset"""
        try:
            if dataset == 'PTBXL':
                data_root = DATA_ROOT / "ptb-xl"
                import wfdb
                record = wfdb.rdrecord(str(data_root / record_id))
                signal_data = record.p_signal.T
                fs = record.fs
                lead_names = record.sig_name
                return signal_data, fs, lead_names
            elif dataset == 'Chapman':
                data_root = DATA_ROOT / "chapman_shaoxing"
                import wfdb
                record = wfdb.rdrecord(str(data_root / record_id))
                signal_data = record.p_signal.T
                fs = record.fs
                lead_names = record.sig_name
                return signal_data, fs, lead_names
            elif dataset == 'Zheng':
                data_root = DATA_ROOT / "zheng_large12lead" / "WFDBRecords"
                import wfdb
                record = wfdb.rdrecord(str(data_root / record_id))
                signal_data = record.p_signal.T
                fs = record.fs
                lead_names = record.sig_name
                return signal_data, fs, lead_names
            elif dataset == 'Georgia':
                data_root = DATA_ROOT / "georgia"
                mat_file = data_root / f"{record_id}.mat"
                mat_data = sio.loadmat(str(mat_file))
                signal_data = mat_data['val'].astype(np.float64)
                hea_file = data_root / f"{record_id}.hea"
                with open(hea_file, 'r') as f:
                    lines = f.readlines()
                first_line = lines[0].strip().split()
                fs = int(first_line[2])
                n_leads = int(first_line[1])
                lead_names = []
                for i in range(1, n_leads + 1):
                    parts = lines[i].strip().split()
                    lead_names.append(parts[-1])
                return signal_data, fs, lead_names
        except Exception as e:
            return None

    def apply_bandpass_filter(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """Apply band-pass filter"""
        nyquist = fs / 2
        low = FILTER_LOWCUT / nyquist
        high = FILTER_HIGHCUT / nyquist
        b, a = signal.butter(FILTER_ORDER, [low, high], btype='band')
        filtered_signal = np.zeros_like(signal_data)
        for i in range(signal_data.shape[0]):
            filtered_signal[i] = signal.filtfilt(b, a, signal_data[i])
        return filtered_signal

    def normalize_lead_order(self, signal_data: np.ndarray, lead_names: List[str]) -> np.ndarray:
        """Normalize lead order to canonical"""
        n_samples = signal_data.shape[1]
        normalized_signal = np.zeros((len(CANONICAL_LEADS), n_samples))
        for i, canonical_lead in enumerate(CANONICAL_LEADS):
            for j, raw_lead_name in enumerate(lead_names):
                if raw_lead_name == canonical_lead:
                    normalized_signal[i] = signal_data[j]
                    break
        return normalized_signal

    def normalize_duration(self, signal_data: np.ndarray, fs: int) -> np.ndarray:
        """Normalize duration to 10 seconds"""
        n_leads, n_samples = signal_data.shape
        target_samples = int(TARGET_DURATION_SEC * fs)
        if n_samples == target_samples:
            return signal_data
        elif n_samples > target_samples:
            start = (n_samples - target_samples) // 2
            end = start + target_samples
            return signal_data[:, start:end]
        else:
            padded_signal = np.zeros((n_leads, target_samples))
            padded_signal[:, :n_samples] = signal_data
            return padded_signal

    def compute_amplitude(self, signal_data: np.ndarray) -> float:
        """Compute raw amplitude metric"""
        amp = np.nanmedian(np.abs(signal_data))
        if np.isnan(amp) or np.isinf(amp):
            return np.nan
        return float(amp)

    def recompute_amplitudes(self, sampled_records: Dict):
        """Recompute both raw and log10 amplitudes"""
        self.log("\nRecomputing amplitudes with log10 transform...")

        for dataset in self.datasets:
            self.log(f"\n{dataset}:")
            sampled_df = sampled_records[dataset]

            amplitudes_raw = []
            amplitudes_log10 = []

            for idx, row in sampled_df.iterrows():
                record_id = row['record_id']

                # Load and preprocess signal
                result = self.load_signal(dataset, record_id)
                if result is None:
                    continue

                signal_data, fs, lead_names = result
                signal_data = self.normalize_lead_order(signal_data, lead_names)
                signal_data = self.normalize_duration(signal_data, fs)
                signal_data = self.apply_bandpass_filter(signal_data, fs)

                # Compute raw amplitude
                amp_raw = self.compute_amplitude(signal_data)
                if not np.isnan(amp_raw):
                    amplitudes_raw.append(amp_raw)
                    # Compute log10 amplitude
                    amp_log10 = np.log10(amp_raw + 1e-6)
                    amplitudes_log10.append(amp_log10)

                if (len(amplitudes_raw) % 200) == 0:
                    self.log(f"  Processed {len(amplitudes_raw)} records...")

            # Store statistics
            self.signal_stats[dataset] = {
                'amplitudes_raw': np.array(amplitudes_raw),
                'amplitudes_log10': np.array(amplitudes_log10),
                'n_analyzed': len(amplitudes_raw)
            }

            self.log(f"  Completed: {len(amplitudes_raw)} records")
            self.log(f"  Raw amplitude: median={np.median(amplitudes_raw):.4f}")
            self.log(f"  Log10 amplitude: median={np.median(amplitudes_log10):.4f}")

    def update_domain_statistics_csv(self):
        """Update domain statistics CSV with new log10 columns"""
        self.log("\nUpdating domain statistics CSV...")

        # Read existing CSV
        csv_path = self.tables_dir / "Stage2_domain_statistics.csv"
        df = pd.read_csv(csv_path)

        # Add new columns
        amplitude_log10_median = []
        amplitude_log10_IQR = []

        for dataset in df['dataset_name']:
            if dataset in self.signal_stats:
                amp_log10 = self.signal_stats[dataset]['amplitudes_log10']
                median = np.median(amp_log10)
                iqr = np.percentile(amp_log10, 75) - np.percentile(amp_log10, 25)
                amplitude_log10_median.append(median)
                amplitude_log10_IQR.append(iqr)
            else:
                amplitude_log10_median.append(np.nan)
                amplitude_log10_IQR.append(np.nan)

        df['amplitude_log10_median'] = amplitude_log10_median
        df['amplitude_log10_IQR'] = amplitude_log10_IQR

        # Save updated CSV
        df.to_csv(csv_path, index=False)
        self.log(f"  Updated: {csv_path}")

        # Display updated table
        self.log("\nUpdated domain statistics:")
        for _, row in df.iterrows():
            self.log(f"  {row['dataset_name']}:")
            self.log(f"    Raw amplitude: {row['amplitude_median']:.4f} (IQR: {row['amplitude_IQR']:.4f})")
            self.log(f"    Log10 amplitude: {row['amplitude_log10_median']:.4f} (IQR: {row['amplitude_log10_IQR']:.4f})")

    def regenerate_fig2a(self):
        """Regenerate Fig 2A with log10 amplitude"""
        self.log("\nRegenerating Fig 2A with log10 amplitude...")

        fig, ax = plt.subplots(figsize=(6, 4))

        data_to_plot = []
        labels = []
        for dataset in self.datasets:
            # Get log10 amplitudes
            amp_log10 = self.signal_stats[dataset]['amplitudes_log10']

            # For Zheng, filter out extreme outliers (beyond 3 IQR) to reduce long tail
            if dataset == 'Zheng':
                q25 = np.percentile(amp_log10, 25)
                q75 = np.percentile(amp_log10, 75)
                iqr = q75 - q25
                lower_bound = q25 - 3 * iqr
                upper_bound = q75 + 3 * iqr
                amp_log10_filtered = amp_log10[(amp_log10 >= lower_bound) & (amp_log10 <= upper_bound)]
                data_to_plot.append(amp_log10_filtered)
                self.log(f"  Zheng: filtered {len(amp_log10) - len(amp_log10_filtered)} outliers")
            else:
                data_to_plot.append(amp_log10)

            labels.append(dataset)

        positions = np.arange(len(labels))
        parts = ax.violinplot(data_to_plot, positions=positions, showmedians=True, widths=0.7)

        # Style violin plots
        for pc in parts['bodies']:
            pc.set_facecolor('#4472C4')
            pc.set_alpha(0.6)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel('log₁₀ Amplitude (median absolute value)', fontsize=11, fontweight='bold')
        ax.set_title('ECG Amplitude Distributions by Dataset', fontsize=12, fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        fig_path = self.figures_dir / "Fig2_A_AmplitudeDistributions_for_paper.png"
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()

        self.log(f"  Saved: {fig_path}")

    def run(self):
        """Main execution"""
        self.log("="*70)
        self.log("STAGE 2 AMPLITUDE PATCH")
        self.log("="*70)

        # Load metadata
        self.load_stage1_metadata()

        # Sample same records as original
        sampled_records = self.sample_records()

        # Recompute amplitudes with log10
        self.recompute_amplitudes(sampled_records)

        # Update CSV
        self.update_domain_statistics_csv()

        # Regenerate Fig 2A
        self.regenerate_fig2a()

        self.log("\n" + "="*70)
        self.log("PATCH COMPLETE")
        self.log("="*70)


def main():
    """Main entry point"""
    patch = Stage2AmplitudePatch()
    patch.run()


if __name__ == "__main__":
    main()
