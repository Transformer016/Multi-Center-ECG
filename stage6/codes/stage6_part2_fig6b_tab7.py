"""
Stage 6 (Part 2): Generate Fig6_B + Tab7 - QRS/ST-T Attention Ratio Analysis

This script:
1. Loads all test samples from 4 centers (~13,816 samples)
2. Extracts attention maps for each sample
3. Detects R-peaks and computes QRS/ST-T attention ratios
4. Aggregates by center and task (SHD vs VA)
5. Generates Fig6_B: 2×2 subplot grid showing attention ratios
6. Generates Tab7: Statistical summary with bootstrap 95% CI
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal
import sys
import warnings
from tqdm import tqdm
import pickle

warnings.filterwarnings('ignore')

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage3_transformer_model import MultiTaskECGTransformer
from stage3_data_pipeline import ECGDataset
from torch.utils.data import DataLoader

# Set random seed
np.random.seed(42)
torch.manual_seed(42)

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE1_DIR = PROJECT_ROOT / "stage1"
STAGE4_DIR = PROJECT_ROOT / "stage4"
STAGE6_DIR = PROJECT_ROOT / "stage6"
CHECKPOINT_DIR = STAGE4_DIR / "others"
STAGE6_FIGURES = STAGE6_DIR / "figures"
STAGE6_TABLES = STAGE6_DIR / "tables"
STAGE6_OTHERS = STAGE6_DIR / "others"

# Matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8

print("=" * 100)
print("STAGE 6 (PART 2): QRS/ST-T ATTENTION RATIO ANALYSIS")
print("=" * 100)
print()

# Progress file
progress_file = STAGE6_OTHERS / "progress_part2.txt"

def log_progress(message):
    """Log progress to file and console"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{timestamp}] {message}"
    print(log_msg)
    with open(progress_file, 'a') as f:
        f.write(log_msg + '\n')


# ============================================================================
# MODIFIED TRANSFORMER WITH ATTENTION EXTRACTION
# ============================================================================

class TransformerEncoderBlockWithAttention(nn.Module):
    """Transformer encoder block that returns attention weights"""

    def __init__(self, d_model=256, n_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()

        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                              batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, return_attention=False):
        if return_attention:
            attn_out, attn_weights = self.attention(x, x, x, need_weights=True,
                                                     average_attn_weights=False)
        else:
            attn_out, _ = self.attention(x, x, x)
            attn_weights = None

        x = self.norm1(x + self.dropout1(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)

        if return_attention:
            return x, attn_weights
        return x


class TransformerWithAttention(MultiTaskECGTransformer):
    """Transformer model with attention extraction"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Replace encoder layers
        n_layers = len(self.encoder_layers)
        d_model = kwargs.get('d_model', 256)
        n_heads = kwargs.get('n_heads', 8)
        d_ff = kwargs.get('d_ff', 1024)
        dropout = kwargs.get('dropout', 0.1)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlockWithAttention(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x, return_attention=False):
        # Patch embedding
        x = self.patch_embed(x)
        x = self.pos_encode(x)

        # Transformer encoder
        attention_maps = []
        for layer in self.encoder_layers:
            if return_attention:
                x, attn = layer(x, return_attention=True)
                attention_maps.append(attn)
            else:
                x = layer(x, return_attention=False)

        # Global pooling
        x_pooled = x.transpose(1, 2)
        x_pooled = self.pool(x_pooled)
        x_pooled = x_pooled.squeeze(-1)

        # Multi-task heads
        outputs = self.heads(x_pooled)

        if return_attention:
            return {'outputs': outputs, 'attention_maps': attention_maps}
        return outputs


# ============================================================================
# R-PEAK DETECTION AND SEGMENTATION
# ============================================================================

def detect_r_peaks_lead2(ecg_signal, fs=250):
    """Detect R-peaks using Lead II"""
    lead2 = ecg_signal[1, :]

    # Bandpass filter (5-15 Hz)
    sos = signal.butter(4, [5, 15], btype='band', fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, lead2)

    # Square and integrate
    squared = filtered ** 2
    window_size = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(window_size)/window_size, mode='same')

    # Find peaks
    min_distance = int(0.2 * fs)
    peaks, _ = signal.find_peaks(integrated, distance=min_distance,
                                  height=np.percentile(integrated, 60))

    return peaks


def segment_qrs_stt(ecg_length=2500, r_peaks=None, fs=250):
    """Segment ECG into QRS and ST-T regions"""
    qrs_mask = np.zeros(ecg_length, dtype=bool)
    stt_mask = np.zeros(ecg_length, dtype=bool)

    if r_peaks is None or len(r_peaks) == 0:
        qrs_mask[:] = True
        return qrs_mask, stt_mask

    qrs_before = int(0.04 * fs)
    qrs_after = int(0.08 * fs)
    stt_start = int(0.08 * fs)
    stt_end = int(0.40 * fs)

    for r_peak in r_peaks:
        qrs_start = max(0, r_peak - qrs_before)
        qrs_end = min(ecg_length, r_peak + qrs_after)
        qrs_mask[qrs_start:qrs_end] = True

        stt_start_idx = min(ecg_length, r_peak + stt_start)
        stt_end_idx = min(ecg_length, r_peak + stt_end)
        stt_mask[stt_start_idx:stt_end_idx] = True

    return qrs_mask, stt_mask


# ============================================================================
# ATTENTION MAP PROCESSING
# ============================================================================

def extract_attention_map(model, ecg_signal, device='cuda'):
    """Extract attention map from model"""
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(ecg_signal).float().unsqueeze(0).to(device)
        result = model(x, return_attention=True)
        attention_maps = result['attention_maps']

    # Average attention across layers and heads
    all_attentions = []
    for attn in attention_maps:
        attn = attn.squeeze(0).cpu().numpy()  # (n_heads, seq_len, seq_len)
        attn_to = attn.mean(axis=1).mean(axis=0)  # (seq_len,)
        all_attentions.append(attn_to)

    final_attention = np.stack(all_attentions).mean(axis=0)

    return final_attention


def map_attention_to_signal(attention_map, patch_size=50, stride=25, signal_length=2500):
    """Map patch-level attention to signal-level"""
    seq_len = len(attention_map)
    signal_attention = np.zeros(signal_length)
    counts = np.zeros(signal_length)

    for i, attn_val in enumerate(attention_map):
        start = i * stride
        end = min(signal_length, start + patch_size)
        signal_attention[start:end] += attn_val
        counts[start:end] += 1

    signal_attention = signal_attention / np.maximum(counts, 1)
    signal_attention = (signal_attention - signal_attention.min()) / \
                      (signal_attention.max() - signal_attention.min() + 1e-8)

    return signal_attention


def compute_qrs_stt_ratio(signal_attention, qrs_mask, stt_mask):
    """Compute QRS/ST-T attention ratios"""
    qrs_attention = signal_attention[qrs_mask].sum() if qrs_mask.any() else 0
    stt_attention = signal_attention[stt_mask].sum() if stt_mask.any() else 0

    total = qrs_attention + stt_attention

    if total > 0:
        qrs_ratio = qrs_attention / total
        stt_ratio = stt_attention / total
    else:
        qrs_ratio = 0.5
        stt_ratio = 0.5

    return qrs_ratio, stt_ratio


# ============================================================================
# LOAD MODELS
# ============================================================================

log_progress("Loading trained Transformer models...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log_progress(f"Using device: {device}")

model_config = {
    'n_leads': 12,
    'input_length': 2500,
    'patch_size': 50,
    'stride': 25,
    'd_model': 256,
    'n_heads': 8,
    'n_layers': 6,
    'd_ff': 1024,
    'dropout': 0.1,
    'n_shd': 5,
    'n_va': 4,
    'n_rhythm': 5
}

# Load Pooled ERM
model_pooled = TransformerWithAttention(**model_config)
checkpoint_pooled = torch.load(CHECKPOINT_DIR / "Transformer_PooledERM_best.pth",
                              map_location=device)
model_pooled.load_state_dict(checkpoint_pooled['model_state_dict'])
model_pooled = model_pooled.to(device)
model_pooled.eval()
log_progress("✅ Pooled ERM model loaded")

# Load DANN
model_dann = TransformerWithAttention(**model_config)
checkpoint_dann = torch.load(CHECKPOINT_DIR / "Transformer_DANN_lambda0.05_best.pth",
                            map_location=device)
model_dann.load_state_dict(checkpoint_dann['model_state_dict'])
model_dann = model_dann.to(device)
model_dann.eval()
log_progress("✅ DANN model loaded")

models = {'Pooled ERM': model_pooled, 'DANN': model_dann}


# ============================================================================
# PROCESS ALL TEST SAMPLES
# ============================================================================

log_progress("=" * 100)
log_progress("PROCESSING ALL TEST SAMPLES")
log_progress("=" * 100)

# Load metadata
metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
metadata_df = pd.read_csv(metadata_path)

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Storage for results
all_results = []

for center in centers:
    log_progress(f"\nProcessing center: {center}")

    # Create test dataset
    test_dataset = ECGDataset(metadata_df, split='test', dataset_filter=[center])
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                             num_workers=4, pin_memory=True)

    log_progress(f"  Total samples: {len(test_dataset)}")

    # Process each batch
    for batch_idx, batch in enumerate(tqdm(test_loader, desc=f"  {center}")):
        x = batch['signal']  # (batch, 12, 2500)
        labels = batch['labels']

        # For each sample in batch
        for i in range(len(x)):
            ecg_signal = x[i].numpy()  # (12, 2500)

            # Get labels
            shd_label = labels['shd'][i].numpy()
            shd_mask = labels['shd_mask'][i].numpy()
            va_label = labels['va'][i].numpy()
            va_mask = labels['va_mask'][i].numpy()

            # Detect R-peaks
            r_peaks = detect_r_peaks_lead2(ecg_signal)
            qrs_mask, stt_mask = segment_qrs_stt(2500, r_peaks)

            # Process with both models
            for model_name, model in models.items():
                # Extract attention
                attention_map = extract_attention_map(model, ecg_signal, device)
                signal_attention = map_attention_to_signal(attention_map)

                # Compute ratios
                qrs_ratio, stt_ratio = compute_qrs_stt_ratio(signal_attention, qrs_mask, stt_mask)

                # Store results
                all_results.append({
                    'center': center,
                    'model': model_name,
                    'qrs_ratio': qrs_ratio,
                    'stt_ratio': stt_ratio,
                    'has_shd': shd_label.sum() > 0,  # Has any SHD label
                    'has_va': va_label.sum() > 0,    # Has any VA label
                    'shd_mask_valid': shd_mask.sum() > 0,
                    'va_mask_valid': va_mask.sum() > 0
                })

    log_progress(f"  ✅ Completed {center}: {len(test_dataset)} samples processed")

# Save intermediate results
log_progress("\nSaving intermediate results...")
results_df = pd.DataFrame(all_results)
results_df.to_csv(STAGE6_OTHERS / 'attention_ratios_raw.csv', index=False)
log_progress(f"✅ Saved raw results: {len(results_df)} rows")


# ============================================================================
# AGGREGATE STATISTICS
# ============================================================================

log_progress("\n" + "=" * 100)
log_progress("COMPUTING STATISTICS WITH BOOTSTRAP CI")
log_progress("=" * 100)

def bootstrap_ci(data, n_bootstrap=200, ci=95):
    """Compute bootstrap confidence interval"""
    if len(data) == 0:
        return np.nan, np.nan, np.nan

    means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        means.append(np.mean(sample))

    mean = np.mean(data)
    lower = np.percentile(means, (100 - ci) / 2)
    upper = np.percentile(means, 100 - (100 - ci) / 2)

    return mean, lower, upper


# Aggregate by center, model, and task
stats = []

for center in centers:
    for model_name in ['Pooled ERM', 'DANN']:
        # Filter data
        center_model_data = results_df[(results_df['center'] == center) &
                                       (results_df['model'] == model_name)]

        # SHD task (samples with valid SHD labels)
        shd_data = center_model_data[center_model_data['shd_mask_valid']]
        if len(shd_data) > 0:
            qrs_mean, qrs_lower, qrs_upper = bootstrap_ci(shd_data['qrs_ratio'].values)
            stt_mean, stt_lower, stt_upper = bootstrap_ci(shd_data['stt_ratio'].values)

            stats.append({
                'Center': center,
                'Model': model_name,
                'Task': 'SHD',
                'QRS_ratio_mean': qrs_mean,
                'QRS_ratio_CI_lower': qrs_lower,
                'QRS_ratio_CI_upper': qrs_upper,
                'STT_ratio_mean': stt_mean,
                'STT_ratio_CI_lower': stt_lower,
                'STT_ratio_CI_upper': stt_upper,
                'N_samples': len(shd_data)
            })

        # VA task (samples with valid VA labels)
        va_data = center_model_data[center_model_data['va_mask_valid']]
        if len(va_data) > 0:
            qrs_mean, qrs_lower, qrs_upper = bootstrap_ci(va_data['qrs_ratio'].values)
            stt_mean, stt_lower, stt_upper = bootstrap_ci(va_data['stt_ratio'].values)

            stats.append({
                'Center': center,
                'Model': model_name,
                'Task': 'VA',
                'QRS_ratio_mean': qrs_mean,
                'QRS_ratio_CI_lower': qrs_lower,
                'QRS_ratio_CI_upper': qrs_upper,
                'STT_ratio_mean': stt_mean,
                'STT_ratio_CI_lower': stt_lower,
                'STT_ratio_CI_upper': stt_upper,
                'N_samples': len(va_data)
            })

stats_df = pd.DataFrame(stats)

# Save Tab7
stats_df.to_csv(STAGE6_TABLES / 'Tab7_Attention_Ratio_by_Center_for_paper.csv', index=False)
log_progress(f"✅ Saved Tab7: {len(stats_df)} rows")


# ============================================================================
# GENERATE FIG6_B
# ============================================================================

log_progress("\n" + "=" * 100)
log_progress("GENERATING FIG6_B: QRS/ST-T ATTENTION RATIO COMPARISON")
log_progress("=" * 100)

# Colors
color_pooled = '#2E86AB'
color_dann = '#A23B72'

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# Plot QRS ratios
for task_idx, task in enumerate(['SHD', 'VA']):
    ax = axes[0, task_idx]

    # Get data for this task
    task_data = stats_df[stats_df['Task'] == task]

    # Prepare data for plotting
    x = np.arange(len(centers))
    width = 0.35

    pooled_data = task_data[task_data['Model'] == 'Pooled ERM'].sort_values('Center')
    dann_data = task_data[task_data['Model'] == 'DANN'].sort_values('Center')

    # Plot bars
    bars1 = ax.bar(x - width/2, pooled_data['QRS_ratio_mean'].values, width,
                   label='Pooled ERM', color=color_pooled, alpha=0.85)
    bars2 = ax.bar(x + width/2, dann_data['QRS_ratio_mean'].values, width,
                   label='DANN', color=color_dann, alpha=0.85)

    # Error bars
    ax.errorbar(x - width/2, pooled_data['QRS_ratio_mean'].values,
               yerr=[pooled_data['QRS_ratio_mean'].values - pooled_data['QRS_ratio_CI_lower'].values,
                     pooled_data['QRS_ratio_CI_upper'].values - pooled_data['QRS_ratio_mean'].values],
               fmt='none', color='black', capsize=3, linewidth=1)

    ax.errorbar(x + width/2, dann_data['QRS_ratio_mean'].values,
               yerr=[dann_data['QRS_ratio_mean'].values - dann_data['QRS_ratio_CI_lower'].values,
                     dann_data['QRS_ratio_CI_upper'].values - dann_data['QRS_ratio_mean'].values],
               fmt='none', color='black', capsize=3, linewidth=1)

    ax.set_ylabel('QRS Attention Ratio', fontweight='bold')
    ax.set_title(f'QRS Attention - {task} Task', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(centers, rotation=0)
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.2, axis='y')

    if task_idx == 1:
        ax.legend(loc='upper right', frameon=False)

# Plot ST-T ratios
for task_idx, task in enumerate(['SHD', 'VA']):
    ax = axes[1, task_idx]

    # Get data for this task
    task_data = stats_df[stats_df['Task'] == task]

    # Prepare data for plotting
    x = np.arange(len(centers))
    width = 0.35

    pooled_data = task_data[task_data['Model'] == 'Pooled ERM'].sort_values('Center')
    dann_data = task_data[task_data['Model'] == 'DANN'].sort_values('Center')

    # Plot bars
    bars1 = ax.bar(x - width/2, pooled_data['STT_ratio_mean'].values, width,
                   label='Pooled ERM', color=color_pooled, alpha=0.85)
    bars2 = ax.bar(x + width/2, dann_data['STT_ratio_mean'].values, width,
                   label='DANN', color=color_dann, alpha=0.85)

    # Error bars
    ax.errorbar(x - width/2, pooled_data['STT_ratio_mean'].values,
               yerr=[pooled_data['STT_ratio_mean'].values - pooled_data['STT_ratio_CI_lower'].values,
                     pooled_data['STT_ratio_CI_upper'].values - pooled_data['STT_ratio_mean'].values],
               fmt='none', color='black', capsize=3, linewidth=1)

    ax.errorbar(x + width/2, dann_data['STT_ratio_mean'].values,
               yerr=[dann_data['STT_ratio_mean'].values - dann_data['STT_ratio_CI_lower'].values,
                     dann_data['STT_ratio_CI_upper'].values - dann_data['STT_ratio_mean'].values],
               fmt='none', color='black', capsize=3, linewidth=1)

    ax.set_ylabel('ST-T Attention Ratio', fontweight='bold')
    ax.set_title(f'ST-T Attention - {task} Task', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(centers, rotation=0)
    ax.set_ylim([0, 1])
    ax.set_xlabel('Center', fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')

plt.tight_layout()

fig.savefig(STAGE6_FIGURES / 'Fig6_B_AttentionRatios_for_paper.png',
           dpi=300, bbox_inches='tight')
fig.savefig(STAGE6_FIGURES / 'Fig6_B_AttentionRatios_for_paper.pdf',
           bbox_inches='tight')
plt.close()

log_progress("✅ Saved: Fig6_B_AttentionRatios_for_paper.png/pdf")

log_progress("\n" + "=" * 100)
log_progress("PART 2 COMPLETE")
log_progress("=" * 100)
log_progress(f"Total samples processed: {len(results_df) // 2}")  # Divide by 2 (two models)
log_progress(f"Generated: Fig6_B and Tab7")
