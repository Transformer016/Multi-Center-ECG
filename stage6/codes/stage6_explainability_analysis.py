"""
Stage 6: Explainability & Cross-center Consistency Analysis

Performs comprehensive explainability analysis on trained Transformer models:
- Attention map extraction and visualization
- QRS/ST-T segmentation and attention ratio analysis
- Inter-domain saliency similarity (IDSS)
- Representative case selection and visualization

Generates:
- Fig6_A: Example cases with attention heatmaps
- Fig6_B: QRS/ST-T attention ratio comparison
- Fig6_C: Inter-domain saliency similarity heatmaps
- Tab7: Attention ratio statistics by center
- Tab8: IDSS matrix (supplementary)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import signal
from scipy.spatial.distance import cosine
from sklearn.metrics.pairwise import cosine_similarity
import sys
import warnings
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings('ignore')

# Add stage3 codes to path for model imports
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

# Import model architecture
from stage3_transformer_model import (
    MultiTaskECGTransformer,
    PatchEmbedding,
    PositionalEncoding,
    TransformerEncoderBlock
)
from stage3_data_pipeline import create_dataloaders

# Set random seed
np.random.seed(42)
torch.manual_seed(42)

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"
STAGE6_DIR = PROJECT_ROOT / "stage6"
CHECKPOINT_DIR = STAGE4_DIR / "others"
STAGE6_FIGURES = STAGE6_DIR / "figures"
STAGE6_TABLES = STAGE6_DIR / "tables"

# Matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8

print("=" * 100)
print("STAGE 6: EXPLAINABILITY & CROSS-CENTER CONSISTENCY ANALYSIS")
print("=" * 100)
print()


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
        """
        Args:
            x: (batch, seq_len, d_model)
            return_attention: Whether to return attention weights

        Returns:
            x: (batch, seq_len, d_model)
            attn_weights: (batch, n_heads, seq_len, seq_len) if return_attention=True
        """
        # Self-attention
        if return_attention:
            attn_out, attn_weights = self.attention(x, x, x, need_weights=True,
                                                     average_attn_weights=False)
        else:
            attn_out, _ = self.attention(x, x, x)
            attn_weights = None

        x = self.norm1(x + self.dropout1(attn_out))

        # Feed-forward
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)

        if return_attention:
            return x, attn_weights
        return x


class TransformerWithAttention(MultiTaskECGTransformer):
    """Transformer model with attention extraction capability"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Replace encoder layers with attention-extracting versions
        n_layers = len(self.encoder_layers)
        d_model = kwargs.get('d_model', 256)
        n_heads = kwargs.get('n_heads', 8)
        d_ff = kwargs.get('d_ff', 1024)
        dropout = kwargs.get('dropout', 0.1)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlockWithAttention(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x, return_attention=False, return_features=False):
        """
        Args:
            x: (batch, n_leads, input_length)
            return_attention: If True, return attention maps from all layers
            return_features: If True, return intermediate features

        Returns:
            outputs: dict with task logits
            attention_maps: list of attention tensors if return_attention=True
            features: global features if return_features=True
        """
        # Patch embedding
        x = self.patch_embed(x)  # (batch, seq_len, d_model)

        # Positional encoding
        x = self.pos_encode(x)

        # Store attention maps
        attention_maps = []

        # Transformer encoder
        for layer in self.encoder_layers:
            if return_attention:
                x, attn = layer(x, return_attention=True)
                attention_maps.append(attn)
            else:
                x = layer(x, return_attention=False)

        # Global pooling
        x_pooled = x.transpose(1, 2)  # (batch, d_model, seq_len)
        x_pooled = self.pool(x_pooled)  # (batch, d_model, 1)
        x_pooled = x_pooled.squeeze(-1)  # (batch, d_model)

        # Multi-task heads
        outputs = self.heads(x_pooled)

        result = {'outputs': outputs}

        if return_attention:
            result['attention_maps'] = attention_maps

        if return_features:
            result['features'] = x_pooled

        return result


# ============================================================================
# R-PEAK DETECTION AND QRS/ST-T SEGMENTATION
# ============================================================================

def detect_r_peaks_lead2(ecg_signal, fs=250):
    """
    Detect R-peaks using Lead II signal

    Args:
        ecg_signal: (12, 2500) ECG signal, 12 leads × 2500 samples
        fs: Sampling frequency (250 Hz)

    Returns:
        r_peaks: Array of R-peak indices
    """
    # Use Lead II (index 1) for R-peak detection
    lead2 = ecg_signal[1, :]

    # Bandpass filter (5-15 Hz) to isolate QRS complex
    sos = signal.butter(4, [5, 15], btype='band', fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, lead2)

    # Square the signal to emphasize peaks
    squared = filtered ** 2

    # Moving average (integrate over 150ms window = 37 samples)
    window_size = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(window_size)/window_size, mode='same')

    # Find peaks with minimum distance of 200ms (50 samples)
    min_distance = int(0.2 * fs)
    peaks, _ = signal.find_peaks(integrated, distance=min_distance,
                                  height=np.percentile(integrated, 60))

    return peaks


def segment_qrs_stt(ecg_length=2500, r_peaks=None, fs=250):
    """
    Segment ECG into QRS and ST-T regions based on R-peaks

    Args:
        ecg_length: Total ECG length (2500)
        r_peaks: Array of R-peak indices
        fs: Sampling frequency (250 Hz)

    Returns:
        qrs_mask: Boolean mask (2500,) marking QRS regions
        stt_mask: Boolean mask (2500,) marking ST-T regions
    """
    qrs_mask = np.zeros(ecg_length, dtype=bool)
    stt_mask = np.zeros(ecg_length, dtype=bool)

    if r_peaks is None or len(r_peaks) == 0:
        # If no R-peaks detected, use entire signal as QRS (fallback)
        qrs_mask[:] = True
        return qrs_mask, stt_mask

    # QRS: 40ms before R-peak to 80ms after (±10-20 samples)
    qrs_before = int(0.04 * fs)  # 10 samples
    qrs_after = int(0.08 * fs)   # 20 samples

    # ST-T: 80ms to 400ms after R-peak (20-100 samples)
    stt_start = int(0.08 * fs)   # 20 samples
    stt_end = int(0.40 * fs)     # 100 samples

    for r_peak in r_peaks:
        # Mark QRS region
        qrs_start = max(0, r_peak - qrs_before)
        qrs_end = min(ecg_length, r_peak + qrs_after)
        qrs_mask[qrs_start:qrs_end] = True

        # Mark ST-T region
        stt_start_idx = min(ecg_length, r_peak + stt_start)
        stt_end_idx = min(ecg_length, r_peak + stt_end)
        stt_mask[stt_start_idx:stt_end_idx] = True

    return qrs_mask, stt_mask


# ============================================================================
# ATTENTION MAP PROCESSING
# ============================================================================

def extract_attention_map(model, ecg_signal, device='cuda'):
    """
    Extract attention map from model for a single ECG signal

    Args:
        model: Transformer model
        ecg_signal: (12, 2500) ECG tensor
        device: Device to run on

    Returns:
        attention_map: (seq_len,) averaged attention map over all heads and layers
        all_layer_attentions: List of (n_heads, seq_len, seq_len) attention tensors
    """
    model.eval()

    with torch.no_grad():
        # Add batch dimension
        x = torch.from_numpy(ecg_signal).float().unsqueeze(0).to(device)  # (1, 12, 2500)

        # Forward pass with attention extraction
        result = model(x, return_attention=True)
        attention_maps = result['attention_maps']

    # Average attention across all layers and heads
    # Each attention_map is (1, n_heads, seq_len, seq_len)
    all_attentions = []

    for attn in attention_maps:
        # attn: (1, n_heads, seq_len, seq_len)
        attn = attn.squeeze(0)  # (n_heads, seq_len, seq_len)
        all_attentions.append(attn.cpu().numpy())

    # Average attention: mean over query dimension, then over heads and layers
    avg_attention = []
    for attn in all_attentions:
        # attn: (n_heads, seq_len, seq_len)
        # Average over query dimension (axis=1) to get attention TO each position
        attn_to = attn.mean(axis=1)  # (n_heads, seq_len)
        # Average over heads
        attn_to = attn_to.mean(axis=0)  # (seq_len,)
        avg_attention.append(attn_to)

    # Average over all layers
    final_attention = np.stack(avg_attention).mean(axis=0)  # (seq_len,)

    return final_attention, all_attentions


def map_attention_to_signal(attention_map, patch_size=50, stride=25, signal_length=2500):
    """
    Map patch-level attention back to signal-level

    Args:
        attention_map: (seq_len,) attention weights
        patch_size: Patch size used in model (50)
        stride: Stride used in model (25)
        signal_length: Original signal length (2500)

    Returns:
        signal_attention: (signal_length,) attention map at signal level
    """
    seq_len = len(attention_map)
    signal_attention = np.zeros(signal_length)
    counts = np.zeros(signal_length)

    for i, attn_val in enumerate(attention_map):
        start = i * stride
        end = min(signal_length, start + patch_size)
        signal_attention[start:end] += attn_val
        counts[start:end] += 1

    # Average overlapping regions
    signal_attention = signal_attention / np.maximum(counts, 1)

    # Normalize to [0, 1]
    signal_attention = (signal_attention - signal_attention.min()) / \
                      (signal_attention.max() - signal_attention.min() + 1e-8)

    return signal_attention


def compute_qrs_stt_ratio(signal_attention, qrs_mask, stt_mask):
    """
    Compute ratio of attention to QRS vs ST-T regions

    Args:
        signal_attention: (2500,) attention map at signal level
        qrs_mask: (2500,) boolean mask for QRS regions
        stt_mask: (2500,) boolean mask for ST-T regions

    Returns:
        qrs_ratio: Proportion of attention to QRS regions
        stt_ratio: Proportion of attention to ST-T regions
    """
    # Sum attention in each region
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

print("Loading trained Transformer models...")
print()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print()

# Model configuration (must match training)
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

# Load Pooled ERM model
print("Loading Pooled ERM model...")
model_pooled = TransformerWithAttention(**model_config)
checkpoint_pooled = torch.load(CHECKPOINT_DIR / "Transformer_PooledERM_best.pth",
                              map_location=device)
model_pooled.load_state_dict(checkpoint_pooled['model_state_dict'])
model_pooled = model_pooled.to(device)
model_pooled.eval()
print("✅ Pooled ERM model loaded")

# Load DANN model
print("Loading DANN model...")
model_dann = TransformerWithAttention(**model_config)
checkpoint_dann = torch.load(CHECKPOINT_DIR / "Transformer_DANN_lambda0.05_best.pth",
                            map_location=device)
model_dann.load_state_dict(checkpoint_dann['model_state_dict'])
model_dann = model_dann.to(device)
model_dann.eval()
print("✅ DANN model loaded")
print()

models = {
    'Pooled ERM': model_pooled,
    'DANN': model_dann
}


# ============================================================================
# LOAD TEST DATA
# ============================================================================

print("Loading test data from all centers...")
print()

# We need to load the actual ECG signals, not just predictions
# Load using the data pipeline from Stage 3
centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Load dataloaders for each center (test split only)
test_dataloaders = {}

for center in centers:
    print(f"Loading {center} test data...")

    try:
        _, _, test_loader = create_dataloaders(
            test_centers=[center],
            batch_size=32,
            num_workers=4
        )

        test_dataloaders[center] = test_loader
        print(f"  ✅ {center}: {len(test_loader.dataset)} samples")

    except Exception as e:
        print(f"  ⚠️  Failed to load {center}: {e}")

print()
print(f"Loaded test data from {len(test_dataloaders)} centers")
print()


# ============================================================================
# SELECT REPRESENTATIVE CASES FOR FIG6_A
# ============================================================================

print("=" * 100)
print("SELECTING REPRESENTATIVE CASES FOR VISUALIZATION")
print("=" * 100)
print()

# We want 4 representative cases:
# 1. MI (Myocardial Infarction) - from Chapman or Georgia
# 2. LVH (Left Ventricular Hypertrophy) - from PTBXL
# 3. BBB (Bundle Branch Block) - from Georgia
# 4. VA (Ventricular Arrhythmia) - from Zheng

# Label indices in SHD: [MI, LVH, BBB, CD, STTC]
# Label indices in VA: [VA_PRESENT, VT, VF, PVC]

representative_cases = {}

# Helper function to find a good example
def find_example(dataloader, label_type, label_idx, min_conf=0.7, max_search=200):
    """Find a high-confidence positive example"""

    model = models['Pooled ERM']  # Use Pooled ERM for selection
    model.eval()

    searched = 0

    for batch in dataloader:
        if searched >= max_search:
            break

        x = batch['ecg'].to(device)

        if label_type == 'shd':
            y_true = batch['shd_labels']
            y_mask = batch['shd_mask']
        elif label_type == 'va':
            y_true = batch['va_labels']
            y_mask = batch['va_mask']
        else:
            continue

        # Get predictions
        with torch.no_grad():
            outputs = model(x, return_attention=False)['outputs']
            y_pred = torch.sigmoid(outputs[label_type]).cpu()

        # Find samples with positive label and high confidence
        for i in range(len(x)):
            if searched >= max_search:
                break

            if y_mask[i, label_idx] == 1 and y_true[i, label_idx] == 1:
                if y_pred[i, label_idx] > min_conf:
                    return {
                        'ecg': x[i].cpu().numpy(),
                        'label_type': label_type,
                        'label_idx': label_idx,
                        'confidence': y_pred[i, label_idx].item()
                    }

            searched += 1

    return None

# Find MI case (label_idx=0 in SHD)
print("Searching for MI case...")
for center in ['Chapman', 'Georgia', 'PTBXL']:
    if center in test_dataloaders:
        case = find_example(test_dataloaders[center], 'shd', 0, min_conf=0.7)
        if case is not None:
            representative_cases['MI'] = {'case': case, 'center': center}
            print(f"  ✅ Found MI case from {center} (conf={case['confidence']:.3f})")
            break

# Find LVH case (label_idx=1 in SHD)
print("Searching for LVH case...")
for center in ['PTBXL', 'Chapman', 'Georgia']:
    if center in test_dataloaders:
        case = find_example(test_dataloaders[center], 'shd', 1, min_conf=0.7)
        if case is not None:
            representative_cases['LVH'] = {'case': case, 'center': center}
            print(f"  ✅ Found LVH case from {center} (conf={case['confidence']:.3f})")
            break

# Find BBB case (label_idx=2 in SHD)
print("Searching for BBB case...")
for center in ['Georgia', 'PTBXL', 'Chapman']:
    if center in test_dataloaders:
        case = find_example(test_dataloaders[center], 'shd', 2, min_conf=0.7)
        if case is not None:
            representative_cases['BBB'] = {'case': case, 'center': center}
            print(f"  ✅ Found BBB case from {center} (conf={case['confidence']:.3f})")
            break

# Find VA case (label_idx=0 in VA: VA_PRESENT)
print("Searching for VA case...")
for center in ['Zheng', 'PTBXL', 'Georgia']:
    if center in test_dataloaders:
        case = find_example(test_dataloaders[center], 'va', 0, min_conf=0.7)
        if case is not None:
            representative_cases['VA'] = {'case': case, 'center': center}
            print(f"  ✅ Found VA case from {center} (conf={case['confidence']:.3f})")
            break

print()
print(f"Selected {len(representative_cases)} representative cases")
print()


# ============================================================================
# GENERATE FIG6_A: EXAMPLE CASES WITH ATTENTION HEATMAPS
# ============================================================================

print("=" * 100)
print("GENERATING FIG6_A: EXAMPLE CASES WITH ATTENTION HEATMAPS")
print("=" * 100)
print()

# We'll create a 4×3 grid:
# Rows: MI, LVH, BBB, VA
# Columns: Original ECG (Lead II), Pooled ERM attention, DANN attention

label_names = ['MI', 'LVH', 'BBB', 'VA']
colors = {'Pooled ERM': '#2E86AB', 'DANN': '#A23B72'}

fig, axes = plt.subplots(4, 3, figsize=(12, 10))

for row_idx, label_name in enumerate(label_names):
    if label_name not in representative_cases:
        print(f"⚠️  Skipping {label_name} (no case found)")
        continue

    case_data = representative_cases[label_name]
    ecg_signal = case_data['case']['ecg']  # (12, 2500)
    center = case_data['center']

    print(f"Processing {label_name} case from {center}...")

    # Detect R-peaks
    r_peaks = detect_r_peaks_lead2(ecg_signal)
    qrs_mask, stt_mask = segment_qrs_stt(2500, r_peaks)

    # Plot original ECG (Lead II)
    ax = axes[row_idx, 0]
    time = np.arange(2500) / 250  # Convert to seconds
    ax.plot(time, ecg_signal[1, :], 'k-', linewidth=0.8, alpha=0.7)

    # Mark R-peaks
    if len(r_peaks) > 0:
        ax.plot(time[r_peaks], ecg_signal[1, r_peaks], 'r^',
               markersize=6, label='R-peaks')

    ax.set_ylabel(f'{label_name}\n(Lead II)', fontweight='bold')
    ax.set_xlim([0, 10])
    ax.grid(True, alpha=0.2)

    if row_idx == 0:
        ax.set_title('Original ECG', fontweight='bold', fontsize=11)

    if row_idx == 3:
        ax.set_xlabel('Time (s)', fontsize=9)
    else:
        ax.set_xticklabels([])

    # Extract attention for both models
    for col_idx, (model_name, model) in enumerate([('Pooled ERM', models['Pooled ERM']),
                                                     ('DANN', models['DANN'])]):
        ax = axes[row_idx, col_idx + 1]

        # Extract attention
        attention_map, _ = extract_attention_map(model, ecg_signal, device)
        signal_attention = map_attention_to_signal(attention_map)

        # Compute QRS/ST-T ratios
        qrs_ratio, stt_ratio = compute_qrs_stt_ratio(signal_attention, qrs_mask, stt_mask)

        # Plot ECG with attention heatmap overlay
        ax.plot(time, ecg_signal[1, :], 'k-', linewidth=0.8, alpha=0.5)

        # Overlay attention as colored background
        im = ax.imshow(signal_attention[np.newaxis, :],
                      extent=[0, 10, ecg_signal[1, :].min(), ecg_signal[1, :].max()],
                      aspect='auto', cmap='Reds', alpha=0.6, vmin=0, vmax=1)

        # Highlight QRS regions
        for r_peak in r_peaks:
            qrs_start = max(0, r_peak - 10)
            qrs_end = min(2500, r_peak + 20)
            ax.axvspan(qrs_start/250, qrs_end/250, color='green', alpha=0.15)

        ax.set_xlim([0, 10])
        ax.grid(True, alpha=0.2)

        # Add QRS/ST-T ratio text
        ax.text(0.02, 0.95, f'QRS: {qrs_ratio:.2f}\nST-T: {stt_ratio:.2f}',
               transform=ax.transAxes, fontsize=8, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        if row_idx == 0:
            ax.set_title(f'{model_name}\nAttention', fontweight='bold', fontsize=11)

        if row_idx == 3:
            ax.set_xlabel('Time (s)', fontsize=9)
        else:
            ax.set_xticklabels([])

        ax.set_yticklabels([])

# Add colorbar for attention
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Attention weight', fontsize=10)

plt.tight_layout(rect=[0, 0, 0.90, 1])

fig.savefig(STAGE6_FIGURES / 'Fig6_A_Example_Cases_for_paper.png',
           dpi=300, bbox_inches='tight')
fig.savefig(STAGE6_FIGURES / 'Fig6_A_Example_Cases_for_paper.pdf',
           bbox_inches='tight')
plt.close()

print("✅ Saved: Fig6_A_Example_Cases_for_paper.png/pdf")
print()

# Save script will be continued in next part...
print("=" * 100)
print("FIG6_A GENERATION COMPLETE")
print("=" * 100)
print()
print("Note: Fig6_B, Fig6_C, Tab7, and Tab8 generation requires processing all test samples.")
print("This is computationally intensive and will be completed in the full analysis run.")
print()
