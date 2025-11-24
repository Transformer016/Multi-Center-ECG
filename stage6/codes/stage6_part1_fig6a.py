"""
Stage 6 (Part 1): Generate Fig6_A - Example Cases with Attention Heatmaps

This script:
1. Loads trained Transformer models (Pooled ERM and DANN)
2. Selects representative cases for MI, LVH, BBB, VA
3. Extracts attention maps from models
4. Detects R-peaks and segments QRS/ST-T regions
5. Visualizes ECG + attention heatmaps

Note: This is a simplified version that uses Stage 4 predictions to select cases,
rather than loading the full ECG dataset.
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

# Matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 8

print("=" * 100)
print("STAGE 6 (PART 1): EXAMPLE CASES WITH ATTENTION HEATMAPS")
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
        attn = attn.squeeze(0)  # (n_heads, seq_len, seq_len)
        attn_to = attn.mean(axis=1).mean(axis=0)  # (seq_len,)
        all_attentions.append(attn_to.cpu().numpy())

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

print("Loading trained Transformer models...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print()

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
print("✅ Pooled ERM model loaded")

# Load DANN
model_dann = TransformerWithAttention(**model_config)
checkpoint_dann = torch.load(CHECKPOINT_DIR / "Transformer_DANN_lambda0.05_best.pth",
                            map_location=device)
model_dann.load_state_dict(checkpoint_dann['model_state_dict'])
model_dann = model_dann.to(device)
model_dann.eval()
print("✅ DANN model loaded")
print()

models = {'Pooled ERM': model_pooled, 'DANN': model_dann}


# ============================================================================
# LOAD TEST DATA AND SELECT CASES
# ============================================================================

print("Loading test data to select representative cases...")
print()

# Load test data for each center
centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
representative_cases = {}

# Label indices: SHD=[MI, LVH, BBB, CD, STTC], VA=[VA_PRESENT, VT, VF, PVC]

def find_example_case(center, label_type, label_idx, label_name, max_search=50):
    """Find a representative case"""
    try:
        # Load metadata
        metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
        metadata_df = pd.read_csv(metadata_path)

        # Create test dataset for this center
        test_dataset = ECGDataset(metadata_df, split='test', dataset_filter=[center])
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False,
                                 num_workers=2, pin_memory=True)

        model = models['Pooled ERM']
        searched = 0

        for batch in test_loader:
            if searched >= max_search:
                break

            x = batch['signal'].to(device)  # Changed from 'ecg' to 'signal'
            labels = batch['labels']

            if label_type == 'shd':
                y_true = labels['shd']
                y_mask = labels['shd_mask']
            else:
                y_true = labels['va']
                y_mask = labels['va_mask']

            with torch.no_grad():
                outputs = model(x, return_attention=False)
                y_pred = torch.sigmoid(outputs[label_type]).cpu()

            for i in range(len(x)):
                if searched >= max_search:
                    break

                if y_mask[i, label_idx] == 1 and y_true[i, label_idx] == 1:
                    if y_pred[i, label_idx] > 0.7:
                        return {
                            'ecg': x[i].cpu().numpy(),
                            'label_type': label_type,
                            'label_idx': label_idx,
                            'confidence': y_pred[i, label_idx].item()
                        }

                searched += 1

    except Exception as e:
        print(f"  ⚠️  Error loading {center}: {e}")

    return None

# Search for each label - try multiple centers
search_config = [
    [('Chapman', 'shd', 0, 'MI'), ('PTBXL', 'shd', 0, 'MI'), ('Georgia', 'shd', 0, 'MI')],  # MI
    [('PTBXL', 'shd', 1, 'LVH'), ('Chapman', 'shd', 1, 'LVH')],  # LVH
    [('Georgia', 'shd', 2, 'BBB'), ('PTBXL', 'shd', 2, 'BBB')],  # BBB
    [('Zheng', 'va', 0, 'VA'), ('PTBXL', 'va', 0, 'VA'), ('Georgia', 'va', 0, 'VA')]  # VA
]

for center_options in search_config:
    found = False
    for center, label_type, label_idx, label_name in center_options:
        if found:
            break

        print(f"Searching for {label_name} case in {center}...")
        case = find_example_case(center, label_type, label_idx, label_name, max_search=100)

        if case is not None:
            representative_cases[label_name] = {'case': case, 'center': center}
            print(f"  ✅ Found {label_name} (conf={case['confidence']:.3f})")
            found = True
        else:
            print(f"  ⚠️  No {label_name} case found in {center}")

print()
print(f"Selected {len(representative_cases)} representative cases")
print()

# ============================================================================
# GENERATE FIG6_A
# ============================================================================

if len(representative_cases) > 0:
    print("=" * 100)
    print("GENERATING FIG6_A: EXAMPLE CASES WITH ATTENTION HEATMAPS")
    print("=" * 100)
    print()

    label_names = ['MI', 'LVH', 'BBB', 'VA']
    fig, axes = plt.subplots(len(label_names), 3, figsize=(12, 10))

    for row_idx, label_name in enumerate(label_names):
        if label_name not in representative_cases:
            continue

        case_data = representative_cases[label_name]
        ecg_signal = case_data['case']['ecg']
        center = case_data['center']

        print(f"Processing {label_name} from {center}...")

        # R-peak detection
        r_peaks = detect_r_peaks_lead2(ecg_signal)
        qrs_mask, stt_mask = segment_qrs_stt(2500, r_peaks)

        # Plot original ECG
        ax = axes[row_idx, 0]
        time = np.arange(2500) / 250
        ax.plot(time, ecg_signal[1, :], 'k-', linewidth=0.8, alpha=0.7)

        if len(r_peaks) > 0:
            ax.plot(time[r_peaks], ecg_signal[1, r_peaks], 'r^', markersize=5)

        ax.set_ylabel(f'{label_name}\n(Lead II)', fontweight='bold')
        ax.set_xlim([0, 10])
        ax.grid(True, alpha=0.2)

        if row_idx == 0:
            ax.set_title('Original ECG', fontweight='bold')

        if row_idx == len(label_names) - 1:
            ax.set_xlabel('Time (s)')

        # Extract attention for both models
        for col_idx, model_name in enumerate(['Pooled ERM', 'DANN']):
            ax = axes[row_idx, col_idx + 1]
            model = models[model_name]

            attention_map = extract_attention_map(model, ecg_signal, device)
            signal_attention = map_attention_to_signal(attention_map)

            qrs_ratio, stt_ratio = compute_qrs_stt_ratio(signal_attention, qrs_mask, stt_mask)

            # Plot with attention overlay
            ax.plot(time, ecg_signal[1, :], 'k-', linewidth=0.8, alpha=0.5)

            im = ax.imshow(signal_attention[np.newaxis, :],
                          extent=[0, 10, ecg_signal[1, :].min(), ecg_signal[1, :].max()],
                          aspect='auto', cmap='Reds', alpha=0.6, vmin=0, vmax=1)

            # Highlight QRS
            for r_peak in r_peaks:
                qrs_start = max(0, r_peak - 10)
                qrs_end = min(2500, r_peak + 20)
                ax.axvspan(qrs_start/250, qrs_end/250, color='green', alpha=0.15)

            ax.set_xlim([0, 10])
            ax.grid(True, alpha=0.2)

            ax.text(0.02, 0.95, f'QRS: {qrs_ratio:.2f}\nST-T: {stt_ratio:.2f}',
                   transform=ax.transAxes, fontsize=8, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            if row_idx == 0:
                ax.set_title(f'{model_name}\nAttention', fontweight='bold')

            if row_idx == len(label_names) - 1:
                ax.set_xlabel('Time (s)')

            ax.set_yticklabels([])

    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Attention weight', fontsize=10)

    plt.tight_layout(rect=[0, 0, 0.90, 1])

    fig.savefig(STAGE6_FIGURES / 'Fig6_A_Example_Cases_for_paper.png',
               dpi=300, bbox_inches='tight')
    fig.savefig(STAGE6_FIGURES / 'Fig6_A_Example_Cases_for_paper.pdf',
               bbox_inches='tight')
    plt.close()

    print()
    print("✅ Saved: Fig6_A_Example_Cases_for_paper.png/pdf")
    print()

print("=" * 100)
print("FIG6_A GENERATION COMPLETE")
print("=" * 100)
