"""
Stage 6 (Part 3): Generate Fig6_C + Tab8 - Inter-Domain Saliency Similarity (IDSS)

This script:
1. Loads attention maps for all test samples
2. Groups by label and center
3. Computes pairwise cosine similarity across centers
4. Generates Fig6_C: 1×2 IDSS heatmaps (Pooled ERM vs DANN)
5. Generates Tab8: Full similarity matrix (supplementary)
"""

import torch
import torch.nn as nn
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
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

print("=" * 100)
print("STAGE 6 (PART 3): INTER-DOMAIN SALIENCY SIMILARITY (IDSS)")
print("=" * 100)
print()

# Progress file
progress_file = STAGE6_OTHERS / "progress_part3.txt"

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
# EXTRACT ATTENTION MAPS FOR POSITIVE PREDICTIONS
# ============================================================================

log_progress("\n" + "=" * 100)
log_progress("EXTRACTING ATTENTION MAPS FOR POSITIVE PREDICTIONS")
log_progress("=" * 100)

# We'll focus on SHD labels for IDSS analysis
# SHD labels: [MI, LVH, BBB, CD, STTC]
shd_label_names = ['MI', 'LVH', 'BBB', 'CD', 'STTC']

# Load metadata
metadata_path = STAGE1_DIR / "tables" / "Stage1_all_records_metadata.csv"
metadata_df = pd.read_csv(metadata_path)

centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Storage: {model_name: {center: {label_idx: [attention_maps]}}}
attention_store = {
    'Pooled ERM': {center: {i: [] for i in range(5)} for center in centers},
    'DANN': {center: {i: [] for i in range(5)} for center in centers}
}

# Maximum samples per center/label (for computational efficiency)
MAX_SAMPLES_PER_LABEL = 300

for center in centers:
    log_progress(f"\nProcessing center: {center}")

    # Create test dataset
    test_dataset = ECGDataset(metadata_df, split='test', dataset_filter=[center])
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                             num_workers=4, pin_memory=True)

    # Track samples per label
    label_counts = {model_name: {i: 0 for i in range(5)} for model_name in models.keys()}

    for batch_idx, batch in enumerate(tqdm(test_loader, desc=f"  {center}")):
        x = batch['signal']  # (batch, 12, 2500)
        labels = batch['labels']

        # For each sample in batch
        for i in range(len(x)):
            ecg_signal = x[i].numpy()  # (12, 2500)

            # Get SHD labels
            shd_label = labels['shd'][i].numpy()
            shd_mask = labels['shd_mask'][i].numpy()

            # Process with both models
            for model_name, model in models.items():
                # Get predictions
                with torch.no_grad():
                    x_tensor = torch.from_numpy(ecg_signal).float().unsqueeze(0).to(device)
                    outputs = model(x_tensor, return_attention=False)
                    shd_pred = torch.sigmoid(outputs['shd']).cpu().numpy()[0]

                # For each SHD label
                for label_idx in range(5):
                    # Check if we've collected enough samples
                    if label_counts[model_name][label_idx] >= MAX_SAMPLES_PER_LABEL:
                        continue

                    # Check if ground truth is positive and prediction is confident
                    if (shd_mask[label_idx] == 1 and
                        shd_label[label_idx] == 1 and
                        shd_pred[label_idx] > 0.5):

                        # Extract attention map
                        attention_map = extract_attention_map(model, ecg_signal, device)

                        # Store
                        attention_store[model_name][center][label_idx].append(attention_map)
                        label_counts[model_name][label_idx] += 1

    # Log collection statistics
    for model_name in models.keys():
        counts_str = ', '.join([f"{shd_label_names[i]}={label_counts[model_name][i]}"
                               for i in range(5)])
        log_progress(f"  {model_name} - {counts_str}")

log_progress("\n✅ Attention map extraction complete")


# ============================================================================
# COMPUTE INTER-DOMAIN SALIENCY SIMILARITY (IDSS)
# ============================================================================

log_progress("\n" + "=" * 100)
log_progress("COMPUTING INTER-DOMAIN SALIENCY SIMILARITY")
log_progress("=" * 100)

def compute_idss(attention_maps_A, attention_maps_B):
    """
    Compute mean cosine similarity between two sets of attention maps

    Args:
        attention_maps_A: List of attention maps from center A
        attention_maps_B: List of attention maps from center B

    Returns:
        Mean cosine similarity
    """
    if len(attention_maps_A) == 0 or len(attention_maps_B) == 0:
        return np.nan

    # Convert to numpy arrays
    A = np.stack(attention_maps_A)  # (N_A, seq_len)
    B = np.stack(attention_maps_B)  # (N_B, seq_len)

    # Compute pairwise cosine similarity
    similarities = cosine_similarity(A, B)  # (N_A, N_B)

    # Return mean similarity
    return similarities.mean()


# Compute IDSS matrices for each model
idss_results = []

for model_name in ['Pooled ERM', 'DANN']:
    log_progress(f"\nComputing IDSS for {model_name}...")

    # Aggregate all positive predictions across all labels
    # (We'll compute overall cross-center similarity, not per-label)
    center_attention_maps = {}

    for center in centers:
        # Concatenate attention maps across all labels
        all_maps = []
        for label_idx in range(5):
            all_maps.extend(attention_store[model_name][center][label_idx])

        if len(all_maps) > 0:
            center_attention_maps[center] = all_maps
            log_progress(f"  {center}: {len(all_maps)} attention maps")

    # Compute pairwise IDSS
    for center_A in centers:
        for center_B in centers:
            if center_A not in center_attention_maps or center_B not in center_attention_maps:
                idss = np.nan
            else:
                idss = compute_idss(center_attention_maps[center_A],
                                   center_attention_maps[center_B])

            idss_results.append({
                'Model': model_name,
                'Center_A': center_A,
                'Center_B': center_B,
                'IDSS': idss,
                'N_pairs': (len(center_attention_maps.get(center_A, [])) *
                           len(center_attention_maps.get(center_B, [])))
            })

# Save Tab8
idss_df = pd.DataFrame(idss_results)
idss_df.to_csv(STAGE6_TABLES / 'Tab8_IDSS_by_Strategy_sup.csv', index=False)
log_progress(f"\n✅ Saved Tab8: {len(idss_df)} rows")


# ============================================================================
# GENERATE FIG6_C: IDSS HEATMAPS
# ============================================================================

log_progress("\n" + "=" * 100)
log_progress("GENERATING FIG6_C: IDSS HEATMAPS")
log_progress("=" * 100)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for model_idx, model_name in enumerate(['Pooled ERM', 'DANN']):
    ax = axes[model_idx]

    # Get IDSS matrix for this model
    model_data = idss_df[idss_df['Model'] == model_name]

    # Create 4×4 matrix
    idss_matrix = np.zeros((4, 4))
    for i, center_A in enumerate(centers):
        for j, center_B in enumerate(centers):
            row = model_data[(model_data['Center_A'] == center_A) &
                            (model_data['Center_B'] == center_B)]
            if len(row) > 0:
                idss_matrix[i, j] = row['IDSS'].values[0]
            else:
                idss_matrix[i, j] = np.nan

    # Plot heatmap
    im = ax.imshow(idss_matrix, cmap='RdYlBu_r', vmin=0.5, vmax=1.0, aspect='auto')

    # Add text annotations
    for i in range(4):
        for j in range(4):
            if not np.isnan(idss_matrix[i, j]):
                text = ax.text(j, i, f'{idss_matrix[i, j]:.3f}',
                             ha='center', va='center', color='black', fontsize=10)

    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(4))
    ax.set_xticklabels(centers, fontsize=10)
    ax.set_yticklabels(centers, fontsize=10)
    ax.set_xlabel('Center B', fontweight='bold', fontsize=11)
    ax.set_ylabel('Center A', fontweight='bold', fontsize=11)
    ax.set_title(f'{model_name}\nInter-Domain Saliency Similarity',
                fontweight='bold', fontsize=12)

    # Colorbar
    if model_idx == 1:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Cosine Similarity', fontsize=11)

plt.tight_layout()

fig.savefig(STAGE6_FIGURES / 'Fig6_C_IDSS_for_paper.png',
           dpi=300, bbox_inches='tight')
fig.savefig(STAGE6_FIGURES / 'Fig6_C_IDSS_for_paper.pdf',
           bbox_inches='tight')
plt.close()

log_progress("✅ Saved: Fig6_C_IDSS_for_paper.png/pdf")

log_progress("\n" + "=" * 100)
log_progress("PART 3 COMPLETE")
log_progress("=" * 100)
log_progress("Generated: Fig6_C and Tab8")
log_progress("\nAll Stage 6 analyses complete!")
