"""
Stage 3: Multi-Task ECG Transformer Model

Implements a Transformer-based model for multi-task ECG classification:
- Shared Transformer encoder
- Separate heads for SHD, VA, and Rhythm tasks
- Support for domain adaptation (AdaBN, DANN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional


class PatchEmbedding(nn.Module):
    """
    Convert 12-lead ECG signal into patches using 1D convolution

    Input: (batch, 12 leads, 2500 samples)
    Output: (batch, seq_len, d_model)
    """

    def __init__(self, n_leads=12, input_length=2500, patch_size=50,
                 stride=25, d_model=256):
        super().__init__()

        self.n_leads = n_leads
        self.patch_size = patch_size
        self.stride = stride
        self.d_model = d_model

        # Calculate sequence length
        self.seq_len = (input_length - patch_size) // stride + 1

        # 1D convolution for each lead separately, then concatenate
        self.conv = nn.Conv1d(n_leads, d_model, kernel_size=patch_size,
                             stride=stride)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        """
        Args:
            x: (batch, n_leads, input_length)

        Returns:
            (batch, seq_len, d_model)
        """
        # x: (batch, 12, 2500)
        x = self.conv(x)  # (batch, d_model, seq_len)
        x = x.transpose(1, 2)  # (batch, seq_len, d_model)
        x = self.norm(x)
        return x


class LeadEmbedding(nn.Module):
    """Learnable embedding for each of the 12 leads"""

    def __init__(self, n_leads=12, d_model=256):
        super().__init__()
        self.embedding = nn.Embedding(n_leads, d_model)

    def forward(self, batch_size, seq_len, device):
        """
        Returns lead embeddings to be added to patch embeddings

        Returns:
            (batch, seq_len, d_model) - same embedding repeated for all time steps
        """
        # For simplicity, we'll add a learnable lead-specific bias
        # In practice, you might want more sophisticated lead encoding
        return torch.zeros(batch_size, seq_len, self.embedding.embedding_dim, device=device)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding"""

    def __init__(self, d_model, max_len=200):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                            (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            (batch, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerEncoderBlock(nn.Module):
    """Single Transformer encoder block"""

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

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            (batch, seq_len, d_model)
        """
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout1(attn_out))

        # Feed-forward
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)

        return x


class MultiTaskHead(nn.Module):
    """Multi-task classification head"""

    def __init__(self, d_model=256, n_shd=5, n_va=4, n_rhythm=5, dropout=0.2):
        super().__init__()

        # SHD head (multi-label: MI, LVH, BBB, CD, STTC)
        self.shd_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_shd)
        )

        # VA head (multi-label: PRESENT, VT, VF, PVC)
        self.va_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_va)
        )

        # Rhythm head (multi-label: AF, AFL, SINUS, BRADY, TACHY)
        self.rhythm_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_rhythm)
        )

    def forward(self, x):
        """
        Args:
            x: (batch, d_model) - global representation

        Returns:
            dict with 'shd', 'va', 'rhythm' logits
        """
        return {
            'shd': self.shd_head(x),
            'va': self.va_head(x),
            'rhythm': self.rhythm_head(x)
        }


class MultiTaskECGTransformer(nn.Module):
    """
    Multi-Task ECG Transformer

    Architecture:
    - Patch embedding (Conv1D)
    - Positional encoding
    - Transformer encoder (N layers)
    - Global pooling (mean over sequence)
    - Multi-task heads (SHD, VA, Rhythm)
    """

    def __init__(self,
                 n_leads=12,
                 input_length=2500,
                 patch_size=50,
                 stride=25,
                 d_model=256,
                 n_heads=8,
                 n_layers=6,
                 d_ff=1024,
                 dropout=0.1,
                 n_shd=5,
                 n_va=4,
                 n_rhythm=5):
        """
        Args:
            n_leads: Number of ECG leads (12)
            input_length: Signal length at 250 Hz (2500 for 10s)
            patch_size: Patch size for convolution
            stride: Stride for convolution
            d_model: Transformer hidden dimension
            n_heads: Number of attention heads
            n_layers: Number of Transformer layers
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            n_shd: Number of SHD labels (5)
            n_va: Number of VA labels (4)
            n_rhythm: Number of rhythm labels (5)
        """
        super().__init__()

        self.n_leads = n_leads
        self.input_length = input_length
        self.d_model = d_model

        # Patch embedding
        self.patch_embed = PatchEmbedding(n_leads, input_length, patch_size,
                                         stride, d_model)

        # Positional encoding
        self.pos_encode = PositionalEncoding(d_model, max_len=200)

        # Transformer encoder
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Global pooling
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Multi-task heads
        self.heads = MultiTaskHead(d_model, n_shd, n_va, n_rhythm, dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x, return_features=False):
        """
        Args:
            x: (batch, n_leads, input_length)
            return_features: If True, also return intermediate features

        Returns:
            dict with 'shd', 'va', 'rhythm' logits
            optionally 'features' if return_features=True
        """
        # Patch embedding
        x = self.patch_embed(x)  # (batch, seq_len, d_model)

        # Positional encoding
        x = self.pos_encode(x)

        # Transformer encoder
        for layer in self.encoder_layers:
            x = layer(x)

        # Global pooling
        x = x.transpose(1, 2)  # (batch, d_model, seq_len)
        x = self.pool(x)  # (batch, d_model, 1)
        x = x.squeeze(-1)  # (batch, d_model)

        # Multi-task heads
        outputs = self.heads(x)

        if return_features:
            outputs['features'] = x

        return outputs


class DomainClassifier(nn.Module):
    """Domain classifier for DANN (Domain-Adversarial Neural Network)"""

    def __init__(self, d_model=256, n_domains=4, dropout=0.2):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_domains)
        )

    def forward(self, x):
        """
        Args:
            x: (batch, d_model) - features from encoder

        Returns:
            (batch, n_domains) - domain logits
        """
        return self.classifier(x)


class GradientReversalLayer(torch.autograd.Function):
    """Gradient Reversal Layer for DANN"""

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


def gradient_reversal(x, lambda_=1.0):
    """Apply gradient reversal"""
    return GradientReversalLayer.apply(x, lambda_)


def test_transformer():
    """Test the Transformer model"""
    print("="*70)
    print("TESTING MULTI-TASK ECG TRANSFORMER")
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

    print(f"\nModel created")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 12, 2500)

    print(f"\nInput shape: {x.shape}")

    outputs = model(x, return_features=True)

    print(f"\nOutput shapes:")
    print(f"  SHD logits: {outputs['shd'].shape}")
    print(f"  VA logits: {outputs['va'].shape}")
    print(f"  Rhythm logits: {outputs['rhythm'].shape}")
    print(f"  Features: {outputs['features'].shape}")

    # Test domain classifier
    print("\n" + "-"*70)
    print("Testing Domain Classifier...")
    domain_classifier = DomainClassifier(d_model=256, n_domains=4)

    features = outputs['features']
    domain_logits = domain_classifier(features)
    print(f"Domain logits shape: {domain_logits.shape}")

    # Test gradient reversal
    print("\n" + "-"*70)
    print("Testing Gradient Reversal...")
    reversed_features = gradient_reversal(features, lambda_=0.5)
    print(f"Reversed features shape: {reversed_features.shape}")

    print("\n" + "="*70)
    print("TRANSFORMER TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    test_transformer()
