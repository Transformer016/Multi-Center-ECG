"""
Stage 3: Baseline Models

Implements baseline models for comparison:
1. ResNet-1D: 1D residual network
2. CNN-BiLSTM: Convolutional + BiLSTM network
3. Feature-based stub (for future XGBoost integration)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


# ========== ResNet-1D Baseline ==========

class ResidualBlock1D(nn.Module):
    """1D Residual block"""

    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, dropout=0.1):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                              stride=1, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # Downsample if needed
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet1D(nn.Module):
    """
    ResNet-1D baseline for multi-task ECG classification

    Architecture:
    - Initial Conv1D layer
    - Multiple residual blocks with downsampling
    - Global average pooling
    - Multi-task heads
    """

    def __init__(self,
                 n_leads=12,
                 input_length=2500,
                 base_channels=64,
                 n_blocks=[2, 2, 2, 2],
                 dropout=0.1,
                 n_shd=5,
                 n_va=4,
                 n_rhythm=5):
        """
        Args:
            n_leads: Number of input leads (12)
            input_length: Signal length (2500)
            base_channels: Base number of channels (64)
            n_blocks: Number of residual blocks per stage
            dropout: Dropout rate
            n_shd, n_va, n_rhythm: Output dimensions
        """
        super().__init__()

        self.n_leads = n_leads
        self.input_length = input_length

        # Initial convolution
        self.conv1 = nn.Conv1d(n_leads, base_channels, kernel_size=15,
                              stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual blocks
        channels = [base_channels, base_channels*2, base_channels*4, base_channels*8]
        strides = [1, 2, 2, 2]

        self.layers = nn.ModuleList()
        in_ch = base_channels
        for i, (n_blk, out_ch, stride) in enumerate(zip(n_blocks, channels, strides)):
            layer = self._make_layer(in_ch, out_ch, n_blk, stride, dropout)
            self.layers.append(layer)
            in_ch = out_ch

        # Global pooling
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        # Feature dimension
        self.d_model = channels[-1]

        # Multi-task heads
        self.shd_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_shd)
        )

        self.va_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_va)
        )

        self.rhythm_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_rhythm)
        )

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, n_blocks, stride, dropout):
        """Create a layer of residual blocks"""
        blocks = []
        # First block with stride
        blocks.append(ResidualBlock1D(in_channels, out_channels, stride=stride, dropout=dropout))
        # Remaining blocks
        for _ in range(1, n_blocks):
            blocks.append(ResidualBlock1D(out_channels, out_channels, stride=1, dropout=dropout))
        return nn.Sequential(*blocks)

    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_features=False):
        """
        Args:
            x: (batch, n_leads, input_length)
            return_features: If True, return intermediate features

        Returns:
            dict with 'shd', 'va', 'rhythm' logits
        """
        # Initial conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Residual blocks
        for layer in self.layers:
            x = layer(x)

        # Global pooling
        x = self.avgpool(x)
        x = x.squeeze(-1)  # (batch, d_model)

        # Multi-task heads
        outputs = {
            'shd': self.shd_head(x),
            'va': self.va_head(x),
            'rhythm': self.rhythm_head(x)
        }

        if return_features:
            outputs['features'] = x

        return outputs


# ========== CNN-BiLSTM Baseline ==========

class CNNBiLSTM(nn.Module):
    """
    CNN-BiLSTM baseline for multi-task ECG classification

    Architecture:
    - Temporal CNN layers
    - Bidirectional LSTM
    - Global pooling
    - Multi-task heads
    """

    def __init__(self,
                 n_leads=12,
                 input_length=2500,
                 cnn_channels=[64, 128, 256],
                 lstm_hidden=256,
                 lstm_layers=2,
                 dropout=0.2,
                 n_shd=5,
                 n_va=4,
                 n_rhythm=5):
        """
        Args:
            n_leads: Number of input leads (12)
            input_length: Signal length (2500)
            cnn_channels: List of CNN channel dimensions
            lstm_hidden: LSTM hidden dimension
            lstm_layers: Number of LSTM layers
            dropout: Dropout rate
            n_shd, n_va, n_rhythm: Output dimensions
        """
        super().__init__()

        self.n_leads = n_leads
        self.input_length = input_length

        # CNN layers
        cnn_layers = []
        in_ch = n_leads
        for out_ch in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=7, padding=3),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2),
                nn.Dropout(dropout)
            ])
            in_ch = out_ch

        self.cnn = nn.Sequential(*cnn_layers)

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )

        # Feature dimension (BiLSTM outputs 2*hidden)
        self.d_model = lstm_hidden * 2

        # Multi-task heads
        self.shd_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_shd)
        )

        self.va_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_va)
        )

        self.rhythm_head = nn.Sequential(
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_rhythm)
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, return_features=False):
        """
        Args:
            x: (batch, n_leads, input_length)
            return_features: If True, return intermediate features

        Returns:
            dict with 'shd', 'va', 'rhythm' logits
        """
        # CNN
        x = self.cnn(x)  # (batch, channels, seq_len)

        # Prepare for LSTM: (batch, seq_len, channels)
        x = x.transpose(1, 2)

        # BiLSTM
        x, _ = self.lstm(x)  # (batch, seq_len, 2*lstm_hidden)

        # Global average pooling over sequence
        x = x.mean(dim=1)  # (batch, 2*lstm_hidden)

        # Multi-task heads
        outputs = {
            'shd': self.shd_head(x),
            'va': self.va_head(x),
            'rhythm': self.rhythm_head(x)
        }

        if return_features:
            outputs['features'] = x

        return outputs


# ========== Feature-based Model Stub ==========

class FeatureExtractor(nn.Module):
    """
    Stub for hand-crafted feature extraction

    This will be used for XGBoost baseline in future stages.
    For now, just returns a simple feature vector.
    """

    def __init__(self, n_leads=12, input_length=2500, n_features=100):
        super().__init__()
        self.n_features = n_features

        # Placeholder: simple statistical features
        # In practice, would compute RR intervals, QRS width, ST elevation, etc.

    def forward(self, x):
        """
        Args:
            x: (batch, n_leads, input_length)

        Returns:
            (batch, n_features) - feature vector
        """
        batch_size = x.size(0)

        # Placeholder: compute simple statistics
        features = []
        features.append(x.mean(dim=-1))  # Mean per lead
        features.append(x.std(dim=-1))   # Std per lead
        features.append(x.min(dim=-1)[0])  # Min per lead
        features.append(x.max(dim=-1)[0])  # Max per lead

        features = torch.cat(features, dim=-1)  # (batch, 12*4=48)

        # Pad to n_features
        if features.size(1) < self.n_features:
            padding = torch.zeros(batch_size, self.n_features - features.size(1),
                                device=x.device)
            features = torch.cat([features, padding], dim=1)

        return features


def test_baselines():
    """Test baseline models"""
    print("="*70)
    print("TESTING BASELINE MODELS")
    print("="*70)

    batch_size = 4
    x = torch.randn(batch_size, 12, 2500)

    # Test ResNet-1D
    print("\n" + "-"*70)
    print("Testing ResNet-1D...")
    resnet = ResNet1D(
        n_leads=12,
        input_length=2500,
        base_channels=64,
        n_blocks=[2, 2, 2, 2],
        dropout=0.1
    )

    print(f"ResNet-1D parameters: {sum(p.numel() for p in resnet.parameters()):,}")

    outputs = resnet(x, return_features=True)
    print(f"Output shapes:")
    print(f"  SHD: {outputs['shd'].shape}")
    print(f"  VA: {outputs['va'].shape}")
    print(f"  Rhythm: {outputs['rhythm'].shape}")
    print(f"  Features: {outputs['features'].shape}")

    # Test CNN-BiLSTM
    print("\n" + "-"*70)
    print("Testing CNN-BiLSTM...")
    cnn_lstm = CNNBiLSTM(
        n_leads=12,
        input_length=2500,
        cnn_channels=[64, 128, 256],
        lstm_hidden=256,
        lstm_layers=2,
        dropout=0.2
    )

    print(f"CNN-BiLSTM parameters: {sum(p.numel() for p in cnn_lstm.parameters()):,}")

    outputs = cnn_lstm(x, return_features=True)
    print(f"Output shapes:")
    print(f"  SHD: {outputs['shd'].shape}")
    print(f"  VA: {outputs['va'].shape}")
    print(f"  Rhythm: {outputs['rhythm'].shape}")
    print(f"  Features: {outputs['features'].shape}")

    # Test feature extractor
    print("\n" + "-"*70)
    print("Testing Feature Extractor...")
    feature_extractor = FeatureExtractor(n_features=100)

    features = feature_extractor(x)
    print(f"Features shape: {features.shape}")

    print("\n" + "="*70)
    print("BASELINE MODELS TEST COMPLETE")
    print("="*70)


if __name__ == "__main__":
    test_baselines()
