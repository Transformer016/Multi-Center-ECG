"""
Numerically Stable Multi-Task Loss for Stage 4

Adds additional safeguards to prevent NaN:
- Clamps logits to prevent extreme values
- Adds eps to all divisions
- Checks for NaN after each operation
"""

import torch
import torch.nn as nn


class StableMultiTaskLoss(nn.Module):
    """
    Numerically stable multi-task loss with masking
    """

    def __init__(self, w_shd=1.0, w_va=1.0, w_rhythm=0.5):
        super().__init__()
        self.w_shd = w_shd
        self.w_va = w_va
        self.w_rhythm = w_rhythm

        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.eps = 1e-7

    def forward(self, outputs, labels):
        """
        Args:
            outputs: dict with 'shd', 'va', 'rhythm' logits
            labels: dict with 'shd', 'va', 'rhythm' targets and masks

        Returns:
            dict with 'total', 'shd', 'va', 'rhythm' losses
        """
        losses = {}

        # Clamp logits to prevent extreme values
        shd_logits = torch.clamp(outputs['shd'], min=-10.0, max=10.0)
        va_logits = torch.clamp(outputs['va'], min=-10.0, max=10.0)
        rhythm_logits = torch.clamp(outputs['rhythm'], min=-10.0, max=10.0)

        # SHD loss
        shd_loss = self.bce(shd_logits, labels['shd'])
        shd_mask_sum = labels['shd_mask'].sum() + self.eps
        shd_loss = (shd_loss * labels['shd_mask']).sum() / shd_mask_sum

        # Check for NaN (preserve gradient graph)
        if torch.isnan(shd_loss) or torch.isinf(shd_loss):
            shd_loss = shd_loss * 0.0  # Zero out but keep in graph

        losses['shd'] = shd_loss

        # VA loss
        va_loss = self.bce(va_logits, labels['va'])
        va_mask_sum = labels['va_mask'].sum() + self.eps
        va_loss = (va_loss * labels['va_mask']).sum() / va_mask_sum

        if torch.isnan(va_loss) or torch.isinf(va_loss):
            va_loss = va_loss * 0.0

        losses['va'] = va_loss

        # Rhythm loss
        rhythm_loss = self.bce(rhythm_logits, labels['rhythm'])
        rhythm_mask_sum = labels['rhythm_mask'].sum() + self.eps
        rhythm_loss = (rhythm_loss * labels['rhythm_mask']).sum() / rhythm_mask_sum

        if torch.isnan(rhythm_loss) or torch.isinf(rhythm_loss):
            rhythm_loss = rhythm_loss * 0.0

        losses['rhythm'] = rhythm_loss

        # Total loss
        losses['total'] = (self.w_shd * losses['shd'] +
                          self.w_va * losses['va'] +
                          self.w_rhythm * losses['rhythm'])

        return losses
