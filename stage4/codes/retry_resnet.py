"""
Retry ResNet-1D training with fixed validation code
"""

import torch
import sys
from pathlib import Path
import warnings

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage4_run_single_experiment import run_experiment

warnings.filterwarnings('ignore')


def main():
    """Retry ResNet-1D"""
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    print(f"{'='*70}")
    print(f"RETRY: ResNet-1D (Pooled ERM)")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Fixed: NaN validation batch handling")
    print(f"{'='*70}\n")

    try:
        results = run_experiment(
            exp_type='pooled',
            center=None,
            model_type='resnet',
            device=device
        )

        print(f"\n✓ ResNet-1D completed successfully!")
        print(f"Results: {len(results)} test sets evaluated")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
