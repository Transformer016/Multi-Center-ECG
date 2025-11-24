"""
Run LODO_Zheng experiment
"""

import torch
import sys
from pathlib import Path
import warnings
from datetime import datetime

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage4_run_single_experiment import run_experiment

warnings.filterwarnings('ignore')


def main():
    """Run LODO_Zheng"""
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    print(f"{'='*70}")
    print(f"LODO EXPERIMENT: Zheng")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Training: Georgia + PTBXL + Chapman")
    print(f"Validation: Zheng")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    try:
        results = run_experiment(
            exp_type='lodo',
            center='Zheng',
            model_type='transformer',
            device=device
        )

        print(f"\n✓ LODO_Zheng completed successfully!")
        print(f"Results: {len(results)} test sets evaluated")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
