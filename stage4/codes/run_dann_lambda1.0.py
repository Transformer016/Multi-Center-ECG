"""
DANN Hyperparameter Tuning: lambda_domain=1.0
"""

import torch
import sys
from pathlib import Path
import warnings
from datetime import datetime

sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')
from stage4_run_single_experiment import run_experiment
warnings.filterwarnings('ignore')


def main():
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    lambda_val = 1.0

    print(f"{'='*70}")
    print(f"DANN HYPERPARAMETER TUNING")
    print(f"Lambda Domain: {lambda_val}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    try:
        results = run_experiment(
            exp_type='dann',
            model_type='transformer',
            device=device,
            lambda_domain=lambda_val
        )
        print(f"\n✓ DANN (lambda={lambda_val}) completed!")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
