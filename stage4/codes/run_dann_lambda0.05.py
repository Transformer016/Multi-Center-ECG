"""
DANN Hyperparameter Tuning: lambda_domain experiments
Run 4 DANN experiments in parallel with different lambda values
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
    """Run DANN with lambda_domain = 0.05"""
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    lambda_val = 0.05

    print(f"{'='*70}")
    print(f"DANN HYPERPARAMETER TUNING")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Lambda Domain: {lambda_val}")
    print(f"Config: batch_size=32, lr=1e-4")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    try:
        results = run_experiment(
            exp_type='dann',
            center=None,
            model_type='transformer',
            device=device,
            lambda_domain=lambda_val
        )

        print(f"\n✓ DANN (lambda={lambda_val}) completed successfully!")
        print(f"Results: {len(results)} test sets evaluated")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
