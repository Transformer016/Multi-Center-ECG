"""
Phase 4: Baseline Models (ResNet-1D and CNN-BiLSTM)
"""

import torch
import sys
from pathlib import Path
import warnings
import gc
from datetime import datetime

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage4_run_single_experiment import run_experiment

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"

warnings.filterwarnings('ignore')


def main():
    """Run Phase 4: Baseline models"""
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    print(f"{'='*70}")
    print(f"PHASE 4: BASELINE MODELS")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Models: ResNet-1D, CNN-BiLSTM")
    print(f"Config: batch_size=32, lr=1e-3 (Baselines)")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    baseline_experiments = [
        ('pooled', None, 'resnet'),
        ('pooled', None, 'cnn_lstm'),
    ]

    all_results = []

    for idx, (exp_type, center, model_type) in enumerate(baseline_experiments, 1):
        try:
            model_name = 'ResNet-1D' if model_type == 'resnet' else 'CNN-BiLSTM'

            print(f"\n{'='*70}")
            print(f"BASELINE {idx}/2: {model_name} (Pooled ERM)")
            print(f"{'='*70}")

            results = run_experiment(
                exp_type=exp_type,
                center=center,
                model_type=model_type,
                device=device
            )
            all_results.extend(results)

            print(f"\n✓ {model_name} completed!")

        except Exception as e:
            print(f"\n❌ ERROR in {model_name}: {e}")
            import traceback
            traceback.print_exc()

        # Clean up
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\n{'='*70}")
    print("PHASE 4 COMPLETE!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total baseline models trained: {len(baseline_experiments)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
