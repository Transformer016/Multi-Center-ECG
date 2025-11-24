"""
Stage 4: Run Remaining Experiments

Continue from where the previous run stopped
"""

import torch
import sys
from pathlib import Path
import warnings
import gc

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage4_run_single_experiment import run_experiment
from stage4_evaluation import aggregate_performance_table

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"

warnings.filterwarnings('ignore')


def main():
    """Run remaining experiments"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    all_results = []

    # 1. LODO for all 4 targets
    print("\n" + "#"*70)
    print("# PHASE 1: LEAVE-ONE-DATASET-OUT (LODO)")
    print("#"*70)

    lodo_centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
    for center in lodo_centers:
        try:
            print(f"\n{'='*70}")
            print(f"LODO with target = {center}")
            print(f"{'='*70}")

            results = run_experiment(
                exp_type='lodo',
                center=center,
                model_type='transformer',
                device=device
            )
            all_results.extend(results)
        except Exception as e:
            print(f"ERROR in LODO target={center}: {e}")
            import traceback
            traceback.print_exc()

    # 2. Baseline models (ResNet, CNN-BiLSTM) with Pooled ERM
    print("\n" + "#"*70)
    print("# PHASE 2: BASELINE MODELS")
    print("#"*70)

    for model_type in ['resnet', 'cnn_lstm']:
        try:
            print(f"\n{'='*70}")
            print(f"Training {model_type.upper()} baseline")
            print(f"{'='*70}")

            results = run_experiment(
                exp_type='pooled',
                model_type=model_type,
                device=device
            )
            all_results.extend(results)
        except Exception as e:
            print(f"ERROR in {model_type} baseline: {e}")
            import traceback
            traceback.print_exc()

    # Aggregate results
    print("\n" + "="*70)
    print("AGGREGATING RESULTS")
    print("="*70)

    if len(all_results) > 0:
        df = aggregate_performance_table(all_results)
        print(f"\nGenerated performance table with {len(df)} rows")
        print(df.to_string(index=False))
    else:
        print("WARNING: No results to aggregate!")

    print("\n" + "="*70)
    print("ALL REMAINING EXPERIMENTS COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
