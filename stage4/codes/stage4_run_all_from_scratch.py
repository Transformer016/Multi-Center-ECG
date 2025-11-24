"""
Stage 4: Run ALL Experiments From Scratch

Complete experiment list with unified hyperparameters:
- batch_size: 32
- learning_rate: 1e-4 (Transformer), 1e-3 (Baselines)
- All experiments use same config for fair comparison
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
from stage4_evaluation import aggregate_performance_table

# Project paths
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_DIR = PROJECT_ROOT / "stage4"

warnings.filterwarnings('ignore')


def main():
    """Run all 12 experiments with unified hyperparameters"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"{'='*70}")
    print(f"STAGE 4: COMPLETE TRAINING PIPELINE - FROM SCRATCH")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Unified Config:")
    print(f"  - Batch size: 32")
    print(f"  - Learning rate: 1e-4 (Transformer), 1e-3 (Baselines)")
    print(f"  - Max epochs: 15")
    print(f"  - Early stopping patience: 5")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    all_results = []

    # Complete experiment list (12 total)
    experiments = [
        # Phase 1: Single-domain ERM (4 experiments)
        ('single', 'PTBXL', 'transformer'),
        ('single', 'Chapman', 'transformer'),
        ('single', 'Georgia', 'transformer'),
        ('single', 'Zheng', 'transformer'),

        # Phase 2: Pooled strategies (2 experiments)
        ('pooled', None, 'transformer'),
        ('dann', None, 'transformer'),

        # Phase 3: LODO (4 experiments)
        ('lodo', 'PTBXL', 'transformer'),
        ('lodo', 'Chapman', 'transformer'),
        ('lodo', 'Georgia', 'transformer'),
        ('lodo', 'Zheng', 'transformer'),

        # Phase 4: Baselines (2 experiments)
        ('pooled', None, 'resnet'),
        ('pooled', None, 'cnn_lstm'),
    ]

    total_experiments = len(experiments)

    for idx, (exp_type, center, model_type) in enumerate(experiments, 1):
        try:
            exp_name = f"{exp_type.upper()}"
            if center:
                exp_name += f"_{center}"
            exp_name += f" ({model_type})"

            print(f"\n{'='*70}")
            print(f"EXPERIMENT {idx}/{total_experiments}: {exp_name}")
            print(f"Progress: {idx/total_experiments*100:.1f}% complete")
            print(f"{'='*70}")

            results = run_experiment(
                exp_type=exp_type,
                center=center,
                model_type=model_type,
                device=device
            )
            all_results.extend(results)

            print(f"\n✓ {exp_name} completed successfully!")

        except Exception as e:
            print(f"\n❌ ERROR in {exp_name}: {e}")
            import traceback
            traceback.print_exc()
            print(f"Continuing to next experiment...")

        # Clean up between experiments
        torch.cuda.empty_cache()
        gc.collect()

        print(f"\n{'='*70}")
        print(f"Completed {idx}/{total_experiments} experiments")
        print(f"Remaining: {total_experiments - idx}")
        print(f"{'='*70}\n")

    # Aggregate results
    print(f"\n{'='*70}")
    print("FINAL: AGGREGATING ALL RESULTS")
    print(f"{'='*70}")

    if len(all_results) > 0:
        df = aggregate_performance_table(all_results)
        print(f"\n✓ Generated performance table with {len(df)} rows")
        print("\nPreview:")
        print(df.head(20).to_string(index=False))
    else:
        print("⚠️  WARNING: No results to aggregate!")

    print(f"\n{'='*70}")
    print("ALL EXPERIMENTS COMPLETE!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total experiments run: {len(all_results)}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
