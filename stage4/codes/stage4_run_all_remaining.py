"""
Stage 4: Run All Remaining Experiments (batch_size=64)

8个待跑实验：
- Single_Zheng (重跑)
- PooledERM (重跑)
- DANN (重跑)
- LODO_Chapman
- LODO_Georgia
- LODO_Zheng
- ResNet_Pooled
- CNN-BiLSTM_Pooled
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
    """Run all remaining experiments"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"{'='*70}")
    print(f"STAGE 4: RUNNING ALL REMAINING EXPERIMENTS")
    print(f"Device: {device}")
    print(f"Batch size: 32, LR: 1e-4 (Transformer), 1e-3 (Baselines)")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    all_results = []

    experiments = [
        # 重跑的实验
        ('single', 'Zheng', 'transformer'),
        ('pooled', None, 'transformer'),
        ('dann', None, 'transformer'),

        # LODO实验
        ('lodo', 'Chapman', 'transformer'),
        ('lodo', 'Georgia', 'transformer'),
        ('lodo', 'Zheng', 'transformer'),

        # Baseline模型
        ('pooled', None, 'resnet'),
        ('pooled', None, 'cnn_lstm'),
    ]

    for idx, (exp_type, center, model_type) in enumerate(experiments, 1):
        try:
            exp_name = f"{exp_type.upper()}"
            if center:
                exp_name += f"_{center}"
            exp_name += f" ({model_type})"

            print(f"\n{'='*70}")
            print(f"EXPERIMENT {idx}/{len(experiments)}: {exp_name}")
            print(f"{'='*70}")

            results = run_experiment(
                exp_type=exp_type,
                center=center,
                model_type=model_type,
                device=device
            )
            all_results.extend(results)

            print(f"✓ {exp_name} completed!")

        except Exception as e:
            print(f"\n❌ ERROR in {exp_name}: {e}")
            import traceback
            traceback.print_exc()
            print(f"Continuing to next experiment...")

        # Clean up between experiments
        torch.cuda.empty_cache()
        gc.collect()

    # Aggregate results
    print(f"\n{'='*70}")
    print("AGGREGATING ALL RESULTS")
    print(f"{'='*70}")

    if len(all_results) > 0:
        df = aggregate_performance_table(all_results)
        print(f"\n✓ Generated performance table with {len(df)} rows")
        print(df.to_string(index=False))
    else:
        print("⚠️  WARNING: No results to aggregate!")

    print(f"\n{'='*70}")
    print("ALL EXPERIMENTS COMPLETE!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
