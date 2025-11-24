"""
Stage 4: Run All Experiments Sequentially

Runs all core experiments one at a time to avoid memory issues
"""

import torch
import sys
from pathlib import Path
import pandas as pd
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
    """Run all experiments sequentially"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    all_results = []

    # 1. Single-domain ERM for all 4 centers
    print("\n" + "#"*70)
    print("# PHASE 1: SINGLE-DOMAIN ERM")
    print("#"*70)

    centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']

    # Check if PTBXL already done
    ptbxl_checkpoint = STAGE4_DIR / "others" / "Transformer_Single_PTBXL_best.pth"
    if ptbxl_checkpoint.exists():
        print("\nPTBXL checkpoint found - skipping PTBXL training")
        # Still need to evaluate it
        print("\nEvaluating PTBXL model...")
        from stage3_transformer_model import MultiTaskECGTransformer
        from stage4_evaluation import Evaluator

        model = MultiTaskECGTransformer(
            n_leads=12, input_length=2500, patch_size=50, stride=25,
            d_model=256, n_heads=8, n_layers=6, d_ff=1024, dropout=0.1
        ).to(device)

        checkpoint = torch.load(ptbxl_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        evaluator = Evaluator(model, device=device)
        results = evaluator.evaluate_all_centers(run_name="Transformer_Single_PTBXL", batch_size=32)
        all_results.extend(results)

        del model, evaluator
        torch.cuda.empty_cache()
        gc.collect()

        # Remove PTBXL from list
        centers = ['Chapman', 'Georgia', 'Zheng']

    for center in centers:
        try:
            results = run_experiment(
                exp_type='single',
                center=center,
                model_type='transformer',
                device=device
            )
            all_results.extend(results)
        except Exception as e:
            print(f"ERROR in Single-domain {center}: {e}")
            import traceback
            traceback.print_exc()

    # 2. Pooled ERM
    print("\n" + "#"*70)
    print("# PHASE 2: POOLED ERM")
    print("#"*70)

    try:
        results = run_experiment(
            exp_type='pooled',
            model_type='transformer',
            device=device
        )
        all_results.extend(results)
    except Exception as e:
        print(f"ERROR in Pooled ERM: {e}")
        import traceback
        traceback.print_exc()

    # 3. DANN
    print("\n" + "#"*70)
    print("# PHASE 3: DOMAIN-ADVERSARIAL (DANN)")
    print("#"*70)

    try:
        results = run_experiment(
            exp_type='dann',
            model_type='transformer',
            device=device
        )
        all_results.extend(results)
    except Exception as e:
        print(f"ERROR in DANN: {e}")
        import traceback
        traceback.print_exc()

    # 4. LODO for all 4 targets
    print("\n" + "#"*70)
    print("# PHASE 4: LEAVE-ONE-DATASET-OUT (LODO)")
    print("#"*70)

    lodo_centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
    for center in lodo_centers:
        try:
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

    # 5. Baseline models (ResNet, CNN-BiLSTM) with Pooled ERM
    print("\n" + "#"*70)
    print("# PHASE 5: BASELINE MODELS")
    print("#"*70)

    for model_type in ['resnet', 'cnn_lstm']:
        try:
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
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
