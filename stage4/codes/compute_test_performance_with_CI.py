"""
Stage 4: Compute Test Set Performance with 95% Confidence Intervals

从test集预测计算最终性能，使用bootstrap计算95% CI
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy import stats
import glob

# Paths
STAGE4_DIR = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG/stage4/tables")

# Label groups
SHD_LABELS = ['SHD_MI', 'SHD_LVH', 'SHD_BBB', 'SHD_CD', 'SHD_STTC']
VA_LABELS = ['VA_PRESENT', 'VA_VT', 'VA_VF', 'VA_PVC']


def bootstrap_auroc(y_true, y_pred, n_bootstrap=200, random_state=42):
    """Calculate AUROC with 95% CI using bootstrap"""
    np.random.seed(random_state)

    # Remove NaN values if any
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]

    if len(y_true_valid) == 0 or len(np.unique(y_true_valid)) < 2:
        return 0.0, 0.0, 0.0

    # Calculate original AUROC
    auroc = roc_auc_score(y_true_valid, y_pred_valid)

    # Bootstrap
    aurocs = []
    n_samples = len(y_true_valid)

    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.randint(0, n_samples, n_samples)
        y_true_boot = y_true_valid[indices]
        y_pred_boot = y_pred_valid[indices]

        # Skip if no positive samples
        if len(np.unique(y_true_boot)) < 2:
            continue

        try:
            auroc_boot = roc_auc_score(y_true_boot, y_pred_boot)
            aurocs.append(auroc_boot)
        except:
            continue

    if len(aurocs) == 0:
        return auroc, auroc, auroc

    # Calculate 95% CI
    ci_lower = np.percentile(aurocs, 2.5)
    ci_upper = np.percentile(aurocs, 97.5)

    return auroc, ci_lower, ci_upper


def compute_metrics_for_prediction(pred_file):
    """Compute metrics from a single prediction file"""
    df = pd.read_csv(pred_file)

    # Separate true labels and predictions
    true_cols_shd = [f'true_{label}' for label in SHD_LABELS]
    pred_cols_shd = [f'pred_{label}' for label in SHD_LABELS]

    true_cols_va = [f'true_{label}' for label in VA_LABELS]
    pred_cols_va = [f'pred_{label}' for label in VA_LABELS]

    # Calculate SHD AUROC (macro average with CI)
    shd_aurocs = []
    shd_cis = []
    for i, label in enumerate(SHD_LABELS):
        y_true = df[true_cols_shd[i]].values
        y_pred = df[pred_cols_shd[i]].values

        auroc, ci_low, ci_high = bootstrap_auroc(y_true, y_pred)
        shd_aurocs.append(auroc)
        shd_cis.append((ci_low, ci_high))

    shd_auroc_macro = np.mean(shd_aurocs)
    # Average of CI bounds
    shd_ci_low = np.mean([ci[0] for ci in shd_cis])
    shd_ci_high = np.mean([ci[1] for ci in shd_cis])

    # Calculate VA AUROC (macro average with CI)
    va_aurocs = []
    va_cis = []
    for i, label in enumerate(VA_LABELS):
        y_true = df[true_cols_va[i]].values
        y_pred = df[pred_cols_va[i]].values

        auroc, ci_low, ci_high = bootstrap_auroc(y_true, y_pred)
        va_aurocs.append(auroc)
        va_cis.append((ci_low, ci_high))

    va_auroc_macro = np.mean(va_aurocs)
    va_ci_low = np.mean([ci[0] for ci in va_cis])
    va_ci_high = np.mean([ci[1] for ci in va_cis])

    return {
        'shd_auroc': shd_auroc_macro,
        'shd_ci_low': shd_ci_low,
        'shd_ci_high': shd_ci_high,
        'va_auroc': va_auroc_macro,
        'va_ci_low': va_ci_low,
        'va_ci_high': va_ci_high,
        'avg_auroc': (shd_auroc_macro + va_auroc_macro) / 2,
        'n_samples': len(df)
    }


def main():
    """Calculate test set performance for all experiments"""

    print("=" * 100)
    print("STAGE 4: TEST SET PERFORMANCE WITH 95% CONFIDENCE INTERVALS")
    print("=" * 100)
    print()

    # Find all prediction files
    pred_files = glob.glob(str(STAGE4_DIR / "Stage4_predictions_*.csv"))
    print(f"Found {len(pred_files)} prediction files")
    print()

    # Group predictions by experiment
    experiments = {}

    for pred_file in pred_files:
        filename = Path(pred_file).stem
        # Parse: Stage4_predictions_<experiment>_<center>.csv
        parts = filename.replace("Stage4_predictions_", "").split("_")

        # Find last part as center (PTBXL, Chapman, Georgia, or Zheng)
        centers = ['PTBXL', 'Chapman', 'Georgia', 'Zheng']
        center = None
        for c in centers:
            if parts[-1] == c:
                center = c
                experiment = "_".join(parts[:-1])
                break

        if center is None:
            continue

        if experiment not in experiments:
            experiments[experiment] = {}

        experiments[experiment][center] = pred_file

    # Calculate metrics for each experiment
    results = []
    total = sum(len(experiments[exp]) for exp in experiments)
    count = 0

    for exp_name in sorted(experiments.keys()):
        centers_data = experiments[exp_name]

        # Calculate for each test center
        for center in sorted(centers_data.keys()):
            count += 1
            pred_file = centers_data[center]
            print(f"[{count}/{total}] Processing {exp_name} on {center}...", flush=True)
            metrics = compute_metrics_for_prediction(pred_file)

            results.append({
                'Experiment': exp_name,
                'Test_Center': center,
                'SHD_AUROC': f"{metrics['shd_auroc']:.4f}",
                'SHD_95CI': f"({metrics['shd_ci_low']:.4f}-{metrics['shd_ci_high']:.4f})",
                'VA_AUROC': f"{metrics['va_auroc']:.4f}",
                'VA_95CI': f"({metrics['va_ci_low']:.4f}-{metrics['va_ci_high']:.4f})",
                'Avg_AUROC': f"{metrics['avg_auroc']:.4f}",
                'N_Samples': metrics['n_samples']
            })

    # Create DataFrame
    results_df = pd.DataFrame(results)

    # Save to CSV
    output_file = STAGE4_DIR / "Stage4_test_performance_with_CI.csv"
    results_df.to_csv(output_file, index=False)
    print(f"✅ Saved test set performance to: {output_file}")
    print()

    # Print summary by experiment
    print("=" * 100)
    print("TEST SET PERFORMANCE SUMMARY")
    print("=" * 100)
    print()

    for exp_name in sorted(experiments.keys()):
        exp_results = results_df[results_df['Experiment'] == exp_name]
        print(f"\n{exp_name}:")
        print("-" * 100)
        print(exp_results[['Test_Center', 'SHD_AUROC', 'SHD_95CI', 'VA_AUROC', 'VA_95CI', 'Avg_AUROC']].to_string(index=False))

    print("\n" + "=" * 100)
    print("✅ COMPLETE: Test set performance calculated with 95% CI using bootstrap (n=200)")
    print("=" * 100)


if __name__ == "__main__":
    main()
