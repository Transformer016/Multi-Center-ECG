"""
Stage 5: Calibration, Decision Curve Analysis, and Risk Stratification
Analyzes VA predictions from Stage 4 (Transformer models: Pooled ERM vs DANN λ=0.05)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import brier_score_loss
from sklearn.linear_model import LogisticRegression
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Directories
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_TABLES = PROJECT_ROOT / "stage4" / "tables"
STAGE5_CODES = PROJECT_ROOT / "stage5" / "codes"
STAGE5_FIGURES = PROJECT_ROOT / "stage5" / "figures"
STAGE5_TABLES = PROJECT_ROOT / "stage5" / "tables"

# Set matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['figure.dpi'] = 100

print("=" * 100)
print("STAGE 5: CALIBRATION, DECISION CURVE ANALYSIS, AND RISK STRATIFICATION")
print("=" * 100)
print()

# ============================================================================
# PART 1: LOAD PREDICTIONS
# ============================================================================
print("PART 1: Loading predictions from Stage 4...")
print("-" * 100)

# Define models and centers
models = {
    'Pooled ERM': 'Transformer_PooledERM',
    'DANN': 'Transformer_DANN_lambda0.05'
}
centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

# Load all predictions
all_predictions = []

for model_name, experiment_name in models.items():
    for center in centers:
        filename = f"Stage4_predictions_{experiment_name}_{center}.csv"
        filepath = STAGE4_TABLES / filename

        if not filepath.exists():
            print(f"⚠️  WARNING: {filename} not found, skipping...")
            continue

        df = pd.read_csv(filepath)

        # Extract relevant columns
        df_subset = pd.DataFrame({
            'center': center,
            'model': model_name,
            'y_true_va': df['true_VA_PRESENT'],
            'y_pred_va': df['pred_VA_PRESENT'],
            # SHD labels (for risk stratification)
            'y_true_shd_mi': df['true_SHD_MI'],
            'y_true_shd_lvh': df['true_SHD_LVH'],
            'y_true_shd_bbb': df['true_SHD_BBB'],
            'y_true_shd_cd': df['true_SHD_CD'],
            'y_true_shd_sttc': df['true_SHD_STTC']
        })

        all_predictions.append(df_subset)
        print(f"✅ Loaded {len(df_subset):>5} samples: {model_name:>15} × {center}")

# Combine into single DataFrame
df_all = pd.concat(all_predictions, ignore_index=True)

# Filter out rows with NaN in predictions or labels
print()
print(f"Total samples before filtering: {len(df_all)}")
n_nan_pred = df_all['y_pred_va'].isna().sum()
n_nan_true = df_all['y_true_va'].isna().sum()
if n_nan_pred > 0 or n_nan_true > 0:
    print(f"⚠️  Found {n_nan_pred} NaN predictions and {n_nan_true} NaN labels - filtering them out...")
    df_all = df_all.dropna(subset=['y_true_va', 'y_pred_va'])

# Create SHD_any column (any SHD condition present)
df_all['y_true_shd_any'] = (
    (df_all['y_true_shd_mi'] == 1) |
    (df_all['y_true_shd_lvh'] == 1) |
    (df_all['y_true_shd_bbb'] == 1) |
    (df_all['y_true_shd_cd'] == 1) |
    (df_all['y_true_shd_sttc'] == 1)
).astype(int)

print()
print(f"Total samples after filtering: {len(df_all)}")
print(f"Models: {df_all['model'].unique()}")
print(f"Centers: {df_all['center'].unique()}")
print(f"VA prevalence: {df_all['y_true_va'].mean():.3f}")
print(f"SHD_any prevalence: {df_all['y_true_shd_any'].mean():.3f}")
print()

# ============================================================================
# PART 2: CALIBRATION ANALYSIS
# ============================================================================
print("=" * 100)
print("PART 2: CALIBRATION ANALYSIS")
print("=" * 100)
print()

def compute_calibration_metrics(y_true, y_pred, n_bins=10):
    """Compute calibration metrics: Brier score, slope, intercept, ECE"""

    # Clip predictions to avoid numerical issues
    y_pred_clipped = np.clip(y_pred, 1e-6, 1 - 1e-6)

    # 1. Brier score
    brier = brier_score_loss(y_true, y_pred)

    # 2. Calibration slope and intercept
    # Fit logistic regression: y_true ~ logit(y_pred)
    logit_pred = np.log(y_pred_clipped / (1 - y_pred_clipped))

    # Reshape for sklearn
    X = logit_pred.reshape(-1, 1)

    # Fit logistic regression
    try:
        lr = LogisticRegression(penalty=None, max_iter=1000)
        lr.fit(X, y_true)
        slope = lr.coef_[0][0]
        intercept = lr.intercept_[0]
    except:
        slope = np.nan
        intercept = np.nan

    # 3. Expected Calibration Error (ECE)
    # Use equal-width bins
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bins[:-1]) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_pred_mean = y_pred[mask].mean()
            bin_true_mean = y_true[mask].mean()
            bin_weight = mask.sum() / total
            ece += bin_weight * abs(bin_pred_mean - bin_true_mean)

    return {
        'brier_score': brier,
        'calibration_slope': slope,
        'calibration_intercept': intercept,
        'ece': ece
    }

# Compute calibration metrics for each model × center
calibration_results = []

for model_name in models.keys():
    for center in centers:
        df_subset = df_all[(df_all['model'] == model_name) & (df_all['center'] == center)]

        if len(df_subset) == 0:
            continue

        metrics = compute_calibration_metrics(
            df_subset['y_true_va'].values,
            df_subset['y_pred_va'].values
        )

        calibration_results.append({
            'Center': center,
            'Model': model_name,
            'Brier score': f"{metrics['brier_score']:.4f}",
            'Calibration slope': f"{metrics['calibration_slope']:.3f}",
            'Calibration intercept': f"{metrics['calibration_intercept']:.3f}",
            'ECE': f"{metrics['ece']:.4f}"
        })

        print(f"{model_name:>15} × {center:>8}: Brier={metrics['brier_score']:.4f}, "
              f"Slope={metrics['calibration_slope']:.3f}, ECE={metrics['ece']:.4f}")

# Also compute for pooled data
print()
print("Pooled (all centers):")
for model_name in models.keys():
    df_subset = df_all[df_all['model'] == model_name]

    metrics = compute_calibration_metrics(
        df_subset['y_true_va'].values,
        df_subset['y_pred_va'].values
    )

    calibration_results.append({
        'Center': 'All',
        'Model': model_name,
        'Brier score': f"{metrics['brier_score']:.4f}",
        'Calibration slope': f"{metrics['calibration_slope']:.3f}",
        'Calibration intercept': f"{metrics['calibration_intercept']:.3f}",
        'ECE': f"{metrics['ece']:.4f}"
    })

    print(f"{model_name:>15} × All     : Brier={metrics['brier_score']:.4f}, "
          f"Slope={metrics['calibration_slope']:.3f}, ECE={metrics['ece']:.4f}")

# Save calibration metrics table
df_calibration = pd.DataFrame(calibration_results)
df_calibration.to_csv(STAGE5_TABLES / "Tab5_Calibration_Metrics_for_paper.csv", index=False)
print()
print(f"✅ Saved: Tab5_Calibration_Metrics_for_paper.csv")
print()

# ============================================================================
# PART 3: CALIBRATION CURVES (FIG 5A)
# ============================================================================
print("Generating Fig 5A: Calibration curves...")

def compute_calibration_curve(y_true, y_pred, n_bins=10):
    """Compute empirical calibration curve"""
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    bin_true_means = []
    bin_pred_means = []
    bin_counts = []

    for i in range(n_bins):
        mask = (y_pred >= bins[i]) & (y_pred < bins[i + 1])
        if i == n_bins - 1:  # Last bin includes upper boundary
            mask = (y_pred >= bins[i]) & (y_pred <= bins[i + 1])

        if mask.sum() > 0:
            bin_true_means.append(y_true[mask].mean())
            bin_pred_means.append(y_pred[mask].mean())
            bin_counts.append(mask.sum())
        else:
            bin_true_means.append(np.nan)
            bin_pred_means.append(np.nan)
            bin_counts.append(0)

    return np.array(bin_pred_means), np.array(bin_true_means), np.array(bin_counts)

# Create 2×2 subplot with reduced horizontal spacing
fig, axes = plt.subplots(2, 2, figsize=(8, 7),
                         gridspec_kw={'wspace': 0.25, 'hspace': 0.3})
axes = axes.flatten()

colors = {'Pooled ERM': '#2E86AB', 'DANN': '#A23B72'}
markers = {'Pooled ERM': 'o', 'DANN': 's'}

for idx, center in enumerate(centers):
    ax = axes[idx]

    # Plot diagonal (perfect calibration)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1.5, label='Perfect calibration')

    # Plot calibration curves for both models
    for model_name in models.keys():
        df_subset = df_all[(df_all['model'] == model_name) & (df_all['center'] == center)]

        if len(df_subset) == 0:
            continue

        bin_pred, bin_true, bin_counts = compute_calibration_curve(
            df_subset['y_true_va'].values,
            df_subset['y_pred_va'].values,
            n_bins=10
        )

        # Filter out NaN bins
        valid = ~np.isnan(bin_true)

        ax.plot(bin_pred[valid], bin_true[valid],
                marker=markers[model_name], markersize=5,
                color=colors[model_name], linewidth=1.5,
                alpha=0.8, label=model_name)

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('Predicted probability')
    ax.set_ylabel('Observed event rate')
    ax.set_title(f'{center}', fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_aspect('equal', adjustable='box')

# Create global legend below subplots
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
          ncol=3, frameon=True, fontsize=9)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.subplots_adjust(wspace=0.25, hspace=0.3)
fig.savefig(STAGE5_FIGURES / 'Fig5_A_Calibration_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_A_Calibration_for_paper.pdf', bbox_inches='tight')
plt.close()

print("✅ Saved: Fig5_A_Calibration_for_paper.png/pdf")
print()

# ============================================================================
# PART 4: DECISION CURVE ANALYSIS (FIG 5B)
# ============================================================================
print("=" * 100)
print("PART 4: DECISION CURVE ANALYSIS")
print("=" * 100)
print()

def compute_net_benefit(y_true, y_pred, threshold):
    """Compute net benefit at a given threshold"""
    N = len(y_true)

    # Classify as positive if y_pred >= threshold
    y_pred_binary = (y_pred >= threshold).astype(int)

    # True positives and false positives
    TP = ((y_pred_binary == 1) & (y_true == 1)).sum()
    FP = ((y_pred_binary == 1) & (y_true == 0)).sum()

    # Net benefit
    if threshold == 1.0:
        return 0.0

    nb = (TP / N) - (FP / N) * (threshold / (1 - threshold))

    return nb

def compute_dca_curves(y_true, y_pred, thresholds):
    """Compute DCA curves for model, treat-all, and treat-none"""
    prevalence = y_true.mean()

    nb_model = []
    nb_all = []
    nb_none = []

    for t in thresholds:
        # Model net benefit
        nb_model.append(compute_net_benefit(y_true, y_pred, t))

        # Treat-all net benefit
        if t == 1.0:
            nb_all.append(0.0)
        else:
            nb_all.append(prevalence - (1 - prevalence) * (t / (1 - t)))

        # Treat-none net benefit
        nb_none.append(0.0)

    return np.array(nb_model), np.array(nb_all), np.array(nb_none)

# Use pooled data for DCA
print("Computing DCA on pooled test set...")

thresholds = np.linspace(0.01, 0.5, 50)

dca_results = {}

for model_name in models.keys():
    df_subset = df_all[df_all['model'] == model_name]

    nb_model, nb_all, nb_none = compute_dca_curves(
        df_subset['y_true_va'].values,
        df_subset['y_pred_va'].values,
        thresholds
    )

    dca_results[model_name] = {
        'nb_model': nb_model,
        'nb_all': nb_all,
        'nb_none': nb_none
    }

    print(f"✅ Computed DCA for {model_name}")

print()

# ============================================================================
# PART 5: DCA PLOT (FIG 5B)
# ============================================================================
print("Generating Fig 5B: Decision curve analysis...")

fig, ax = plt.subplots(figsize=(7, 5.5))

# Plot treat-none (reference)
ax.plot(thresholds, dca_results['Pooled ERM']['nb_none'],
        'k--', linewidth=1.5, alpha=0.5, label='Treat none')

# Plot treat-all (reference)
ax.plot(thresholds, dca_results['Pooled ERM']['nb_all'],
        'gray', linewidth=1.5, alpha=0.7, label='Treat all')

# Plot model curves
ax.plot(thresholds, dca_results['Pooled ERM']['nb_model'],
        color='#2E86AB', linewidth=2, label='Pooled ERM')

ax.plot(thresholds, dca_results['DANN']['nb_model'],
        color='#A23B72', linewidth=2, label='DANN')

ax.set_xlabel('Threshold probability', fontweight='bold')
ax.set_ylabel('Net benefit', fontweight='bold')
ax.set_title('Decision Curve Analysis: VA Prediction (Pooled Test Set)',
             fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_xlim([0, 0.5])

# Add vertical line at clinically relevant threshold (e.g., 0.05)
ax.axvline(x=0.05, color='red', linestyle=':', linewidth=1, alpha=0.5)
ax.text(0.05, ax.get_ylim()[1] * 0.95, '5% threshold',
        ha='left', va='top', fontsize=8, color='red', alpha=0.7)

# Legend below the plot
ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.18),
         ncol=4, frameon=True, fontsize=9)

plt.tight_layout()
fig.savefig(STAGE5_FIGURES / 'Fig5_B_DCA_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_B_DCA_for_paper.pdf', bbox_inches='tight')
plt.close()

print("✅ Saved: Fig5_B_DCA_for_paper.png/pdf")
print()

# ============================================================================
# PART 6: RISK STRATIFICATION
# ============================================================================
print("=" * 100)
print("PART 6: RISK STRATIFICATION")
print("=" * 100)
print()

# Define risk thresholds
RISK_THRESHOLDS = {
    'Low': (0.0, 0.05),
    'Intermediate': (0.05, 0.20),
    'High': (0.20, 1.0)
}

print("Risk thresholds:")
for risk_level, (low, high) in RISK_THRESHOLDS.items():
    print(f"  {risk_level:>14}: {low:.2f} ≤ p < {high:.2f}")
print()

# Compute risk stratification statistics
risk_strat_results = []

for model_name in models.keys():
    df_subset = df_all[df_all['model'] == model_name]

    print(f"Model: {model_name}")
    print("-" * 60)

    for risk_level, (threshold_low, threshold_high) in RISK_THRESHOLDS.items():
        # Select samples in this risk group
        if risk_level == 'High':
            mask = df_subset['y_pred_va'] >= threshold_low
        else:
            mask = (df_subset['y_pred_va'] >= threshold_low) & (df_subset['y_pred_va'] < threshold_high)

        df_risk = df_subset[mask]
        n_samples = len(df_risk)

        if n_samples == 0:
            print(f"  {risk_level:>14}: N=0 (no samples)")
            continue

        # Compute prevalences
        va_prevalence = df_risk['y_true_va'].mean() * 100
        shd_prevalence = df_risk['y_true_shd_any'].mean() * 100

        risk_strat_results.append({
            'Model': model_name,
            'Risk group': risk_level,
            'N': n_samples,
            'VA prevalence (%)': f"{va_prevalence:.2f}",
            'SHD_any prevalence (%)': f"{shd_prevalence:.2f}"
        })

        print(f"  {risk_level:>14}: N={n_samples:>5}, VA={va_prevalence:>5.2f}%, SHD={shd_prevalence:>5.2f}%")

    print()

# Save risk stratification table
df_risk_strat = pd.DataFrame(risk_strat_results)
df_risk_strat.to_csv(STAGE5_TABLES / "Tab6_Risk_Stratification_sup.csv", index=False)
print(f"✅ Saved: Tab6_Risk_Stratification_sup.csv")
print()

# ============================================================================
# PART 7: RISK STRATIFICATION PLOT (FIG 5C)
# ============================================================================
print("Generating Fig 5C: Risk stratification...")

# Prepare data for plotting
risk_levels_order = ['Low', 'Intermediate', 'High']
model_names = list(models.keys())

# Extract VA prevalences for plotting
plot_data = []
for model_name in model_names:
    for risk_level in risk_levels_order:
        row = df_risk_strat[(df_risk_strat['Model'] == model_name) &
                            (df_risk_strat['Risk group'] == risk_level)]

        if len(row) > 0:
            va_prev = float(row['VA prevalence (%)'].values[0])
            plot_data.append({
                'Model': model_name,
                'Risk group': risk_level,
                'VA prevalence': va_prev
            })

df_plot = pd.DataFrame(plot_data)

# Create grouped bar plot
fig, ax = plt.subplots(figsize=(7, 5.5))

x = np.arange(len(risk_levels_order))
width = 0.35

# Plot bars for each model
colors_models = {'Pooled ERM': '#2E86AB', 'DANN': '#A23B72'}

for i, model_name in enumerate(model_names):
    model_data = df_plot[df_plot['Model'] == model_name]

    # Ensure correct order
    va_prevs = []
    for risk_level in risk_levels_order:
        val = model_data[model_data['Risk group'] == risk_level]['VA prevalence'].values
        if len(val) > 0:
            va_prevs.append(val[0])
        else:
            va_prevs.append(0)

    ax.bar(x + i * width, va_prevs, width,
           label=model_name, color=colors_models[model_name], alpha=0.8)

ax.set_xlabel('Risk group', fontweight='bold')
ax.set_ylabel('VA prevalence (%)', fontweight='bold')
ax.set_title('Risk Stratification: VA Prevalence by Risk Group (Pooled Test Set)',
             fontweight='bold', pad=15)
ax.set_xticks(x + width / 2)
ax.set_xticklabels(risk_levels_order)
ax.grid(True, axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

# Legend below the plot
ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.15),
         ncol=2, frameon=True, fontsize=9)

plt.tight_layout()
fig.savefig(STAGE5_FIGURES / 'Fig5_C_RiskStratification_for_paper.png', dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_C_RiskStratification_for_paper.pdf', bbox_inches='tight')
plt.close()

print("✅ Saved: Fig5_C_RiskStratification_for_paper.png/pdf")
print()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("=" * 100)
print("STAGE 5 ANALYSIS COMPLETE")
print("=" * 100)
print()
print("Generated outputs:")
print("  Figures:")
print("    - Fig5_A_Calibration_for_paper.png/pdf")
print("    - Fig5_B_DCA_for_paper.png/pdf")
print("    - Fig5_C_RiskStratification_for_paper.png/pdf")
print()
print("  Tables:")
print("    - Tab5_Calibration_Metrics_for_paper.csv")
print("    - Tab6_Risk_Stratification_sup.csv")
print()
print("✅ STATUS: PASS - All analyses completed successfully")
print()
