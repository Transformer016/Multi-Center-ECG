"""
Regenerate Stage 5 figures with improved styling:
- Smaller figure sizes to emphasize fonts
- Reduced heights for 5B and 5C
- Bar and legend borders for 5B and 5C
- Bold "5% threshold" text and thicker red line for 5C_sup
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set random seed
np.random.seed(42)

# Directories
PROJECT_ROOT = Path("/media/desk16/baoyuan/project6-SelfSuper-ECG")
STAGE4_TABLES = PROJECT_ROOT / "stage4" / "tables"
STAGE5_TABLES = PROJECT_ROOT / "stage5" / "tables"
STAGE5_FIGURES = PROJECT_ROOT / "stage5" / "figures"

# Set matplotlib style
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

print("=" * 100)
print("STAGE 5: REGENERATING FIGURES WITH IMPROVED STYLING")
print("=" * 100)
print()

# ============================================================================
# LOAD PREDICTIONS
# ============================================================================
print("Loading predictions from Stage 4...")

models = {
    'Pooled ERM': 'Transformer_PooledERM',
    'DANN': 'Transformer_DANN_lambda0.05'
}
centers = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']

all_predictions = []

for model_name, experiment_name in models.items():
    for center in centers:
        filename = f"Stage4_predictions_{experiment_name}_{center}.csv"
        filepath = STAGE4_TABLES / filename

        if not filepath.exists():
            print(f"  WARNING: {filename} not found, skipping...")
            continue

        df = pd.read_csv(filepath)

        df_subset = pd.DataFrame({
            'center': center,
            'model': model_name,
            'y_true_va': df['true_VA_PRESENT'],
            'y_pred_va': df['pred_VA_PRESENT']
        })

        all_predictions.append(df_subset)

# Combine and filter NaN
df_all = pd.concat(all_predictions, ignore_index=True)
df_all = df_all.dropna(subset=['y_true_va', 'y_pred_va'])

print(f"  Loaded {len(df_all)} samples (2 models x 4 centers)")
print()

# ============================================================================
# FIG 5B: RISK STRATIFICATION (SMALLER, REDUCED HEIGHT, WITH BORDERS)
# ============================================================================
print("Generating Fig 5B: Risk stratification...")

# Define risk thresholds
RISK_THRESHOLDS = {
    'Low': (0.0, 0.05),
    'Intermediate': (0.05, 0.20),
    'High': (0.20, 1.0)
}

# Compute risk stratification statistics
risk_strat_data = []
risk_levels_order = ['Low', 'Intermediate', 'High']

for model_name in models.keys():
    df_subset = df_all[df_all['model'] == model_name]

    for risk_level in risk_levels_order:
        threshold_low, threshold_high = RISK_THRESHOLDS[risk_level]

        if risk_level == 'High':
            mask = df_subset['y_pred_va'] >= threshold_low
        else:
            mask = (df_subset['y_pred_va'] >= threshold_low) & \
                   (df_subset['y_pred_va'] < threshold_high)

        df_risk = df_subset[mask]
        n_samples = len(df_risk)

        if n_samples > 0:
            va_prevalence = df_risk['y_true_va'].mean() * 100
            risk_strat_data.append({
                'Model': model_name,
                'Risk group': risk_level,
                'VA prevalence': va_prevalence
            })

df_risk_plot = pd.DataFrame(risk_strat_data)

# Create grouped bar plot - SMALLER SIZE, REDUCED HEIGHT
fig, ax = plt.subplots(figsize=(5, 3.5))

x = np.arange(len(risk_levels_order))
width = 0.35

model_names = list(models.keys())
colors_models = {'Pooled ERM': '#2E86AB', 'DANN': '#A23B72'}

for i, model_name in enumerate(model_names):
    model_data = df_risk_plot[df_risk_plot['Model'] == model_name]

    va_prevs = []
    for risk_level in risk_levels_order:
        val = model_data[model_data['Risk group'] == risk_level]['VA prevalence'].values
        va_prevs.append(val[0] if len(val) > 0 else 0)

    # Add edgecolor for bar borders
    bars = ax.bar(x + i * width, va_prevs, width,
                  label=model_name, color=colors_models[model_name], alpha=0.85,
                  edgecolor='black', linewidth=0.8)

    # Add value labels on bars
    for j, (bar, val) in enumerate(zip(bars, va_prevs)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1.5,
                f'{val:.1f}%',
                ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Risk group', fontweight='bold', fontsize=10)
ax.set_ylabel('VA prevalence (%)', fontweight='bold', fontsize=10)
ax.set_title('Risk Stratification: VA Prevalence by Risk Group',
             fontweight='bold', fontsize=11, pad=10)
ax.set_xticks(x + width / 2)
ax.set_xticklabels(risk_levels_order)
ax.set_ylim([0, 58])
ax.grid(True, axis='y', alpha=0.25, linestyle='--', linewidth=0.5)

# Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Legend below the plot with marker borders
legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18),
                   ncol=2, frameon=False, fontsize=9)
for patch in legend.get_patches():
    patch.set_edgecolor('black')
    patch.set_linewidth(0.8)

plt.tight_layout()
fig.savefig(STAGE5_FIGURES / 'Fig5_B_RiskStratification_for_paper.png',
            dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_B_RiskStratification_for_paper.pdf',
            bbox_inches='tight')
plt.close()

print("  Saved: Fig5_B_RiskStratification_for_paper.png/pdf")
print()

# ============================================================================
# FIG 5C: CALIBRATION SUMMARY (SMALLER, REDUCED HEIGHT, WITH BORDERS)
# ============================================================================
print("Generating Fig 5C: Calibration Summary...")

# Load calibration metrics
df_cal = pd.read_csv(STAGE5_TABLES / "Tab5_Calibration_Metrics_for_paper.csv")

# Filter to only the 4 real centers
centers_order = ['Chapman', 'Georgia', 'PTBXL', 'Zheng']
df_centers = df_cal[df_cal['Center'].isin(centers_order)].copy()

# Extract Brier scores for plotting
brier_pooled = []
brier_dann = []

for center in centers_order:
    pooled_val = df_centers[(df_centers['Center'] == center) &
                            (df_centers['Model'] == 'Pooled ERM')]['Brier score'].values[0]
    dann_val = df_centers[(df_centers['Center'] == center) &
                          (df_centers['Model'] == 'DANN')]['Brier score'].values[0]

    # Convert from string to float if needed
    if isinstance(pooled_val, str):
        pooled_val = float(pooled_val)
    if isinstance(dann_val, str):
        dann_val = float(dann_val)

    brier_pooled.append(pooled_val)
    brier_dann.append(dann_val)

# Create bar plot - SMALLER SIZE, REDUCED HEIGHT
fig, ax = plt.subplots(figsize=(5, 3.5))

x = np.arange(len(centers_order))
width = 0.35

# Use consistent colors
color_pooled = '#2E86AB'
color_dann = '#A23B72'

# Add edgecolor for bar borders
bars1 = ax.bar(x - width/2, brier_pooled, width,
               label='Pooled ERM', color=color_pooled, alpha=0.85,
               edgecolor='black', linewidth=0.8)
bars2 = ax.bar(x + width/2, brier_dann, width,
               label='DANN', color=color_dann, alpha=0.85,
               edgecolor='black', linewidth=0.8)

# Customize plot
ax.set_xlabel('Center', fontweight='bold', fontsize=10)
ax.set_ylabel('Brier score', fontweight='bold', fontsize=10)
ax.set_title('Calibration Error by Center',
             fontweight='bold', fontsize=11, pad=10)
ax.set_xticks(x)
ax.set_xticklabels(centers_order)
ax.set_ylim([0, 0.10])

# Add grid
ax.grid(True, axis='y', alpha=0.25, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)

# Clean up spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Legend with marker borders
legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18),
                   ncol=2, frameon=False, fontsize=9)
for patch in legend.get_patches():
    patch.set_edgecolor('black')
    patch.set_linewidth(0.8)

plt.tight_layout()

fig.savefig(STAGE5_FIGURES / 'Fig5_C_CalibrationSummary_for_paper.png',
            dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_C_CalibrationSummary_for_paper.pdf',
            bbox_inches='tight')
plt.close()

print("  Saved: Fig5_C_CalibrationSummary_for_paper.png/pdf")
print()

# ============================================================================
# FIG 5C_SUP: DECISION CURVE ANALYSIS (SMALLER, BOLD TEXT, THICKER LINE)
# ============================================================================
print("Generating Fig 5C_sup: Decision curve analysis...")

def compute_net_benefit(y_true, y_pred, threshold):
    """Compute net benefit at a given threshold"""
    N = len(y_true)
    y_pred_binary = (y_pred >= threshold).astype(int)

    TP = ((y_pred_binary == 1) & (y_true == 1)).sum()
    FP = ((y_pred_binary == 1) & (y_true == 0)).sum()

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
        nb_model.append(compute_net_benefit(y_true, y_pred, t))

        if t == 1.0:
            nb_all.append(0.0)
        else:
            nb_all.append(prevalence - (1 - prevalence) * (t / (1 - t)))

        nb_none.append(0.0)

    return np.array(nb_model), np.array(nb_all), np.array(nb_none)

# Compute DCA on pooled test set
thresholds = np.linspace(0.01, 0.50, 50)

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

# Create DCA plot - SMALLER SIZE
fig, ax = plt.subplots(figsize=(5, 3.5))

# Plot curves
ax.plot(thresholds, dca_results['Pooled ERM']['nb_none'],
        'k--', linewidth=1.5, alpha=0.5, label='Treat none')

ax.plot(thresholds, dca_results['Pooled ERM']['nb_all'],
        color='gray', linewidth=1.5, alpha=0.7, label='Treat all')

ax.plot(thresholds, dca_results['Pooled ERM']['nb_model'],
        color='#2E86AB', linewidth=2, label='Pooled ERM')

ax.plot(thresholds, dca_results['DANN']['nb_model'],
        color='#A23B72', linewidth=2, label='DANN')

# Add vertical line at 5% threshold - THICKER LINE
ax.axvline(x=0.05, color='red', linestyle=':', linewidth=2, alpha=0.7)
# BOLD TEXT
ax.text(0.051, 0.10, '5% threshold',
        ha='left', va='top', fontsize=8, fontweight='bold', color='red', alpha=0.9)

ax.set_xlabel('Threshold probability', fontweight='bold', fontsize=10)
ax.set_ylabel('Net benefit', fontweight='bold', fontsize=10)
ax.set_title('Decision Curve Analysis: VA Prediction',
             fontweight='bold', fontsize=11, pad=10)
ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)

# Focused axes ranges
ax.set_xlim([0, 0.3])
ax.set_ylim([-0.01, 0.12])

# Legend below the plot
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22),
         ncol=4, frameon=False, fontsize=8)

plt.tight_layout()
fig.savefig(STAGE5_FIGURES / 'Fig5_C_DCA_sup.png',
            dpi=300, bbox_inches='tight')
fig.savefig(STAGE5_FIGURES / 'Fig5_C_DCA_sup.pdf',
            bbox_inches='tight')
plt.close()

print("  Saved: Fig5_C_DCA_sup.png/pdf")
print()

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 100)
print("ALL STAGE 5 FIGURES REGENERATED WITH IMPROVED STYLING")
print("=" * 100)
print()
print("Changes applied:")
print("  - Fig5_B: Smaller size (5x3.5), bar/legend borders")
print("  - Fig5_C: Smaller size (5x3.5), bar/legend borders")
print("  - Fig5_C_sup: Smaller size (5x3.5), bold '5% threshold', thicker red line")
