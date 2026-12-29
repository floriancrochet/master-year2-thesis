"""
==============================================================================
STEP 8 — Model Interpretability via TreeSHAP

Description:
    Extracts exact feature attributions from all tree-based models — 10 nonlinear
    models (Random Forest & XGBoost variants) and 20 hybrid models (linear + tree)
    estimated in Steps 6B and 6C respectively — using the TreeSHAP algorithm.
    Also visualizes the linear coefficients of all 10 linear baseline models
    from Step 6A. Computes global feature importance rankings and generates
    high-resolution SHAP summary and dependence plots to interpret directional
    effects and non-linear interactions on the out-of-sample test set.

Methodology:
    1. Visualize parametric linear coefficients from all 10 linear models
       to interpret the direction and magnitude of the regularized linear predictors.
    2. For each of the 30 tree-based models (10 nonlinear + 20 hybrid):
       a. Load the TreeSHAP values stored in Steps 6B and 6C: each forecast month is
          explained by the model estimated on the 168 months preceding it.
       b. Extract global feature importance rankings (mean absolute SHAP values).
       c. Generate SHAP summary plot to analyze directional feature effects.
       d. Generate SHAP dependence plot (top-1 feature by mean absolute SHAP).

Assumptions:
    - The underlying models are decision-tree ensembles, allowing the exact and
      computationally efficient computation of Shapley values via TreeSHAP.
    - SHAP attributions reflect local predictive feature contributions and do not imply
      structural causal relationships.
    - Every explained month is out of the training sample of the model that explains it.
    - A predictor that was not selected in a window contributes zero to that month's forecast.

Inputs:
    - SHAP    : output/models/{nonlinear,hybrid}_models/shap/*_shap_values.parquet
    - SHAP    : output/models/{nonlinear,hybrid}_models/shap/*_feature_values.parquet
    - Fits    : output/models/linear_models/fits/*_fit.csv         (10 linear model fits)

Outputs:
    # Linear coefficient visualizations (10 models × {PDF, PNG} = 20 files)
    - Figures: output/figures/shap/linear_coefficients_{model}.{pdf,png}

    # SHAP outputs per tree-based model (30 models × {CSV + 2 plots × {PDF, PNG}})
    - Metrics: output/tables/metrics/{model}_shap_importance.csv
    - Figures: output/figures/shap/{model}_summary_plot.{pdf,png}
    - Figures: output/figures/shap/{model}_dependence_plot.{pdf,png}

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step8_interpret_best_model.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import logging

from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row

def plot_linear_coefficients(fits_csv: str, output_dir: str, title: str, output_filename: str) -> None:
    """Plots the linear coefficients of the base model.

    Args:
        fits_csv (str): Path to the CSV containing the linear model fits.
        output_dir (str): Path to the output directory.
        title (str): Title of the plot.
        output_filename (str): Name of the output PDF file.

    Returns:
        None: Saves the bar chart as both PDF and PNG.
    """
    df = pd.read_csv(fits_csv)
    df = df[df['Feature'] != '(Intercept)']
    df = df.sort_values(by='Coefficient', key=abs, ascending=True)
    
    plt.figure(figsize=(10, 8))
    colors = ['#1f77b4' if c > 0 else '#d62728' for c in df['Coefficient']]
    plt.barh(df['Feature'], df['Coefficient'], color=colors)
    plt.axvline(0, color='black', linewidth=0.8)
    plt.title(title)
    plt.xlabel('Coefficient Value')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, output_filename), dpi=300)
    png_filename = output_filename.replace('.pdf', '.png')
    plt.savefig(os.path.join(output_dir, png_filename), dpi=300)
    plt.close()

# %% ===========================================================================
# Global Feature Importance — Mean Absolute SHAP Values
# ==============================================================================

def compute_global_importance(features: np.ndarray, shap_values: np.ndarray, metrics_dir: str, model_name: str) -> pd.DataFrame:
    """Extracts and saves global feature importance rankings.

    Args:
        features (np.ndarray): Array of feature names.
        shap_values (np.ndarray): Matrix of computed SHAP values.
        metrics_dir (str): Directory to save the output CSV.
        model_name (str): Name of the model.

    Returns:
        pd.DataFrame: DataFrame containing features sorted by their mean absolute SHAP value.
    """
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    importance_df = pd.DataFrame({
        'Feature': features,
        'Mean_Absolute_SHAP': mean_abs_shap
    }).sort_values(by='Mean_Absolute_SHAP', ascending=False)
    
    importance_df.to_csv(os.path.join(metrics_dir, f"{model_name}_shap_importance.csv"), index=False)
    return importance_df

# %% ===========================================================================
# Directional Feature Effects — SHAP Summary Plots
# ==============================================================================

def generate_shap_summary_plot(shap_values: np.ndarray, X_test: pd.DataFrame, output_dir: str, model_name: str) -> None:
    """Generates the SHAP summary plot to analyze directional feature effects.

    Args:
        shap_values (np.ndarray): Computed SHAP values.
        X_test (pd.DataFrame): Test feature matrix.
        output_dir (str): Directory to save the generated plot.
        model_name (str): Name of the model.

    Returns:
        None: Saves the summary plot as both PDF and PNG.
    """
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig(os.path.join(output_dir, f'{model_name}_summary_plot.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{model_name}_summary_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()

# %% ===========================================================================
# Non-Linear Interactions & Dependencies — SHAP Dependence Plots
# ==============================================================================

def generate_shap_dependence_plot(top_feature: str, shap_values: np.ndarray, X_test: pd.DataFrame, output_dir: str, model_name: str) -> None:
    """Generates the SHAP dependence plot to visualize non-linear partial dependencies.

    Args:
        top_feature (str): Name of the feature to plot.
        shap_values (np.ndarray): Computed SHAP values.
        X_test (pd.DataFrame): Test feature matrix.
        output_dir (str): Directory to save the generated plot.
        model_name (str): Name of the model.

    Returns:
        None: Saves the dependence plot as both PDF and PNG.
    """
    plt.figure(figsize=(8, 6))
    # Months in which the feature was not selected have no value to plot
    known = X_test[top_feature].notna().to_numpy()
    shap.dependence_plot(top_feature, shap_values[known], X_test[known], interaction_index=None, show=False, ax=plt.gca())
    plt.savefig(os.path.join(output_dir, f'{model_name}_dependence_plot.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{model_name}_dependence_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()

# %% ===========================================================================
# Orchestrator — run_step8
# ==============================================================================

def _print_step8_report(report: LogAccumulator) -> None:
    print_section_header("STEP 8 — Model Interpretability via TreeSHAP")
    log = logging.getLogger(__name__)

    log.info("1. Plot linear coefficients for all linear models")
    log.info("2. Load out-of-sample TreeSHAP values of all tree-based models")
    log.info("3. Generate Summary & Dependence Plots")

    if report.metrics["shap_exports"]:
        for row in report.metrics["shap_exports"]:
            log.info(f" → {os.path.basename(row['output_path'])} saved")

def run_step8() -> None:
    """Orchestrates Step 8 pipeline for model interpretability.

    Generates:
        1. Linear coefficient bar charts for all 10 linear models.
        2. TreeSHAP summary & dependence plots for all tree-based models
           (10 nonlinear + 20 hybrid = 30 models).

    Returns:
        None: Runs data reconstruction, SHAP computation, and saves all outputs.
    """
    log = logging.getLogger(__name__)
    report = LogAccumulator()

    data_dir = "data"
    output_dir = "output/figures/shap"
    metrics_dir = "output/tables/metrics"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    # ── 1. Plot Linear Coefficients for ALL linear models ──────────────────
    fits_dir = "output/models/linear_models/fits"
    if os.path.isdir(fits_dir):
        for fit_file in sorted(os.listdir(fits_dir)):
            if not fit_file.endswith("_fit.csv"):
                continue
            model_name = fit_file.replace("_fit.csv", "")
            fits_path = os.path.join(fits_dir, fit_file)
            log.info(f"Plotting linear coefficients: {model_name}")
            try:
                plot_linear_coefficients(
                    fits_path, output_dir,
                    title=f'Linear Coefficients: {model_name}',
                    output_filename=f'linear_coefficients_{model_name}.pdf',
                )
                report.add_record(
                    "shap_exports",
                    export_type=f"Linear Coefficients Plot ({model_name})",
                    output_path=os.path.join(output_dir, f'linear_coefficients_{model_name}.pdf'),
                )
            except Exception as e:
                log.warning(f"Failed to plot coefficients for {model_name}: {e}")

    # ── 2. Iterate over the SHAP values of ALL tree-based models ─────────────────────
    model_dirs = [
        ("output/models/nonlinear_models/shap", "Nonlinear"),
        ("output/models/hybrid_models/shap", "Hybrid"),
    ]

    for model_dir, category in model_dirs:
        if not os.path.isdir(model_dir):
            log.warning(f"Directory not found, skipping: {model_dir}")
            continue

        model_files = sorted(f for f in os.listdir(model_dir) if f.endswith("_shap_values.parquet"))
        log.info(f"Processing {len(model_files)} {category} models from {model_dir}")

        for model_file in model_files:
            model_name = model_file.replace("_shap_values.parquet", "")
            model_path = os.path.join(model_dir, model_file)
            log.info(f"  → {category} model: {model_name}")

            try:
                shap_df = pd.read_parquet(model_path)
                X_test = pd.read_parquet(model_path.replace("_shap_values", "_feature_values"))[shap_df.columns]
                features = shap_df.columns.to_numpy()
                shap_values = shap_df.fillna(0.0).to_numpy()
                importance_df = compute_global_importance(features, shap_values, metrics_dir, model_name)
                report.add_record(
                    "shap_exports",
                    export_type=f"SHAP Importance CSV ({model_name})",
                    output_path=os.path.join(metrics_dir, f"{model_name}_shap_importance.csv"),
                )

                # Summary plot
                generate_shap_summary_plot(shap_values, X_test, output_dir, model_name)
                report.add_record(
                    "shap_exports",
                    export_type=f"SHAP Summary Plot ({model_name})",
                    output_path=os.path.join(output_dir, f'{model_name}_summary_plot.pdf'),
                )

                # Dependence plot (top-1 feature)
                top_feature = importance_df.iloc[0]['Feature']
                generate_shap_dependence_plot(top_feature, shap_values, X_test, output_dir, model_name)
                report.add_record(
                    "shap_exports",
                    export_type=f"SHAP Dependence Plot ({model_name})",
                    output_path=os.path.join(output_dir, f'{model_name}_dependence_plot.pdf'),
                )

                log.info(f"  ✓ {model_name}: summary + dependence plots saved")

            except Exception as e:
                raise RuntimeError(f"SHAP outputs failed for {model_name}") from e

    _print_step8_report(report)
    log.info("STEP 8 complete.")

# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    run_step8()
