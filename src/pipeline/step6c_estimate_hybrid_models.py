"""
==============================================================================
STEP 6C — Sequential Hybrid Forecasting Models (Linear + ML)

Description:
    Estimates sequential hybrid models combining linear econometric baselines with non-linear machine learning algorithms (Random Forest and XGBoost) to forecast the logarithmic realized volatility out-of-sample. The ML algorithms are trained to forecast the non-linear residuals extracted from the linear models in Step 6A. The final hybrid forecast is computed as the sum of the linear base forecast and the non-linear residual forecast.

Methodology:
    1. Extract the linear forecasts and the leave-one-out residuals (each month predicted by a model fitted without it, i.e. actual forecast errors rather than in-sample residuals) from the 10 linear econometric models estimated in Step 6A.
    2. Tune hyperparameters for both Random Forest and XGBoost via grid search using Walk-Forward Rolling Window Cross-Validation (`WalkForwardCV(n_splits=4, inner_train_size=120)`). Hyperparameters are re-tuned every `tune_every=12` rolling steps (annually).
       - Hyperparameter optimization on residuals is driven by the asymmetric QLIKE loss function. For logarithmic targets, minimizing QLIKE on the linear residuals is mathematically equivalent to minimizing QLIKE on the final hybrid forecast.
       - The validation process utilizes an exponential decay weighting on CV folds (`w_i ∝ exp(i/n)`) to prioritize recent observations over older ones.
    3. Fit the Random Forest (RF) algorithm on the initial training set to forecast the residual series. Feature spaces are strictly separated by baseline type: for AR baselines, the feature vector comprises the 12 individual monthly AR lags (`lag01m`…`lag12m`); for HAR baselines, the 4 HAR volatility components (`lag01m`, `har03m`, `har06m`, `har12m`). For multivariate baselines (AR-X / HAR-X), the active exogenous predictors from Step 5 are appended dynamically at each rolling window step.
    4. Fit the XGBoost algorithm on the initial training set to forecast the residual series (using the custom QLIKE objective). Same feature space separation and dynamic injection as pt.3.
    5. Iteratively re-fit the models and generate the final pseudo-out-of-sample (POOS) sequential hybrid forecasts using a rolling window regression approach over the test set, by summing the linear model forecast and the non-linear residual forecast.

Assumptions:
    - The residuals extracted from the linear models still contain meaningful non-linear signal or interactions that decision trees can capture.
    - Time-series cross-validation strictly respects the temporal ordering of the data to prevent forward-looking data leakage during hyperparameter tuning.
    - The rolling window forecasting scheme mimics a real-time out-of-sample predictive environment without look-ahead bias, allowing the sequential hybrid models to dynamically adapt to structural breaks.
    - Training windows (168) and tuning frequencies (12) are defined in months, representing approximately 14 years of historical training data with annual model re-calibration.
    - Linear model residuals from Step 6A (R CSV exports) are aligned positionally with the outer rolling window index — no date column is present in the residuals matrix, so correctness relies on strict chronological ordering of both the features DataFrame and the residuals columns.

Inputs:
    - Target   : data/final/transformed_variables/target_transformed.parquet  (dependent variable — HH_Spot_RV_log)
    - Data     : data/final/lagged_features/target_lags.parquet                (pre-computed AR/HAR volatility lags)
    - Data     : data/final/lagged_features/monthly_lags.parquet               (macro monthly predictors for LASSO/EN-X pool)
    - Data     : data/final/midas_matrices/*_midas_matrix.parquet              (high-frequency MIDAS matrices for MIDAS-X pool)
    - Features : output/tables/features/*_selected_predictors.csv              (dynamic feature selection history from Step 5)
    - Residuals: output/models/linear_models/residuals/*.csv                   (leave-one-out residuals from Step 6A, *_cv_residuals.csv — ML training target)
    - Forecasts: output/models/linear_models/forecasts/*.csv                   (POOS linear forecasts from Step 6A — added to ML residual prediction)

Outputs:
    # out-of-sample SHAP values and feature values of the residual layer
    - SHAP: output/models/hybrid_models/shap/*_{shap,feature}_values.parquet

    # cross-fitted residuals (one column per window)
    - Residuals: output/models/hybrid_models/residuals/*_cv_residuals.csv

    # univariate serialized models (binaries, last window)
    - Models: output/models/hybrid_models/binaries/ar_rf.joblib
    - Models: output/models/hybrid_models/binaries/har_rf.joblib
    - Models: output/models/hybrid_models/binaries/ar_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/har_xgboost.joblib

    # multivariate serialized models (binaries)
    - Models: output/models/hybrid_models/binaries/lasso_arx_rf.joblib
    - Models: output/models/hybrid_models/binaries/en_arx_rf.joblib
    - Models: output/models/hybrid_models/binaries/midas_lasso_arx_rf.joblib
    - Models: output/models/hybrid_models/binaries/midas_en_arx_rf.joblib
    - Models: output/models/hybrid_models/binaries/lasso_harx_rf.joblib
    - Models: output/models/hybrid_models/binaries/en_harx_rf.joblib
    - Models: output/models/hybrid_models/binaries/midas_lasso_harx_rf.joblib
    - Models: output/models/hybrid_models/binaries/midas_en_harx_rf.joblib
    - Models: output/models/hybrid_models/binaries/lasso_arx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/en_arx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/midas_lasso_arx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/midas_en_arx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/lasso_harx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/en_harx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/midas_lasso_harx_xgboost.joblib
    - Models: output/models/hybrid_models/binaries/midas_en_harx_xgboost.joblib

    # optimal hyperparameters (from Time-Series CV, re-tuned every 12 steps)
    - Parameters: output/models/hybrid_models/parameters/ar_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/har_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/ar_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/har_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/lasso_arx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/en_arx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_lasso_arx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_en_arx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/lasso_harx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/en_harx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_lasso_harx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_en_harx_rf_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/lasso_arx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/en_arx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_lasso_arx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_en_arx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/lasso_harx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/en_harx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_lasso_harx_xgboost_optimal_hyperparameters.json
    - Parameters: output/models/hybrid_models/parameters/midas_en_harx_xgboost_optimal_hyperparameters.json

    # hybrid model forecasts (linear_forecast + ml_residual_forecast)
    - Forecasts: output/models/hybrid_models/forecasts/ar_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/har_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/ar_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/har_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/lasso_arx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/en_arx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_lasso_arx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_en_arx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/lasso_harx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/en_harx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_lasso_harx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_en_harx_rf_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/lasso_arx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/en_arx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_lasso_arx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_en_arx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/lasso_harx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/en_harx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_lasso_harx_xgboost_forecast.csv
    - Forecasts: output/models/hybrid_models/forecasts/midas_en_harx_xgboost_forecast.csv

    # in-sample residuals of the hybrid model (linear_residual - ml_predicted_residual)
    - Residuals: output/models/hybrid_models/residuals/ar_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/har_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/ar_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/har_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/lasso_arx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/en_arx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_lasso_arx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_en_arx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/lasso_harx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/en_harx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_lasso_harx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_en_harx_rf_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/lasso_arx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/en_arx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_lasso_arx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_en_arx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/lasso_harx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/en_harx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_lasso_harx_xgboost_residuals.csv
    - Residuals: output/models/hybrid_models/residuals/midas_en_harx_xgboost_residuals.csv

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step6c_estimate_hybrid_models.py
==============================================================================
"""

import os
import json
import logging
import gc
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from pipeline.step6b_estimate_nonlinear_models import (  # type: ignore
        WalkForwardCV,
        cross_fitted_residuals,
        load_macro_exogenous,
        load_midas_exogenous,
        qlike_scorer,
        qlike_xgb_objective,
        run_in_parallel,
        save_oos_shap,
        shap_row
    )
from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row

# %% ===========================================================================
# Functions
# ==============================================================================



def nested_hybrid_forecast(
    df: pd.DataFrame, 
    target_col: str, 
    residuals_csv_path: str, 
    linear_forecast_csv_path: str, 
    model_type: str, 
    hybrid_model_name: str, 
    output_dir: str, 
    train_window: int = 168, 
    tune_every: int = 12,
    sel_feat_df: pd.DataFrame | None = None,
    full_exog_df: pd.DataFrame | None = None,
    report: LogAccumulator | None = None
) -> None:
    """Core function for the sequential hybrid forecasting.

    Args:
        df (pd.DataFrame): Features (X) identical to step 6B (and step 6A after NA dropping).
        target_col (str): Target column name.
        residuals_csv_path (str): Leave-one-out residuals from step 6A to serve as the ML Target (y).
        linear_forecast_csv_path (str): POOS Linear Forecasts from step 6A to add to the ML prediction.
        model_type (str): Type of ML model ('rf' or 'xgboost').
        hybrid_model_name (str): Identifier name for saving artifacts.
        output_dir (str): Output directory for saving models, forecasts, and residuals.
        train_window (int): Size of the rolling training window.
        tune_every (int): Frequency (in steps) for hyperparameter tuning.

    Returns:
        None: Saves serialized models, hyperparameters, forecasts, and residuals to the disk.
    """
    log = logging.getLogger(__name__)
    # Sort and re-index
    df = df.sort_values("date").reset_index(drop=True)
    n_obs = len(df)
    
    # 1. Load linear baselines components
    res_df = pd.read_csv(residuals_csv_path)
    lin_fcst_df = pd.read_csv(linear_forecast_csv_path)
    lin_fcst_df['date_str'] = pd.to_datetime(lin_fcst_df['date']).astype(str)
    
    forecasts = []
    best_params_history = []
    residuals_history = []
    
    # 2. Setup Models and grids
    if model_type == "rf":
        base_model = RandomForestRegressor(random_state=42, n_jobs=1)
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 10],
            'min_samples_split': [2, 5],
            'max_features': ['sqrt', 1.0]
        }
    elif model_type == "xgboost":
        base_model = xgb.XGBRegressor(random_state=42, n_jobs=1, objective=qlike_xgb_objective)
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0],
            'reg_lambda': [0, 1]
        }
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    inner_cv = WalkForwardCV(n_splits=4, train_size=120)
    
    start_idx = 0
    step_idx = 0
    
    cv_residuals_history = []
    shap_rows, feature_rows = [], []
    current_best_params = {}
    
    # 3. Outer Rolling Window Loop
    while start_idx + train_window < n_obs:
        end_idx = start_idx + train_window
        
        train_data = df.iloc[start_idx:end_idx].copy()
        test_data = df.iloc[end_idx:end_idx+1].copy()
        test_date_str = pd.to_datetime(test_data["date"].values[0]).strftime('%Y-%m-%d')
        
        # Dynamic Exogenous Injection
        if sel_feat_df is not None and full_exog_df is not None:
            active_vars = sel_feat_df[sel_feat_df['Window'] == f"Window_{step_idx + 1}"]['Feature'].values
            active_vars = [v for v in active_vars if v != "(Intercept)" and v in full_exog_df.columns]
            
            if len(active_vars) > 0:
                exog_subset = full_exog_df[["date"] + active_vars]
                train_data = pd.merge(train_data, exog_subset, on="date", how="left")
                test_data = pd.merge(test_data, exog_subset, on="date", how="left")
        
        # Features X
        X_train = train_data.drop(columns=["date", target_col])
        X_test = test_data.drop(columns=["date", target_col])
        
        # Target y (Linear Model Residual)
        window_col = f"Window_{step_idx + 1}"
        if window_col not in res_df.columns:
            raise ValueError(f"Missing {window_col} in {residuals_csv_path}")
            
        # As confirmed by user, data frames are already perfectly aligned.
        # R export does not contain date columns, so we rely on positional alignment.
        y_train = res_df[window_col].values
        
        # 4. Nested Tuning
        if step_idx % tune_every == 0:
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=list(inner_cv.split(X_train)),
                scoring=qlike_scorer,
                refit=False,
                n_jobs=1
            )
            grid_search.fit(X_train, y_train)
            
            # Apply time decay to find the best params manually
            results = grid_search.cv_results_
            n_splits_cv = inner_cv.get_n_splits()
            
            # Exponential decay weights favoring recent folds
            # This ensures that recent market regimes have a larger influence on 
            # hyperparameter selection, adapting to structural changes in volatility.
            weights = np.exp(np.linspace(0, 1, n_splits_cv))
            weights /= weights.sum()
            
            weighted_scores = np.zeros(len(results['params']))
            for i in range(n_splits_cv):
                weighted_scores += weights[i] * results[f'split{i}_test_score']
                
            # best_idx is the max because greater_is_better=False makes scores negative
            best_idx = np.argmax(weighted_scores)
            current_best_params = results['params'][best_idx]
            best_score = weighted_scores[best_idx]
            
            best_params_history.append({
                "Window": f"Window_{step_idx + 1}",
                "best_params": current_best_params,
                "cv_score": best_score
            })
            
            model = clone(base_model).set_params(**current_best_params)
            model.fit(X_train, y_train)
        else:
            # Re-fit with the currently active optimal parameters on the shifted window
            model = clone(base_model).set_params(**current_best_params)
            model.fit(X_train, y_train)
            
        # In-Sample Residuals of the Hybrid model (linear residual - ML predicted residual)
        pred_train = model.predict(X_train)
        eps_train = y_train - pred_train
        residuals_history.append(eps_train)
        cv_residuals_history.append(cross_fitted_residuals(model, X_train, y_train))
            
        # 5. ML POOS Forecast of the residual
        pred_res = model.predict(X_test)[0]
        shap_rows.append(shap_row(model, X_test))
        feature_rows.append(X_test.iloc[0])
        
        # 6. Fetch Linear POOS Forecast
        lin_row = lin_fcst_df[lin_fcst_df['date_str'].str.startswith(test_date_str)]
        if len(lin_row) == 0:
            raise ValueError(f"Could not find linear forecast for date {test_date_str} in {linear_forecast_csv_path}")
        
        lin_pred = lin_row.iloc[0]['Forecast_Value']
        true_val = lin_row.iloc[0]['True_Value'] # Sanity check: Should match test_data[target_col].values[0]
        
        # 7. Final Hybrid Summation
        hybrid_pred = lin_pred + pred_res
        
        forecasts.append({
            "date": test_date_str,
            "True_Value": true_val,
            "Linear_Forecast": lin_pred,
            "ML_Residual_Forecast": pred_res,
            "Forecast_Value": hybrid_pred
        })
        
        start_idx += 1
        step_idx += 1
        
        gc.collect()

    # --- Exports ---
    forecasts_df = pd.DataFrame(forecasts)
    
    # Export parameters
    params_path = os.path.join(output_dir, "models", "hybrid_models", "parameters", f"{hybrid_model_name}_optimal_hyperparameters.json")
    with open(params_path, "w") as f:
        json.dump(best_params_history, f, indent=4)
        
    # Export the model of the last window (most recent estimate)
    model_path = os.path.join(output_dir, "models", "hybrid_models", "binaries", f"{hybrid_model_name}.joblib")
    joblib.dump(model, model_path)
    
    # Export forecasts
    # Format according to docstring: outputs/models/hybrid_models/forecasts/*_forecast.csv
    forecasts_path = os.path.join(output_dir, "models", "hybrid_models", "forecasts", f"{hybrid_model_name}_forecast.csv")
    forecasts_df.to_csv(forecasts_path, index=False)
    
    # Export residuals
    res_df = pd.DataFrame(np.column_stack(residuals_history), 
                          columns=[f"Window_{i+1}" for i in range(len(residuals_history))])
    res_path = os.path.join(output_dir, "models", "hybrid_models", "residuals", f"{hybrid_model_name}_residuals.csv")
    res_df.to_csv(res_path, index=False)
    pd.DataFrame(np.column_stack(cv_residuals_history), columns=res_df.columns).to_csv(
        res_path.replace("_residuals.csv", "_cv_residuals.csv"), index=False
    )
    save_oos_shap(forecasts_df["date"].tolist(), shap_rows, feature_rows,
                  os.path.join(output_dir, "models", "hybrid_models", "shap"), hybrid_model_name)
    
    if report:
        report.add_record(
            "estimated_models",
            model=hybrid_model_name,
            model_type=model_type.upper(),
            binary_file=f"{hybrid_model_name}.joblib",
            forecasts_file=f"{hybrid_model_name}_forecast.csv",
            residuals_file=f"{hybrid_model_name}_residuals.csv"
        )

def run_hybrid_pipeline(
    base_df: pd.DataFrame, 
    sel_feat_path: str | None, 
    model_type: str, 
    hybrid_model_name: str, 
    base_linear_name: str, 
    output_dir: str, 
    full_exog_df: pd.DataFrame | None = None,
    report: LogAccumulator | None = None
) -> None:
    """Prepares data and executes the sequential hybrid forecasting pipeline.

    Args:
        base_df (pd.DataFrame): Base DataFrame with targets and lags.
        sel_feat_path (str | None): Path to the CSV with selected features.
        model_type (str): Type of model ('rf' or 'xgboost').
        hybrid_model_name (str): Name used for saving hybrid outputs.
        base_linear_name (str): Name of the base linear model to fetch residuals/forecasts.
        output_dir (str): Path to the output directory.
        full_exog_df (pd.DataFrame | None): Exogenous variables to subset from.

    Returns:
        None: Orchestrates data preparation and triggers the nested_hybrid_forecast.
    """
    df = base_df.copy()
    
    # Strict Omission of NaNs for equivalent test sets and RF compatibility
    df = df.dropna().reset_index(drop=True)
    
    sel_feat_df = None
    if sel_feat_path and os.path.exists(sel_feat_path) and full_exog_df is not None:
        sel_feat_df = pd.read_csv(sel_feat_path)
    
    # Paths to linear baselines
    lin_res_path = os.path.join(output_dir, "models", "linear_models", "residuals", f"{base_linear_name}_cv_residuals.csv")
    lin_fcs_path = os.path.join(output_dir, "models", "linear_models", "forecasts", f"{base_linear_name}_forecast.csv")
    
    nested_hybrid_forecast(
        df=df, 
        target_col="HH_Spot_RV_log",
        residuals_csv_path=lin_res_path,
        linear_forecast_csv_path=lin_fcs_path,
        model_type=model_type, 
        hybrid_model_name=hybrid_model_name, 
        output_dir=output_dir, 
        train_window=168, 
        tune_every=12, # Tune annually
        sel_feat_df=sel_feat_df,
        full_exog_df=full_exog_df,
        report=report
    )

# %% ===========================================================================
# Orchestrator — run_step6c
# ==============================================================================

def _print_step6c_report(report: LogAccumulator) -> None:
    print_section_header("STEP 6C — Sequential Hybrid Forecasting Models")
    
    if report.metrics["estimated_models"]:
        print_table_header(
            ["Hybrid Model", "ML Type", "Binary File", "Forecasts File"],
            [30, 10, 30, 30]
        )
        for row in report.metrics["estimated_models"]:
            print_table_row(
                [row["model"], row["model_type"], row["binary_file"], row["forecasts_file"]],
                [30, 10, 30, 30]
            )

def run_step6c(data_dir: str, output_dir: str) -> None:
    """Orchestrates Step 6C: Sequential Hybrid Forecasting Models.

    Args:
        data_dir (str): Directory containing input data.
        output_dir (str): Output directory for models, parameters, and forecasts.

    Returns:
        None: Executes the entire Step 6C pipeline.
    """
    log = logging.getLogger(__name__)
    report = LogAccumulator()
    
    # Create directories
    dirs_to_create = [
        os.path.join(output_dir, "models", "hybrid_models", "binaries"),
        os.path.join(output_dir, "models", "hybrid_models", "parameters"),
        os.path.join(output_dir, "models", "hybrid_models", "forecasts"),
        os.path.join(output_dir, "models", "hybrid_models", "residuals")
    ]
    for d in dirs_to_create:
        os.makedirs(d, exist_ok=True)
        
    # Load base targets
    path_y = os.path.join(data_dir, "final", "transformed_variables", "target_transformed.parquet")
    df_y = pd.read_parquet(path_y)[["date", "HH_Spot_RV_log"]]
    
    # Load target lags
    path_target_lags = os.path.join(data_dir, "final", "lagged_features", "target_lags.parquet")
    df_target_lags = pd.read_parquet(path_target_lags)
    
    df_y_full = pd.merge(df_y, df_target_lags, on="date")
    
    # Strictly separate AR and HAR target lags to maintain theoretical purity
    ar_cols = ["date", "HH_Spot_RV_log"] + [f"HH_Spot_RV_log_lag{str(i).zfill(2)}m" for i in range(1, 13)]
    df_ar = df_y_full[ar_cols]
    
    har_cols = ["date", "HH_Spot_RV_log", "HH_Spot_RV_log_lag01m", "HH_Spot_RV_log_har03m", "HH_Spot_RV_log_har06m", "HH_Spot_RV_log_har12m"]
    df_har = df_y_full[har_cols]
    
    # Load exogenous pools separately
    macro_exog_df = load_macro_exogenous(data_dir)
    midas_exog_df = load_midas_exogenous(data_dir)
    features_dir = os.path.join(output_dir, "tables", "features")
    
    calls = []
    for ml in ("rf", "xgboost"):
        for baseline, base_df in (("ar", df_ar), ("har", df_har)):
            calls.append((base_df, None, ml, f"{baseline}_{ml}", baseline, output_dir, None))
            for selection, pool in (("lasso", macro_exog_df), ("en", macro_exog_df),
                                    ("midas_lasso", midas_exog_df), ("midas_en", midas_exog_df)):
                features_path = os.path.join(features_dir, f"{selection}_selected_predictors.csv")
                linear_name = f"{selection}_{baseline}x"
                calls.append((base_df, features_path, ml, f"{linear_name}_{ml}", linear_name, output_dir, pool))
    run_in_parallel(run_hybrid_pipeline, calls, report)
    
    _print_step6c_report(report)
    log.info("STEP 6C complete.")

# %% ===========================================================================
# Entry point
# ==============================================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    ROOT_DIR = os.getcwd()
    DATA_DIR = os.path.join(ROOT_DIR, "data")
    OUTPUT_DIR = os.path.join(ROOT_DIR, "output")
    
    from pipeline.step6c_estimate_hybrid_models import run_step6c as run
    run(DATA_DIR, OUTPUT_DIR)
