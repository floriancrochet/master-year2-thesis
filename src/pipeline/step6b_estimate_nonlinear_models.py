"""
==============================================================================
STEP 6B — Non-Linear Machine Learning Forecasting Models (Random Forest, XGBoost)

Description:
    Estimates univariate and multivariate non-linear decision-tree ensemble models (Random Forest and XGBoost) to forecast the logarithmic realized volatility out-of-sample. Hyperparameters are rigorously tuned via rolling-window time-series cross-validation. Multivariate models incorporate the optimal exogenous predictors selected in Step 5.

Methodology:
    1. Tune hyperparameters for both Random Forest and XGBoost via grid search using a Walk-Forward Rolling Window Cross-Validation without gap (`WalkForwardCV(n_splits=4, inner_train_size=120)`). Hyperparameters are re-tuned every `tune_every=12` rolling steps (annually).
       - Hyperparameter optimization is driven by the asymmetric QLIKE loss function for BOTH RF and XGBoost, maintaining consistency with the evaluation framework and penalizing underestimations of log-volatility. For XGBoost, a custom QLIKE gradient/hessian objective is used directly. For RF, QLIKE is used as the GridSearchCV scoring criterion.
       - The validation process utilizes an exponential decay weighting on CV folds (`w_i ∝ exp(i/n)`) to prioritize recent observations over older ones, adapting to the dynamic nature of financial time-series.
    2. Fit the pure univariate Random Forest (RF) model on the initial training set using historical lags of the dependent variable to forecast HH_Spot_RV_log.
    3. Fit the pure univariate XGBoost model on the initial training set using historical lags of the dependent variable to forecast HH_Spot_RV_log (using the custom QLIKE objective).
    4. Fit the multivariate RF model on the initial training set, concatenating historical lags with the optimal exogenous predictors selected by the regularized regressions. The active predictor set is dynamically updated at each rolling step based on the Step 5 feature selection history. Low-frequency LASSO/EN-RF models use the macro monthly pool (`monthly_lags.parquet`); MIDAS-RF models use the high-frequency MIDAS matrices.
    5. Fit the multivariate XGBoost model on the initial training set, concatenating historical lags with the optimal exogenous predictors selected by the regularized regressions (using the custom QLIKE objective). Same dynamic injection and pool distinction as pt.4.
    6. At each window, store the cross-fitted residuals (smearing factor, Step 7) and the TreeSHAP values of the forecast month (Step 8).
    7. Iteratively re-fit the models and generate pseudo-out-of-sample (POOS) forecasts using a rolling window regression approach over the test set.

Assumptions:
    - Time-series cross-validation strictly respects the temporal ordering of the data to prevent forward-looking data leakage during hyperparameter tuning.
    - The underlying data generating process contains non-linearities and complex interactions that decision-tree ensembles can empirically capture.
    - The rolling window forecasting scheme mimics a real-time out-of-sample predictive environment without look-ahead bias, allowing the non-linear models to adapt to structural breaks.
    - Training windows (168) and tuning frequencies (12) are defined in months, representing approximately 14 years of historical training data with annual model re-calibration.
    - IMPORTANT: A global `.dropna()` is applied prior to any modeling step to ensure fair and rigorous sample-size comparability across models (especially since scikit-learn's RandomForestRegressor cannot handle NaNs natively without imputation).
    - NOTE: Unlike hybrid models, the pure ML models are intentionally provided with the full pool of historical target lags (individual AR lags AND HAR components). This allows the decision trees to perform endogenous feature engineering by selecting the optimal combination of specific daily lags and smoothed averages.

Inputs:
    - Target   : data/final/transformed_variables/target_transformed.parquet  (dependent variable — HH_Spot_RV_log)
    - Data     : data/final/lagged_features/target_lags.parquet                (pre-computed AR/HAR volatility lags)
    - Data     : data/final/lagged_features/monthly_lags.parquet               (macro monthly predictors for LASSO/EN-X pool)
    - Data     : data/final/midas_matrices/*_midas_matrix.parquet              (high-frequency MIDAS matrices for MIDAS-X pool)
    - Features : output/tables/features/*_selected_predictors.csv              (dynamic feature selection history from Step 5)

Outputs:
    # out-of-sample SHAP values and feature values (one row per forecast month)
    - SHAP: output/models/nonlinear_models/shap/*_{shap,feature}_values.parquet

    # cross-fitted residuals (one column per window)
    - Residuals: output/models/nonlinear_models/residuals/*_cv_residuals.csv

    # univariate serialized models (binaries, last window)
    - Models: output/models/nonlinear_models/binaries/rf_univ.joblib
    - Models: output/models/nonlinear_models/binaries/xgboost_univ.joblib
    
    # multivariate serialized models (binaries)
    - Models: output/models/nonlinear_models/binaries/lasso_rf_multi.joblib
    - Models: output/models/nonlinear_models/binaries/en_rf_multi.joblib
    - Models: output/models/nonlinear_models/binaries/midas_lasso_rf_multi.joblib
    - Models: output/models/nonlinear_models/binaries/midas_en_rf_multi.joblib
    - Models: output/models/nonlinear_models/binaries/lasso_xgboost_multi.joblib
    - Models: output/models/nonlinear_models/binaries/en_xgboost_multi.joblib
    - Models: output/models/nonlinear_models/binaries/midas_lasso_xgboost_multi.joblib
    - Models: output/models/nonlinear_models/binaries/midas_en_xgboost_multi.joblib

    # optimal hyperparameters (from Time-Series CV)
    - Parameters: output/models/nonlinear_models/parameters/rf_univ_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/xgboost_univ_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/lasso_rf_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/en_rf_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/midas_lasso_rf_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/midas_en_rf_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/lasso_xgboost_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/en_xgboost_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/midas_lasso_xgboost_multi_optimal_hyperparameters.json
    - Parameters: output/models/nonlinear_models/parameters/midas_en_xgboost_multi_optimal_hyperparameters.json

    # univariate models forecasts
    - Forecasts: output/models/nonlinear_models/forecasts/rf_univ_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/xgboost_univ_forecast.csv
    
    # multivariate models forecasts
    - Forecasts: output/models/nonlinear_models/forecasts/lasso_rf_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/en_rf_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/midas_lasso_rf_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/midas_en_rf_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/lasso_xgboost_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/en_xgboost_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/midas_lasso_xgboost_multi_forecast.csv
    - Forecasts: output/models/nonlinear_models/forecasts/midas_en_xgboost_multi_forecast.csv

    # in-sample residuals (used by Step 6C hybrid models)
    - Residuals: output/models/nonlinear_models/residuals/rf_univ_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/xgboost_univ_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/lasso_rf_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/en_rf_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/midas_lasso_rf_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/midas_en_rf_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/lasso_xgboost_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/en_xgboost_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/midas_lasso_xgboost_multi_residuals.csv
    - Residuals: output/models/nonlinear_models/residuals/midas_en_xgboost_multi_residuals.csv

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step6b_estimate_nonlinear_models.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================
import os
import json
import logging
import gc
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer
import joblib
import warnings

from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row

warnings.filterwarnings("ignore")

# Models are independent: they are estimated in parallel, one process each
N_WORKERS = max(1, min(8, (os.cpu_count() or 1) // 2))

# %% ===========================================================================
# Helper Functions & Cross-Validation
# ==============================================================================

class WalkForwardCV:
    """Standard Walk-Forward Cross-Validation for Time Series without gap.
    
    Uses a rolling window of fixed size for the training set.

    Args:
        n_splits (int): Number of cross-validation splits.
        train_size (int): Size of the rolling training window.
    """
    def __init__(self, n_splits: int = 5, train_size: int = 120):
        """Initializes the WalkForwardCV.

        Args:
            n_splits (int): Number of cross-validation splits. Defaults to 5.
            train_size (int): Size of the rolling training window. Defaults to 120.
        """
        self.n_splits = n_splits
        self.train_size = train_size

    def split(self, X: pd.DataFrame | np.ndarray, y=None, groups=None):
        """Generates indices to split data into training and test set.

        Args:
            X (pd.DataFrame | np.ndarray): Training data, where n_samples is the number of samples.
            y (Optional): The target variable for supervised learning problems.
            groups (Optional): Group labels for the samples used while splitting the dataset into train/test set.

        Yields:
            tuple: (train_indices, test_indices) containing the training and testing sets indices for that split.
        """
        n_samples = len(X)
        indices = np.arange(n_samples)
        
        if n_samples <= self.train_size:
            raise ValueError(f"n_samples ({n_samples}) must be greater than train_size ({self.train_size})")
            
        test_size = (n_samples - self.train_size) // self.n_splits
        
        for i in range(self.n_splits):
            train_start = i * test_size
            train_end = train_start + self.train_size
            test_start = train_end
            test_end = test_start + test_size
            
            # For the last split, include any remainder in the test set
            if i == self.n_splits - 1:
                test_end = n_samples
                
            train_idx = indices[train_start:train_end]
            test_idx = indices[train_end:test_end]
            
            if len(test_idx) > 0:
                yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Returns the number of splitting iterations in the cross-validator.

        Args:
            X (Optional): Always ignored, exists for compatibility.
            y (Optional): Always ignored, exists for compatibility.
            groups (Optional): Always ignored, exists for compatibility.

        Returns:
            int: Returns the number of splitting iterations in the cross-validator.
        """
        return self.n_splits

def qlike_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes QLIKE loss for log-volatility targets.
    
    Since target y is log(RV), variance is exp(y).
    L = exp(y - y_hat) - (y - y_hat) - 1.

    Args:
        y_true (np.ndarray): True log-volatility values.
        y_pred (np.ndarray): Predicted log-volatility values.

    Returns:
        float: Mean QLIKE loss over the samples.
    """
    diff = y_true - y_pred
    # Use np.clip to prevent overflow in exp
    diff = np.clip(diff, -50, 50)
    return np.mean(np.exp(diff) - diff - 1.0)

# Scorer for GridSearchCV. Since we want to minimize loss, greater_is_better=False.
# This means GridSearchCV will negate the scores (lower QLIKE -> higher/less negative score).
qlike_scorer = make_scorer(qlike_loss, greater_is_better=False)


def qlike_xgb_objective(y_true: np.ndarray, y_pred: np.ndarray):
    """Custom QLIKE objective function for XGBoost (log targets).
    
    Computes gradient and hessian for L = exp(y - y_hat) - (y - y_hat) - 1.
    """
    diff = y_true - y_pred
    # Clip to prevent overflow in exp
    diff = np.clip(diff, -50, 50)
    exp_diff = np.exp(diff)
    
    grad = 1.0 - exp_diff
    hess = exp_diff
    
    return grad, hess


def cross_fitted_residuals(model, X: pd.DataFrame, y) -> np.ndarray:
    """Residuals of each observation predicted by a model fitted without it.

    Tree ensembles nearly interpolate their training sample: in-sample residuals are much
    smaller than forecast errors. Five contiguous blocks are held out in turn, all inside the
    training window, so no information posterior to the forecast origin is used.

    Args:
        model: The estimator with its current hyperparameters.
        X (pd.DataFrame): Training features.
        y: Training target.

    Returns:
        np.ndarray: Cross-fitted residuals, in the order of the training sample.
    """
    y = np.asarray(y)
    return y - cross_val_predict(clone(model), X, y, cv=KFold(n_splits=5, shuffle=False))


def shap_row(model, X_test: pd.DataFrame) -> pd.Series:
    """TreeSHAP attribution of a single out-of-sample forecast.

    Args:
        model: The tree ensemble fitted on the window preceding the forecast month.
        X_test (pd.DataFrame): Features of the forecast month (one row).

    Returns:
        pd.Series: SHAP value of each feature.
    """
    import shap  # imported here: the dashboard loads this module without shap installed

    values = np.asarray(shap.TreeExplainer(model).shap_values(X_test)).reshape(-1)
    return pd.Series(values, index=X_test.columns)


def save_oos_shap(dates: list, shap_rows: list, feature_rows: list, out_dir: str, model_name: str) -> None:
    """Save out-of-sample SHAP values and the matching feature values.

    The selected predictors change over time: a feature absent from a window has no SHAP
    value for that month (NaN), i.e. a zero contribution to the forecast.
    """
    os.makedirs(out_dir, exist_ok=True)
    index = pd.Index(pd.to_datetime(dates), name="date")
    for rows, name in ((shap_rows, "shap_values"), (feature_rows, "feature_values")):
        pd.DataFrame(rows).set_axis(index).to_parquet(os.path.join(out_dir, f"{model_name}_{name}.parquet"))


def load_macro_exogenous(data_dir: str) -> pd.DataFrame:
    """Loads low-frequency exogenous predictors.

    Args:
        data_dir (str): Base directory containing the data.

    Returns:
        pd.DataFrame: DataFrame containing the loaded exogenous predictors.
    """
    path_low = os.path.join(data_dir, "final", "lagged_features", "monthly_lags.parquet")
    df_low = pd.read_parquet(path_low)
    return df_low
    
def load_midas_exogenous(data_dir: str) -> pd.DataFrame | None:
    """Loads high-frequency MIDAS predictors.

    Args:
        data_dir (str): Base directory containing the data.

    Returns:
        pd.DataFrame | None: DataFrame containing merged MIDAS matrices, or None if no files exist.
    """
    midas_dir = os.path.join(data_dir, "final", "midas_matrices")
    
    expected_files = [
        "daily_business_midas_matrix.parquet",
        "daily_calendar_midas_matrix.parquet",
        "monthly_midas_matrix.parquet",
        "weekly_midas_matrix.parquet"
    ]
    
    existing_files = [f for f in expected_files if os.path.exists(os.path.join(midas_dir, f))]
    
    if not existing_files:
        return None
        
    # Initialize with first file
    df_exog = pd.read_parquet(os.path.join(midas_dir, existing_files[0]))
    
    # Merge remaining
    for f in existing_files[1:]:
        tmp = pd.read_parquet(os.path.join(midas_dir, f))
        df_exog = pd.merge(df_exog, tmp, on="date", how="outer")
        
    return df_exog

# %% ===========================================================================
# Nested Walk-Forward Optimization & Forecasting
# ==============================================================================

def nested_rolling_forecast(
    df: pd.DataFrame, 
    target_col: str, 
    model_type: str, 
    model_name: str, 
    output_dir: str, 
    train_window: int = 168, 
    tune_every: int = 12,
    sel_feat_df: pd.DataFrame | None = None,
    full_exog_df: pd.DataFrame | None = None,
    report: LogAccumulator | None = None
) -> None:
    """Executes a rolling window POOS forecasting with Nested Walk-Forward CV tuning.
    
    To balance computational feasibility with academic rigor, hyperparameters are
    re-tuned every `tune_every` months (e.g., annually).

    Args:
        df (pd.DataFrame): DataFrame containing features and target.
        target_col (str): Column name of the target variable.
        model_type (str): Type of model ('rf' or 'xgboost').
        model_name (str): Identifier name for saving artifacts.
        output_dir (str): Output directory for saving models, forecasts, and residuals.
        train_window (int): Size of the rolling training window.
        tune_every (int): Frequency (in steps) for hyperparameter tuning.

    Returns:
        None: Saves serialized models, hyperparameters, forecasts, and residuals to the disk.
    """
    log = logging.getLogger(__name__)
    # Ensure data is sorted by date
    df = df.sort_values("date").reset_index(drop=True)
    n_obs = len(df)
    
    # Pre-allocate
    forecasts = []
    best_params_history = []
    residuals_history = []
    
    # Base model instances and grids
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

    # Custom inner CV generator (Rolling window, no gap)
    inner_cv = WalkForwardCV(n_splits=4, train_size=120)
    
    start_idx = 0
    step_idx = 0
    
    cv_residuals_history = []
    shap_rows, feature_rows = [], []
    current_best_params = {}
    
    while start_idx + train_window < n_obs:
        end_idx = start_idx + train_window
        
        train_data = df.iloc[start_idx:end_idx].copy()
        test_data = df.iloc[end_idx:end_idx+1].copy()
        
        test_date = test_data["date"].values[0]
        
        # Dynamic Exogenous Injection
        if sel_feat_df is not None and full_exog_df is not None:
            active_vars = sel_feat_df[sel_feat_df['Window'] == f"Window_{step_idx + 1}"]['Feature'].values
            active_vars = [v for v in active_vars if v != "(Intercept)" and v in full_exog_df.columns]
            
            if len(active_vars) > 0:
                exog_subset = full_exog_df[["date"] + active_vars]
                train_data = pd.merge(train_data, exog_subset, on="date", how="left")
                test_data = pd.merge(test_data, exog_subset, on="date", how="left")
        
        X_train = train_data.drop(columns=["date", target_col])
        y_train = train_data[target_col]
        
        X_test = test_data.drop(columns=["date", target_col])
        y_test = test_data[target_col].values[0]
        
        # Nested Tuning: Re-tune at step 0, and every `tune_every` steps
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
            
            # Manually fit the model on the entire X_train with the best params
            model = clone(base_model).set_params(**current_best_params)
            model.fit(X_train, y_train)
        else:
            # Re-fit with the currently active optimal parameters on the shifted window
            model = clone(base_model).set_params(**current_best_params)
            model.fit(X_train, y_train)
            
        # In-Sample Residuals
        pred_train = model.predict(X_train)
        eps_train = y_train - pred_train
        residuals_history.append(eps_train.values)
        cv_residuals_history.append(cross_fitted_residuals(model, X_train, y_train))
            
        # POOS Forecast
        pred_val = model.predict(X_test)[0]
        shap_rows.append(shap_row(model, X_test))
        feature_rows.append(X_test.iloc[0])
        
        forecasts.append({
            "date": test_data["date"].values[0],
            "True_Value": y_test,
            "Forecast_Value": pred_val
        })
        
        start_idx += 1
        step_idx += 1
        
        gc.collect()

    # --- Exports ---
    forecasts_df = pd.DataFrame(forecasts)
    
    # Export parameters
    params_path = os.path.join(output_dir, "models", "nonlinear_models", "parameters", f"{model_name}_optimal_hyperparameters.json")
    with open(params_path, "w") as f:
        json.dump(best_params_history, f, indent=4)
        
    # Export the model of the last window (most recent estimate)
    model_path = os.path.join(output_dir, "models", "nonlinear_models", "binaries", f"{model_name}.joblib")
    joblib.dump(model, model_path)
    
    # Export forecasts
    forecasts_path = os.path.join(output_dir, "models", "nonlinear_models", "forecasts", f"{model_name}_forecast.csv")
    forecasts_df.to_csv(forecasts_path, index=False)
    
    # Export residuals
    res_df = pd.DataFrame(np.column_stack(residuals_history), 
                          columns=[f"Window_{i+1}" for i in range(len(residuals_history))])
    res_path = os.path.join(output_dir, "models", "nonlinear_models", "residuals", f"{model_name}_residuals.csv")
    res_df.to_csv(res_path, index=False)
    pd.DataFrame(np.column_stack(cv_residuals_history), columns=res_df.columns).to_csv(
        res_path.replace("_residuals.csv", "_cv_residuals.csv"), index=False
    )
    save_oos_shap(forecasts_df["date"].tolist(), shap_rows, feature_rows,
                  os.path.join(output_dir, "models", "nonlinear_models", "shap"), model_name)
    
    if report:
        report.add_record(
            "estimated_models",
            model=model_name,
            model_type=model_type.upper(),
            binary_file=f"{model_name}.joblib",
            forecasts_file=f"{model_name}_forecast.csv",
            residuals_file=f"{model_name}_residuals.csv"
        )
        
def run_model_pipeline(
    base_df: pd.DataFrame, 
    sel_feat_path: str | None, 
    model_type: str, 
    model_name: str, 
    output_dir: str, 
    full_exog_df: pd.DataFrame | None = None,
    report: LogAccumulator | None = None
) -> None:
    """Prepares data and executes the forecasting pipeline for a given model.

    Args:
        base_df (pd.DataFrame): Base DataFrame with targets and lags.
        sel_feat_path (str | None): Path to the CSV with selected features.
        model_type (str): Type of model ('rf' or 'xgboost').
        model_name (str): Name used for saving outputs.
        output_dir (str): Path to the output directory.
        full_exog_df (pd.DataFrame | None): Exogenous variables to subset from.

    Returns:
        None: Orchestrates data preparation and triggers the nested_rolling_forecast.
    """
    df = base_df.copy()
    
    # Strict Omission of NaNs on base lags
    df = df.dropna().reset_index(drop=True)
    
    sel_feat_df = None
    if sel_feat_path and os.path.exists(sel_feat_path) and full_exog_df is not None:
        sel_feat_df = pd.read_csv(sel_feat_path)
    
    nested_rolling_forecast(
        df=df, 
        target_col="HH_Spot_RV_log", 
        model_type=model_type, 
        model_name=model_name, 
        output_dir=output_dir, 
        train_window=168, 
        tune_every=12, # Tune annually
        sel_feat_df=sel_feat_df,
        full_exog_df=full_exog_df,
        report=report
    )

# %% ===========================================================================
# Orchestrator — run_step6b
# ==============================================================================

def run_in_parallel(func, calls: list[tuple], report: LogAccumulator) -> None:
    """Estimate several models in parallel and merge their reports.

    Args:
        func: The model pipeline to run; its last argument is a LogAccumulator.
        calls (list[tuple]): Positional arguments of each call, without the report.
        report (LogAccumulator): Report receiving the records, in the order of `calls`.
    """
    results = joblib.Parallel(n_jobs=N_WORKERS)(
        joblib.delayed(_run_with_report)(func, args) for args in calls
    )
    for records in results:
        for record in records:
            report.add_record("estimated_models", **record)


def _run_with_report(func, args: tuple) -> list[dict]:
    """Run one model pipeline in a worker process and return its report records."""
    warnings.filterwarnings("ignore")
    local_report = LogAccumulator()
    func(*args, local_report)
    return list(local_report.metrics["estimated_models"])


def _print_step6b_report(report: LogAccumulator) -> None:
    print_section_header("STEP 6B — Non-Linear Machine Learning Forecasting Models")
    
    if report.metrics["estimated_models"]:
        print_table_header(
            ["Model Name", "Model Type", "Binary File", "Forecasts File"],
            [30, 15, 30, 30]
        )
        for row in report.metrics["estimated_models"]:
            print_table_row(
                [row["model"], row["model_type"], row["binary_file"], row["forecasts_file"]],
                [30, 15, 30, 30]
            )

def run_step6b(data_dir: str, output_dir: str) -> None:
    """Orchestrates Step 6B: Non-Linear Machine Learning Forecasting Models.

    Args:
        data_dir (str): Directory containing input data.
        output_dir (str): Output directory for models, parameters, and forecasts.

    Returns:
        None: Executes the entire Step 6B pipeline.
    """
    log = logging.getLogger(__name__)
    report = LogAccumulator()
    
    # Create directories
    dirs_to_create = [
        os.path.join(output_dir, "models", "nonlinear_models", "binaries"),
        os.path.join(output_dir, "models", "nonlinear_models", "parameters"),
        os.path.join(output_dir, "models", "nonlinear_models", "forecasts"),
        os.path.join(output_dir, "models", "nonlinear_models", "residuals")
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
    
    
    # Load exogenous pools separately
    macro_exog_df = load_macro_exogenous(data_dir)
    midas_exog_df = load_midas_exogenous(data_dir)
    features_dir = os.path.join(output_dir, "tables", "features")
    
    calls = [
        (df_y_full, None, "rf", "rf_univ", output_dir, None),
        (df_y_full, None, "xgboost", "xgboost_univ", output_dir, None),
    ]
    for ml in ("rf", "xgboost"):
        for selection, pool in (("lasso", macro_exog_df), ("en", macro_exog_df),
                                ("midas_lasso", midas_exog_df), ("midas_en", midas_exog_df)):
            features_path = os.path.join(features_dir, f"{selection}_selected_predictors.csv")
            calls.append((df_y_full, features_path, ml, f"{selection}_{ml}_multi", output_dir, pool))
    run_in_parallel(run_model_pipeline, calls, report)
    
    _print_step6b_report(report)
    log.info("STEP 6B complete.")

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
    
    # Import by module name so that worker processes and saved models resolve the functions
    from pipeline.step6b_estimate_nonlinear_models import run_step6b as run
    run(DATA_DIR, OUTPUT_DIR)
