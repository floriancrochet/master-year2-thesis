"""
Centralized data loading utilities for the Dashboard.

All functions return pandas DataFrames or Python objects ready for
consumption by the page callbacks. Data is loaded once at import time
where possible (module-level caching) or on-demand via function calls.
"""

import os
import glob
import sys
import pandas as pd
import joblib
import numpy as np

# ── Base paths (relative to the project root) ─────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "final")
_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")

# Add src/ to sys.path so joblib can unpickle models referencing 'pipeline' modules
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
_METRICS_DIR = os.path.join(_OUTPUT_DIR, "tables", "metrics")
_STATS_DIR = os.path.join(_OUTPUT_DIR, "tables", "statistics")
_SHAP_DIR = os.path.join(_OUTPUT_DIR, "figures", "shap")

_LINEAR_FCST = os.path.join(_OUTPUT_DIR, "models", "linear_models", "forecasts")
_NONLINEAR_FCST = os.path.join(_OUTPUT_DIR, "models", "nonlinear_models", "forecasts")
_HYBRID_FCST = os.path.join(_OUTPUT_DIR, "models", "hybrid_models", "forecasts")

_LINEAR_FITS = os.path.join(_OUTPUT_DIR, "models", "linear_models", "fits")
_HYBRID_BIN = os.path.join(_OUTPUT_DIR, "models", "hybrid_models", "binaries")


# ── Target series ──────────────────────────────────────────────────────────────

def load_target() -> pd.DataFrame:
    """Load the monthly target series (date + log-RV).

    Returns:
        DataFrame with columns ['date', 'HH_Spot_RV_log'] and a computed 'RV' column.
    """
    path = os.path.join(_DATA_DIR, "transformed_variables", "target_transformed.parquet")
    df = pd.read_parquet(path)[["date", "HH_Spot_RV_log"]]
    df["date"] = pd.to_datetime(df["date"])
    df["RV"] = np.exp(df["HH_Spot_RV_log"])
    return df.sort_values("date").reset_index(drop=True)


# ── Correlation matrices ───────────────────────────────────────────────────────

_CORR_FREQ_MAP = {
    "Mensuelle": "monthly",
    "Business": "daily_business",
    "Calendaire": "daily_calendar",
}

def load_correlation_matrix(freq_label: str) -> pd.DataFrame:
    """Load a pre-computed correlation matrix for the given frequency.

    Args:
        freq_label: One of 'Mensuelle', 'Business', 'Calendaire'.

    Returns:
        Square DataFrame with Variable names as index and columns.
    """
    freq_key = _CORR_FREQ_MAP.get(freq_label, freq_label)
    path = os.path.join(_STATS_DIR, f"{freq_key}_correlation_matrix.csv")
    df = pd.read_csv(path)
    df = df.set_index("Variable")
    return df


# ── Metrics tables ─────────────────────────────────────────────────────────────

def load_metrics() -> pd.DataFrame:
    """Load and merge all evaluation metric CSVs into one DataFrame.

    Returns:
        DataFrame indexed by Model with columns for each metric.
    """
    files = {
        "qlike": "qlike.csv",
        "mse": "mse.csv",
        "r2oos": "r2oos.csv",
        "mcs": "mcs.csv",
        "economic_utility": "economic_utility.csv",
    }
    merged = None
    for key, fname in files.items():
        path = os.path.join(_METRICS_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            if merged is None:
                merged = df
            else:
                merged = pd.merge(merged, df, on="Model", how="outer")
    return merged if merged is not None else pd.DataFrame()


# ── Forecast series ────────────────────────────────────────────────────────────

def _scan_forecast_dir(directory: str) -> dict:
    """Scan a forecasts directory and return {model_name: filepath}."""
    result = {}
    if not os.path.isdir(directory):
        return result
    for f in sorted(os.listdir(directory)):
        if f.endswith("_forecast.csv"):
            model_name = f.replace("_forecast.csv", "")
            result[model_name] = os.path.join(directory, f)
    return result


def load_all_forecast_models() -> list:
    """Return a sorted list of all available model names across the 3 forecast directories."""
    models = set()
    for d in [_LINEAR_FCST, _NONLINEAR_FCST, _HYBRID_FCST]:
        models.update(_scan_forecast_dir(d).keys())
    return sorted(models)


def _find_forecast_path(model_name: str) -> str | None:
    """Locate the forecast CSV for a given model name."""
    for d in [_LINEAR_FCST, _NONLINEAR_FCST, _HYBRID_FCST]:
        path = os.path.join(d, f"{model_name}_forecast.csv")
        if os.path.exists(path):
            return path
    return None


def load_forecast(model_name: str) -> pd.DataFrame | None:
    """Load the forecast CSV for a single model.

    Returns:
        DataFrame with columns ['date', 'True_Value', 'Forecast_Value'] or None.
    """
    path = _find_forecast_path(model_name)
    if path is None:
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    # Hybrid forecasts have extra columns; normalize to common schema
    if "Forecast_Value" not in df.columns and "Linear_Forecast" in df.columns:
        df["Forecast_Value"] = df.get("Forecast_Value", df["Linear_Forecast"])
    return df[["date", "True_Value", "Forecast_Value"]].sort_values("date").reset_index(drop=True)


# ── Model display name formatting ──────────────────────────────────────────────

def _format_prefix(prefix: str) -> str:
    """Format a linear model prefix slug into a human-readable name.

    Examples:
        'midas_en_harx' → 'MIDAS-EN-HAR-X'
        'lasso_arx'     → 'LASSO-AR-X'
        'ar'            → 'AR'
    """
    parts = prefix.split("_")
    has_midas = parts[0] == "midas" if parts else False
    if has_midas:
        parts = parts[1:]

    _map = {
        "en": "EN", "lasso": "LASSO",
        "arx": "AR-X", "harx": "HAR-X",
        "ar": "AR", "har": "HAR",
    }
    formatted = [_map.get(p, p.upper()) for p in parts]
    result = "-".join(formatted) if formatted else prefix.upper()
    return f"MIDAS-{result}" if has_midas else result


def format_model_display_name(slug: str) -> str:
    """Convert a model slug to a human-readable display name.

    Handles hybrid models (linear + tree), nonlinear multivariate/univariate
    models, pure linear models, and legacy naming conventions.

    Examples:
        'midas_en_harx_xgboost' → 'MIDAS-EN-HAR-X + XGBoost'
        'rf_univ'               → 'RF Univarié'
        'en_rf_multi'           → 'EN + RF Multivarié'
        'lasso_arx'             → 'LASSO-AR-X'
    """
    # Legacy names
    if slug == "hybrid_xgboost":
        return "Hybride XGBoost (legacy)"

    # Univariate models: *_univ
    if slug.endswith("_univ"):
        tree = slug.replace("_univ", "").upper()
        return f"{tree} Univarié"

    # Nonlinear multivariate models: {prefix}_{tree}_multi
    if slug.endswith("_multi"):
        base = slug[:-6]
        for tree_suffix, tree_label in [("_xgboost", "XGBoost"), ("_rf", "RF")]:
            if tree_suffix in base:
                prefix = base.split(tree_suffix)[0]
                return f"{_format_prefix(prefix)} + {tree_label} Multivarié"

    # Hybrid models: {linear}_{tree}
    for tree_suffix, tree_label in [("_xgboost", "XGBoost"), ("_rf", "RF")]:
        if slug.endswith(tree_suffix):
            linear_part = slug[: -len(tree_suffix)]
            return f"{_format_prefix(linear_part)} + {tree_label}"

    # Pure linear models
    return _format_prefix(slug)


# ── SHAP images ────────────────────────────────────────────────────────────────

def load_shap_images() -> dict[str, str]:
    """Return a dict of {display_name: absolute_path} for SHAP summary/dependence PNGs.

    Excludes ``linear_coefficients_*`` files (served by the Linear tab).
    Falls back to PDF if no PNG exists yet.
    """
    images: dict[str, str] = {}
    if not os.path.isdir(_SHAP_DIR):
        return images

    def _make_display_name(basename_no_ext: str) -> str:
        """Parse filename into 'Model Name — Plot Type'."""
        for suffix, label in [("_summary_plot", "Summary Plot"), ("_dependence_plot", "Dependence Plot")]:
            if basename_no_ext.endswith(suffix):
                model_slug = basename_no_ext[: -len(suffix)]
                return f"{format_model_display_name(model_slug)} — {label}"
        return basename_no_ext.replace("_", " ").title()

    for f in sorted(os.listdir(_SHAP_DIR)):
        if not f.endswith(".png"):
            continue
        if f.startswith("linear_coefficients_"):
            continue  # served by the Linear tab
        name = _make_display_name(f.replace(".png", ""))
        images[name] = os.path.join(_SHAP_DIR, f)

    # Fallback to PDF if no PNG found
    if not images:
        for f in sorted(os.listdir(_SHAP_DIR)):
            if not f.endswith(".pdf") or f.startswith("linear_coefficients_"):
                continue
            name = _make_display_name(f.replace(".pdf", ""))
            images[name] = os.path.join(_SHAP_DIR, f)

    return images


# ── Model binaries & linear coefficients ───────────────────────────────────────

def load_hybrid_model():
    """Load the serialized MIDAS-EN-HAR-X-XGBoost model from Joblib."""
    path = os.path.join(_HYBRID_BIN, "midas_en_harx_xgboost.joblib")
    return joblib.load(path)


def load_linear_coefficients() -> pd.DataFrame:
    """Load the Elastic Net coefficients of the MIDAS-EN-HAR-X linear base model."""
    path = os.path.join(_LINEAR_FITS, "midas_en_harx_fit.csv")
    return pd.read_csv(path)


def load_all_linear_fits() -> dict[str, pd.DataFrame]:
    """Load all linear model fit CSVs from ``output/models/linear_models/fits/``.

    Returns:
        Dict mapping model slug to DataFrame with columns ['Feature', 'Coefficient'].
    """
    fits: dict[str, pd.DataFrame] = {}
    if not os.path.isdir(_LINEAR_FITS):
        return fits
    for f in sorted(os.listdir(_LINEAR_FITS)):
        if f.endswith("_fit.csv"):
            model_slug = f.replace("_fit.csv", "")
            fits[model_slug] = pd.read_csv(os.path.join(_LINEAR_FITS, f))
    return fits


# ── Last known feature vector (for What-If simulator) ──────────────────────────

def load_last_known_features() -> dict:
    """Load the last temporal row of each feature source (December 2024).

    Returns:
        Dict mapping feature names to their last known value.
    """
    features = {}

    # Target lags (HAR components)
    target_lags = pd.read_parquet(os.path.join(_DATA_DIR, "lagged_features", "target_lags.parquet"))
    target_lags["date"] = pd.to_datetime(target_lags["date"])
    last_row = target_lags.sort_values("date").iloc[-1]
    for col in target_lags.columns:
        if col != "date":
            features[col] = float(last_row[col])

    # Monthly macro lags
    monthly_lags = pd.read_parquet(os.path.join(_DATA_DIR, "lagged_features", "monthly_lags.parquet"))
    monthly_lags["date"] = pd.to_datetime(monthly_lags["date"])
    last_row = monthly_lags.sort_values("date").iloc[-1]
    for col in monthly_lags.columns:
        if col != "date":
            features[col] = float(last_row[col])

    return features
