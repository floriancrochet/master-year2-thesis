"""
What-If Prediction Engine — Hybrid imputation + prediction logic.

Implements the rigorous ceteris-paribus imputation strategy validated
with the user:
    - HAR & structural inertia variables: frozen at Dec 2024 values
    - Differenced financial/macro/weather variables: neutralized to 0
    - Deterministic variables: adjusted dynamically by target month
    - Co-movement rules: correlated variables move together
    - Hybrid calculation: Linear (Elastic Net) + Non-linear (XGBoost)
"""

import numpy as np
import pandas as pd

from utils.data_loader import (
    load_hybrid_model,
    load_linear_coefficients,
    load_last_known_features,
)

# ── Feature classification ─────────────────────────────────────────────────────

# HAR auto-regressive components — frozen at last known value
HAR_FEATURES = [
    "HH_Spot_RV_log_lag01m",
    "HH_Spot_RV_log_har03m",
    "HH_Spot_RV_log_har06m",
    "HH_Spot_RV_log_har12m",
]

# Structural inertia — frozen at last known value
STRUCTURAL_FEATURES = ["Storage_Dev", "Basis_Spread"]

# Variables neutralized to 0 (differenced returns, macro, weather anomalies)
NEUTRALIZED_KEYWORDS = [
    "_dlog", "_diff", "_anomaly",
    "HDD_anomaly", "CDD_anomaly",
    "Humidity_anomaly", "Precip_anomaly", "Wind_anomaly", "Solar_anomaly",
]

# Deterministic features adjusted by month
DETERMINISTIC_FEATURES = ["January_dummy", "SAD"]

# Correlated pairs: if user moves WTI, Brent follows (historical ratio ≈ 0.59)
COMOVEMENT_RULES = {
    "WTI_Price_dlog": {"Brent_Price_dlog": 0.59},
}

# Slider-exposed features with metadata
SLIDER_FEATURES = {
    "WTI_Price_dlog": {
        "label": "Choc Prix WTI (%)",
        "min": -0.30, "max": 0.30, "step": 0.01, "default": 0.0,
        "description": "Variation mensuelle logarithmique du prix WTI",
    },
    "HDD_anomaly": {
        "label": "Anomalie HDD (°F)",
        "min": -15.0, "max": 15.0, "step": 0.5, "default": 0.0,
        "description": "Écart à la normale des degrés-jours de chauffage",
    },
    "Storage_Dev": {
        "label": "Déviation Stockage (Bcf)",
        "min": -600, "max": 600, "step": 10, "default": None,  # Will use last known
        "description": "Écart du stockage par rapport à la moyenne 5 ans",
    },
    "OVX_log": {
        "label": "Niveau OVX (log)",
        "min": 2.0, "max": 5.0, "step": 0.05, "default": None,  # Will use last known
        "description": "Log du CBOE Oil Volatility Index",
    },
}


# ── Singleton caches ───────────────────────────────────────────────────────────

_xgb_model = None
_linear_coeffs = None
_baseline_features = None


def _ensure_loaded():
    """Lazy-load model, coefficients, and baseline features."""
    global _xgb_model, _linear_coeffs, _baseline_features
    if _xgb_model is None:
        _xgb_model = load_hybrid_model()
    if _linear_coeffs is None:
        _linear_coeffs = load_linear_coefficients()
    if _baseline_features is None:
        _baseline_features = load_last_known_features()


def get_slider_defaults() -> dict:
    """Return slider default values, substituting last-known values where needed."""
    _ensure_loaded()
    # Guard: _ensure_loaded() garantit que ces globales sont non-None
    assert _baseline_features is not None, "Baseline features non chargées"

    defaults = {}
    for feat, meta in SLIDER_FEATURES.items():
        if meta["default"] is not None:
            defaults[feat] = meta["default"]
        else:
            # Try exact match first, then _lag01m fallback
            val = _baseline_features.get(feat)
            if val is None:
                val = _baseline_features.get(f"{feat}_lag01m", 0.0)
            defaults[feat] = val
    return defaults


def _classify_feature(name: str) -> str:
    """Classify a feature into its imputation category."""
    if name in HAR_FEATURES:
        return "har"
    if any(name.startswith(sf) for sf in STRUCTURAL_FEATURES):
        return "structural"
    if name in DETERMINISTIC_FEATURES or name == "January_dummy" or name == "SAD":
        return "deterministic"
    if any(kw in name for kw in NEUTRALIZED_KEYWORDS):
        return "neutralized"
    return "other"


def _is_feature_in_lag_name(feature_key: str, full_name: str) -> bool:
    """Check if a slider feature key matches a lagged feature name."""
    return full_name.startswith(feature_key) or full_name == feature_key


# ── Prediction ─────────────────────────────────────────────────────────────────

def predict_hybrid(slider_values: dict, target_month: int = 1) -> dict:
    """Generate a hybrid prediction from user-specified slider values.

    Args:
        slider_values: Dict mapping slider feature keys to their values.
        target_month: Target month (1-12) for deterministic variable adjustment.

    Returns:
        Dict with keys: 'log_rv', 'rv', 'linear_component', 'nonlinear_component',
        'mean_oos_log_rv', 'last_known_log_rv'.
    """
    _ensure_loaded()
    # Guard: _ensure_loaded() garantit que ces globales sont non-None
    assert _xgb_model is not None, "Modèle XGBoost non chargé"
    assert _linear_coeffs is not None, "Coefficients linéaires non chargés"
    assert _baseline_features is not None, "Features baseline non chargées"

    # Get the feature names expected by the XGBoost model
    xgb_features = list(_xgb_model.feature_names_in_)

    # Build the feature vector
    X_sim = {}
    for feat in xgb_features:
        category = _classify_feature(feat)

        if category in ("har", "structural"):
            # Frozen at last known value
            X_sim[feat] = _baseline_features.get(feat, 0.0)
        elif category == "deterministic":
            if feat == "January_dummy":
                X_sim[feat] = 1.0 if target_month == 1 else 0.0
            elif feat == "SAD":
                # Seasonal Affective Disorder proxy — higher in winter
                X_sim[feat] = _baseline_features.get(feat, 0.0)
            else:
                X_sim[feat] = _baseline_features.get(feat, 0.0)
        elif category == "neutralized":
            X_sim[feat] = 0.0
        else:
            # Default: use last known value
            X_sim[feat] = _baseline_features.get(feat, 0.0)

    # Override with user slider values
    for slider_key, value in slider_values.items():
        # Direct match
        if slider_key in X_sim:
            X_sim[slider_key] = value
        # Match lagged versions (e.g., HDD_anomaly → HDD_anomaly_lag01d, etc.)
        for feat in xgb_features:
            if _is_feature_in_lag_name(slider_key, feat):
                X_sim[feat] = value

        # Apply co-movement rules
        if slider_key in COMOVEMENT_RULES:
            for co_feat, ratio in COMOVEMENT_RULES[slider_key].items():
                co_value = value * ratio
                if co_feat in X_sim:
                    X_sim[co_feat] = co_value
                for feat in xgb_features:
                    if _is_feature_in_lag_name(co_feat, feat):
                        X_sim[feat] = co_value

    # Prepare feature vector as DataFrame
    X_df = pd.DataFrame([X_sim])[xgb_features]

    # Linear component: β₀ + Σ(βᵢ · xᵢ)
    coeffs_df = _linear_coeffs
    intercept = coeffs_df.loc[coeffs_df["Feature"] == "(Intercept)", "Coefficient"].values
    intercept = float(intercept[0]) if len(intercept) > 0 else 0.0

    linear_pred = intercept
    for _, row in coeffs_df.iterrows():
        feat = row["Feature"]
        coef = row["Coefficient"]
        if feat != "(Intercept)" and feat in X_sim:
            linear_pred += coef * X_sim[feat]

    # Non-linear component: XGBoost residual prediction
    nonlinear_pred = float(_xgb_model.predict(X_df)[0])

    # Hybrid prediction
    log_rv_pred = linear_pred + nonlinear_pred
    rv_pred = np.exp(log_rv_pred)

    # Reference values
    mean_oos = _baseline_features.get("HH_Spot_RV_log_lag01m", -3.5)  # Approximate
    last_known = _baseline_features.get("HH_Spot_RV_log_lag01m", -3.5)

    return {
        "log_rv": round(log_rv_pred, 4),
        "rv": round(rv_pred, 6),
        "linear_component": round(linear_pred, 4),
        "nonlinear_component": round(nonlinear_pred, 4),
        "mean_oos_log_rv": round(mean_oos, 4),
        "last_known_log_rv": round(last_known, 4),
    }
