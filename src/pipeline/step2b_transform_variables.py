"""
==============================================================================
STEP 2B — Transformations for Exogenous Variables X

Description:
    Applies statistical transformations (differencing, logarithms, returns)
    to consolidated variables in order to induce stationarity, making them
    suitable for predictive modeling. Also applies log-transform to the
    dependent variable (HH_Spot_RV).

Methodology:
    1. Read consolidated datasets for each frequency.
    2. Apply the transformations using the associated codes (tcode)
    3. Truncate the datasets to 1997-01-01.
    4. Winsorize extreme outliers to stabilize models.

Assumptions:
    - Target variable HH_Spot_RV is strictly positive to allow log(HH_Spot_RV).
    - Transformation codes are adequate to induce stationarity.

Inputs:
    - Data   : data/interim/variables/*.parquet
    - Config : VARIABLE_REGISTRY in metadata.py

Outputs:
    - Data   : data/final/transformed_variables/*_transformed.parquet (One DataFrame per frequency)
    - Tables : output/tables/variable_dictionary.csv

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step2b_transform_variables.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging

import numpy as np
import pandas as pd
from core_py.analytics.metadata import VARIABLE_REGISTRY
from core_py.analytics.metrics import TCODE_MAP, apply_tcode, winsorize_series_realtime
from core_py.config import (
    DATA_TRANSFORMED_DIR,
    DATA_VARIABLES_DIR,
    DATA_FEATURES_DIR,
    INITIAL_TRAIN_END,
    START_DATE,
)
from core_py.infra.io_utils import load_parquet
from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row

log = logging.getLogger(__name__)


# %% ===========================================================================
# Apply All Transformations
# ==============================================================================


def apply_all_transformations(df: pd.DataFrame, report: LogAccumulator) -> pd.DataFrame:
    """
    Apply transformation codes to every column in the monthly database.
    """
    result = pd.DataFrame(index=df.index)
    
    for col in df.columns:
        if col == "HH_Spot_RV":
            result["HH_Spot_RV_log"] = np.log(df[col].dropna())
            report.add_record("apply", var_name="HH_Spot_RV_log", tcode="4")
            continue
            
        base_col = col
        if col.endswith("_monthly") and col not in VARIABLE_REGISTRY:
            base_col = col.replace("_monthly", "")
            
        cfg = VARIABLE_REGISTRY.get(base_col)
        if cfg is None:
            result[col] = df[col]
            continue
            
        tcode = cfg.tcode
        source = cfg.group
        
        # Apply the transformation
        if tcode == 1:
            transformed = df[col]
        else:
            transformed = apply_tcode(df[col], tcode)
            
        # Determine the name based on the transformation
        suffix_map = {2: "_diff", 3: "_ddiff", 4: "_log", 5: "_dlog", 6: "_ddlog", 7: "_pct"}
        suffix = suffix_map.get(tcode, "")
        new_col = f"{base_col}{suffix}"
        
        result[new_col] = transformed
        
        report.add_record("apply", var_name=new_col, tcode=str(tcode))
        
    return result

def finalize_transformed_database(
    df: pd.DataFrame,
    report: LogAccumulator,
    freq_label: str,
    winsorize_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Finalise the transformed database:
      1. Winsorise specified columns at [1%, 99%], with real-time (expanding) quantiles.
      2. Drop rows with no HH_Spot_RV_log observation.
      3. Drop columns that are entirely NaN.
      4. Log a warning for any column with > 5 % missing values.

    Args:
        df (pd.DataFrame): The transformed monthly database.
        winsorize_cols (list[str] | None, optional): Columns to winsorise. Defaults to None.

    Returns:
        pd.DataFrame: The clean, finalised database.
    """
    

    if winsorize_cols:
        for col in winsorize_cols:
            if col in df.columns:
                df[col] = winsorize_series_realtime(df[col], INITIAL_TRAIN_END)
                report.add_record("winsorize", f" → {col} winsorised")

    # Drop rows without the dependent variable
    if "HH_Spot_RV_log" in df.columns:
        df = df.dropna(subset=["HH_Spot_RV_log"])

    # Drop entirely empty columns
    empty_cols = df.columns[df.isna().all()].tolist()
    if empty_cols:
        report.add_record("winsorize", f" → Dropping all-NaN columns: {empty_cols}")
        df = df.drop(columns=empty_cols)

    # Warn about high-NaN columns (> 5 %)
    nan_share = df.isna().mean()
    high_nan = nan_share[nan_share > 0.05].sort_values(ascending=False)
    if not high_nan.empty:
        report.add_record("winsorize", " → Columns with > 5 %% missing values:")
        for col, share in high_nan.items():
            report.add_record("winsorize", f"    {col}: {share:.1%}")

    report.add_record("verify", f" → {freq_label} : {df.shape[0]} lignes, {df.shape[1]} colonnes, {df.isna().sum().sum()} NaNs restants")
    return df

from pathlib import Path

# %% ===========================================================================
# Orchestrator — run_step2b
# ==============================================================================

def build_lagged_features(df_t: pd.DataFrame, df_m: pd.DataFrame, report: LogAccumulator) -> None:
    """Build lagged features for target and monthly exogenous variables based on economic literature."""
    log.info("6. Building lagged features for target and monthly datasets...")
    out_dir = Path("data/final/lagged_features")
    out_dir.mkdir(parents=True, exist_ok=True)

    # TARGET
    if "date" in df_t.columns:
        df_t = df_t.set_index("date")
    
    target_col = df_t.columns[0]
    df_lags = pd.DataFrame(index=df_t.index)
    for i in range(1, 13):
        df_lags[f"{target_col}_lag{i:02d}m"] = df_t[target_col].shift(i)
    
    df_lags[f"{target_col}_har03m"] = df_lags[[f"{target_col}_lag{i:02d}m" for i in range(1, 4)]].mean(axis=1)
    df_lags[f"{target_col}_har06m"] = df_lags[[f"{target_col}_lag{i:02d}m" for i in range(1, 7)]].mean(axis=1)
    df_lags[f"{target_col}_har12m"] = df_lags[[f"{target_col}_lag{i:02d}m" for i in range(1, 13)]].mean(axis=1)
    
    df_lags = df_lags.reset_index()
    if "date" in df_lags.columns:
        df_lags["date"] = pd.to_datetime(df_lags["date"]).dt.date
        
    # Truncate at save
    start_ts = pd.to_datetime(START_DATE).date()
    if "date" in df_lags.columns:
        df_lags_export = df_lags[df_lags["date"] >= start_ts]
    else:
        df_lags_export = df_lags.copy()
        
    df_lags_export.to_parquet(out_dir / "target_lags.parquet", index=False)
    report.add_record("features", var_name="target_lags", path="data/final/lagged_features/target_lags.parquet")

    # MONTHLY EXOGENOUS
    if "date" in df_m.columns:
        df_m = df_m.set_index("date")
    
    df_out_dict = {}
    for col in df_m.columns:
        group = "Unknown"
        delay = 0
        sorted_vars = sorted(VARIABLE_REGISTRY.keys(), key=len, reverse=True)
        for var in sorted_vars:
            if col.startswith(var):
                group = VARIABLE_REGISTRY[var].group
                delay = VARIABLE_REGISTRY[var].publication_delay
                break
        
        if group == "Behavioral":
            horizon = 0
        elif group == "Weather":
            horizon = 3
        elif group in ["Energy", "Financial", "Volatility"]:
            horizon = 6
        elif group in ["Macro", "Uncertainty"]:
            horizon = 12
        else:
            horizon = 1
            
        if horizon == 0:
            df_out_dict[col] = df_m[col]
        else:
            # Lags not yet published at the end of month t-1 are excluded: with a one-month
            # delay, the most recent usable observation refers to month t-2 (lag02m).
            for i in range(1 + delay, horizon + 1):
                df_out_dict[f"{col}_lag{i:02d}m"] = df_m[col].shift(i)
                
    df_out = pd.DataFrame(df_out_dict, index=df_m.index)
    df_out = df_out.reset_index()
    if "date" in df_out.columns:
        df_out["date"] = pd.to_datetime(df_out["date"]).dt.date
        
    # Truncate at save
    start_ts = pd.to_datetime(START_DATE).date()
    if "date" in df_out.columns:
        df_out_export = df_out[df_out["date"] >= start_ts]
    else:
        df_out_export = df_out.copy()
        
    df_out_export.to_parquet(out_dir / "monthly_lags.parquet", index=False)
    report.add_record("features", var_name="monthly_lags", path="data/final/lagged_features/monthly_lags.parquet")



def _print_step2b_report(report: LogAccumulator):
    log.info("=" * 65)
    log.info("STEP 2B — Stationarity Transformations (FRED-MD) & Winsorization")
    log.info("=" * 65)
    log.info("1. Read consolidated datasets for each frequency.")
    for msg in report.metrics["read"]:
        log.info(msg)
    log.info("2. Apply the transformations using the associated codes (tcode)")
    if report.metrics["apply"]:
        print_table_header(["Variable", "TCode"], [40, 10])
        for msg in report.metrics["apply"]:
            if isinstance(msg, dict):
                print_table_row([msg.get("var_name", ""), msg.get("tcode", "")], [40, 10])
            else:
                log.info(msg)
    log.info("3. Truncate the datasets to 1997-01-01.")
    for msg in report.metrics["truncate"]:
        log.info(msg)
    log.info("4. Winsorize extreme outliers to stabilize models.")
    for msg in report.metrics["winsorize"]:
        log.info(msg)
    log.info("5. Save stationary datasets.")
    for msg in report.metrics["saved"]:
        log.info(msg)
    log.info("6. Build Lagged Features.")
    for msg in report.metrics["features"]:
        if isinstance(msg, dict):
            log.info(f" → {msg.get('var_name')} saved to {msg.get('path')}")
        else:
            log.info(msg)
    log.info("7. Export variable dictionary with all metadata.")
    log.info("  → variable_dictionary.csv exported")
    log.info("STEP 2B complete.")


# %% ===========================================================================
# Finalisation and Quality Checks
# ==============================================================================


def run_step2b() -> dict[str, pd.DataFrame]:
    """
    Apply all transformations to the 4 frequency datasets.

    Returns:
        dict[str, pd.DataFrame]: The transformed datasets for each frequency.
    """
    report = LogAccumulator()

    DATA_TRANSFORMED_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    files_to_process = [
        "daily_business.parquet",
        "daily_calendar.parquet",
        "weekly.parquet",
        "monthly.parquet",
    ]

    for fname in files_to_process:
        path = DATA_VARIABLES_DIR / fname
        if not path.exists():
            log.warning(f"  File not found: {fname} in DATA_VARIABLES_DIR")
            continue

        report.add_record("read", f" → {fname}")
        df = load_parquet(path)
        if df is None:
            continue

        df_stat = apply_all_transformations(df, report)

        # Winsorise uncertainty indices (Δlog series are heavily right-skewed)
        winsorize_cols = ["EPU_dlog", "GEPU_dlog", "GPR_dlog", "CPU_dlog"]
        cols_to_winsorize = [c for c in winsorize_cols if c in df_stat.columns]

        # Finalise
        freq_label = fname.replace(".parquet", "")
        df_final = finalize_transformed_database(
            df_stat, report, freq_label, winsorize_cols=cols_to_winsorize
        )

        # Truncation is delayed to step3 to preserve pre-sample data for lags

                # Export
        df_export = (
            df_final.reset_index()
            if (
                isinstance(df_final.index, pd.DatetimeIndex)
                or df_final.index.name == "date"
            )
            else df_final.copy()
        )
        if "date" in df_export.columns:
            df_export["date"] = pd.to_datetime(df_export["date"]).dt.date

        out_name = fname.replace(".parquet", "_transformed.parquet")
        df_export.to_parquet(DATA_TRANSFORMED_DIR / out_name)
        report.add_record("saved", f" → {out_name} ({df_export.shape[0]}, {df_export.shape[1]}) saved in data/final/transformed_variables/")

        name_key = fname.replace(".parquet", "")
        results[name_key] = df_final

    # Process target variable separately (Target Leakage isolation)
    target_path = DATA_FEATURES_DIR / "HH_Spot_RV.parquet"
    if target_path.exists():
        report.add_record("read", " → HH_Spot_RV.parquet")
        df_target = load_parquet(target_path)
        if df_target is not None:
            df_target_stat = apply_all_transformations(df_target, report)
            df_target_final = finalize_transformed_database(df_target_stat, report, "target")
            
            # Truncate for export only
            start_ts = pd.to_datetime(START_DATE)
            df_target_export = df_target_final.copy()
            if isinstance(df_target_export.index, pd.DatetimeIndex):
                df_target_export = df_target_export.loc[df_target_export.index >= start_ts]
            elif df_target_export.index.name == "date":
                df_target_export = df_target_export.loc[pd.to_datetime(df_target_export.index) >= start_ts]
            elif "date" in df_target_export.columns:
                mask = pd.to_datetime(df_target_export["date"]) >= start_ts
                df_target_export = df_target_export[mask]
                
            df_target_export = (
                df_target_export.reset_index()
                if (isinstance(df_target_export.index, pd.DatetimeIndex) or df_target_export.index.name == "date")
                else df_target_export
            )
            if "date" in df_target_export.columns:
                df_target_export["date"] = pd.to_datetime(df_target_export["date"]).dt.date
                
            df_target_export.to_parquet(DATA_TRANSFORMED_DIR / "target_transformed.parquet")
            report.add_record("saved", f" → target_transformed.parquet ({df_target_export.shape[0]}, {df_target_export.shape[1]}) saved in data/final/transformed_variables/")
            results["target"] = df_target_final

    from core_py.analytics.metadata import export_variable_dictionary_csv

    # Build Lagged Features in memory
    if "monthly" in results and "target" in results:
        # Note: target df_target_export hasn't been saved in results dict exactly as df_target_export,
        # but df_target_final is in results["target"]. Same for monthly.
        df_t = results["target"].copy()
        df_m = results["monthly"].copy()
        
        if "date" not in df_t.columns and df_t.index.name == "date":
            df_t = df_t.reset_index()
        if "date" not in df_m.columns and df_m.index.name == "date":
            df_m = df_m.reset_index()
            
        build_lagged_features(df_t, df_m, report)

    export_variable_dictionary_csv()

    _print_step2b_report(report)
    return results


# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_step2b()
