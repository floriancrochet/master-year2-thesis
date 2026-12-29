"""
==============================================================================
STEP 3 — Temporal Alignment & MIDAS Lag Matrix Construction

Description:
    Constructs Mixed-Data Sampling (MIDAS) lag matrices for all high-frequency
    variables, aligning them to a lower-frequency target for predictive modeling.

Methodology:
    1. Read stationary datasets from all frequencies.
    2. Generate MIDAS lag matrices for high-frequency datasets (Daily, Weekly).
    3. Filter monthly variables.

Assumptions:
    - Time series are ordered chronologically.
    - Missing values have been previously imputed.
    - Row m is the information set available at the end of month m-1 (no contemporaneous data).

Inputs:
    - Data   : data/final/transformed_variables/*_transformed.parquet
    - Config : MIDAS_LAGS_DAILY, MIDAS_LAGS_WEEKLY in config.py

Outputs:
    - Data   : data/final/midas_matrices/*_midas_matrix.parquet (One DataFrame per frequency)

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step3_build_midas_matrices.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging

import numpy as np
import pandas as pd
from core_py.analytics.metadata import VARIABLE_REGISTRY
from core_py.config import (
    DATA_MIDAS_DIR,
    DATA_TRANSFORMED_DIR,
    MIDAS_LAGS_DAILY_BUSINESS,
    MIDAS_LAGS_DAILY_CALENDAR,
    MIDAS_LAGS_WEEKLY,
    START_DATE,
)
from core_py.infra.io_utils import load_parquet, save_to_parquet
from core_py.infra.reporting import LogAccumulator, print_section_header

log = logging.getLogger(__name__)


# %% ===========================================================================
# Core Functions — MIDAS Generation
# ==============================================================================


def build_midas_lag_matrix_daily(
    series_daily: pd.Series, n_lags: int, var_name: str = "X"
) -> pd.DataFrame:
    """Constructs a MIDAS lag matrix for a daily series relative to a monthly target.

    The MIDAS (Mixed-Data Sampling) approach overcomes frequency mismatch by
    creating individual lag columns (e.g., lag01d, lag02d) for the high-frequency
    observations preceding each low-frequency period (month).

    The row of month m only contains observations dated up to the end of month m-1
    (lag01d is the last day of month m-1): the forecast horizon is one month.

    Args:
        series_daily (pd.Series): The high-frequency daily series.
        n_lags (int, optional): The number of daily lags to include per month. Defaults to MIDAS_LAGS_DAILY.
        var_name (str, optional): The base variable name for column prefixing. Defaults to "X".

    Returns:
        pd.DataFrame: The generated MIDAS lag matrix.
    """
    s = series_daily.sort_index().dropna()
    if s.empty:
        return pd.DataFrame()
    start_date = pd.to_datetime(s.index.min()).replace(day=1)
    end_date = pd.to_datetime(s.index.max()) + pd.offsets.MonthEnd(0)
    months = pd.date_range(start=start_date, end=end_date, freq="ME")

    records = {}
    for m in months:
        # Information set: observations dated up to the end of month m-1 only.
        vals = s.loc[: m - pd.offsets.MonthEnd(1)].tail(n_lags).values[::-1]
        row = {}
        for k in range(1, n_lags + 1):
            row[f"{var_name}_lag{k:02d}d"] = vals[k - 1] if k <= len(vals) else np.nan
        records[m] = row

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "date"
    return df


def build_midas_lag_matrix_weekly(
    series_weekly: pd.Series, n_lags: int = MIDAS_LAGS_WEEKLY, var_name: str = "X"
) -> pd.DataFrame:
    """Constructs a MIDAS lag matrix for a weekly series relative to a monthly target.

    Args:
        series_weekly (pd.Series): The high-frequency weekly series.
        n_lags (int, optional): The number of weekly lags to include per month. Defaults to MIDAS_LAGS_WEEKLY.
        var_name (str, optional): The base variable name for column prefixing. Defaults to "X".

    Returns:
        pd.DataFrame: The generated MIDAS lag matrix.
    """
    s = series_weekly.sort_index().dropna()
    if s.empty:
        return pd.DataFrame()
    start_date = pd.to_datetime(s.index.min()).replace(day=1)
    end_date = pd.to_datetime(s.index.max()) + pd.offsets.MonthEnd(0)
    months = pd.date_range(start=start_date, end=end_date, freq="ME")

    records = {}
    for m in months:
        # Information set: observations dated up to the end of month m-1 only.
        vals = s.loc[: m - pd.offsets.MonthEnd(1)].tail(n_lags).values[::-1]
        row = {}
        for k in range(1, n_lags + 1):
            row[f"{var_name}_lag{k:02d}w"] = vals[k - 1] if k <= len(vals) else np.nan
        records[m] = row

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "date"
    return df


# %% ===========================================================================
# Orchestrator — run_step3
# ==============================================================================


def _print_step3_report(report: LogAccumulator):
    print_section_header("STEP 3 — Temporal Alignment & MIDAS Lag Matrix Construction")
    log.info("1. Read stationary datasets from all frequencies (from data/final/transformed_variables/).")
    if "read" in report.metrics:
        for msg in report.metrics["read"]:
            log.info(msg.get("message", "") if isinstance(msg, dict) else msg)
    log.info("2. Generate MIDAS lag matrices for high-frequency datasets (Daily & Weekly).")
    if "midas_hf" in report.metrics:
        for msg in report.metrics["midas_hf"]:
            log.info(msg.get("message", "") if isinstance(msg, dict) else msg)
    log.info("3. Filter monthly variables.")
    if "monthly" in report.metrics:
        for msg in report.metrics["monthly"]:
            log.info(msg.get("message", "") if isinstance(msg, dict) else msg)
    log.info("STEP 3 complete.")



def process_midas_matrices() -> dict:
    report = LogAccumulator()
    """Construct MIDAS lag matrices for all high-frequency variables.

    Reads stationary datasets and constructs daily and weekly MIDAS matrices.
    Also aligns and saves the monthly variables matrix.

    Returns:
        dict: A dictionary containing the generated MIDAS matrices for each frequency.
    """
    
    DATA_MIDAS_DIR.mkdir(parents=True, exist_ok=True)
    out = {}

        # 1. Daily Calendar
    p_cal = DATA_TRANSFORMED_DIR / "daily_calendar_transformed.parquet"
    df_cal = load_parquet(p_cal)
    if df_cal is not None:

        mats = []
        for col in df_cal.columns:
            mats.append(
                build_midas_lag_matrix_daily(df_cal[col], MIDAS_LAGS_DAILY_CALENDAR, col)
            )
        if mats:
            res = pd.concat(mats, axis=1, sort=False)
            start_ts = pd.to_datetime(START_DATE)
            if "date" in res.columns:
                res = res.loc[pd.to_datetime(res["date"]) >= start_ts]
            else:
                res = res.loc[pd.to_datetime(res.index) >= start_ts]
            save_to_parquet(res, DATA_MIDAS_DIR / "daily_calendar_midas_matrix.parquet")
            out["daily_calendar"] = res
            report.add_record("read", " → daily_calendar_transformed.parquet")
            report.add_record("midas_hf", f" → daily_calendar_midas_matrix.parquet ({res.shape[0]}, {res.shape[1]}) saved in data/final/midas_matrices/")

        # 2. Daily Business
    p_bus = DATA_TRANSFORMED_DIR / "daily_business_transformed.parquet"
    df_bus = load_parquet(p_bus)
    if df_bus is not None:

        mats = []
        for col in df_bus.columns:
            mats.append(
                build_midas_lag_matrix_daily(df_bus[col], MIDAS_LAGS_DAILY_BUSINESS, col)
            )
        if mats:
            res = pd.concat(mats, axis=1, sort=False)
            start_ts = pd.to_datetime(START_DATE)
            if "date" in res.columns:
                res = res.loc[pd.to_datetime(res["date"]) >= start_ts]
            else:
                res = res.loc[pd.to_datetime(res.index) >= start_ts]
            save_to_parquet(res, DATA_MIDAS_DIR / "daily_business_midas_matrix.parquet")
            out["daily_business"] = res
            report.add_record("read", " → daily_business_transformed.parquet")
            report.add_record("midas_hf", f" → daily_business_midas_matrix.parquet ({res.shape[0]}, {res.shape[1]}) saved in data/final/midas_matrices/")

        # 3. Weekly
    p_week = DATA_TRANSFORMED_DIR / "weekly_transformed.parquet"
    df_week = load_parquet(p_week)
    if df_week is not None:

        mats = []
        for col in df_week.columns:
            mats.append(
                build_midas_lag_matrix_weekly(df_week[col], MIDAS_LAGS_WEEKLY, col)
            )
        if mats:
            res = pd.concat(mats, axis=1, sort=False)
            start_ts = pd.to_datetime(START_DATE)
            if "date" in res.columns:
                res = res.loc[pd.to_datetime(res["date"]) >= start_ts]
            else:
                res = res.loc[pd.to_datetime(res.index) >= start_ts]
            save_to_parquet(res, DATA_MIDAS_DIR / "weekly_midas_matrix.parquet")
            out["weekly"] = res
            report.add_record("read", " → weekly_transformed.parquet")
            report.add_record("midas_hf", f" → weekly_midas_matrix.parquet ({res.shape[0]}, {res.shape[1]}) saved in data/final/midas_matrices/")

        # 4. Monthly
    from pathlib import Path
    p_month = Path("data/final/lagged_features/monthly_lags.parquet")
    if p_month.exists():
        df_month = pd.read_parquet(p_month)
        
        # Filter monthly to retain only MIDAS relevant variables
        # We keep variables natively defined as "monthly" in the registry.
        # Exclude the target variable to prevent target leakage.
        monthly_base_vars = {
            var for var, meta in VARIABLE_REGISTRY.items() 
            if meta.frequency == "monthly" and not meta.is_target
        }
        
        cols_to_keep = []
        for c in df_month.columns:
            if c == "date" or any(c.startswith(mv) for mv in monthly_base_vars):
                cols_to_keep.append(c)
                
        res = df_month[cols_to_keep].copy()
                
        start_ts = pd.to_datetime(START_DATE)
        if "date" in res.columns:
            res = res.loc[pd.to_datetime(res["date"]) >= start_ts]
        else:
            res = res.loc[pd.to_datetime(res.index) >= start_ts]
            
        save_to_parquet(res, DATA_MIDAS_DIR / "monthly_midas_matrix.parquet")
        out["monthly"] = res
        report.add_record("read", " → monthly_lags.parquet")
        report.add_record("monthly", f" → monthly_midas_matrix.parquet ({res.shape[0]}, {res.shape[1]}) saved in data/final/midas_matrices/")

    _print_step3_report(report)
    return out


def run_step3() -> dict[str, pd.DataFrame]:
    """Execute Step 3 to build temporal alignments and MIDAS lag matrices.

    Returns:
        dict[str, pd.DataFrame]: A dictionary containing the generated MIDAS matrices.
    """
    return process_midas_matrices()


# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_step3()
