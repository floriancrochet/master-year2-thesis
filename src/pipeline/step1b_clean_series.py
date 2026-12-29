"""
==============================================================================
STEP 1B — Data Quality Audit & Cleaning

Description:
    Reads raw Parquet files produced by Step 1a, applies a systematic quality
    control procedure on each individual series, and exports cleaned series
    and quality reports.

Methodology:
    1. Read raw series.
    2. Detect duplicates.
    3. Reindex series on complete temporal grid.
    4. Detect and treat out-of-bounds anomalies.
    5. Detect and impute NaNs.

Assumptions:
    - Station-level weather series are cleaned at the (date, station) level
      WITHOUT spatial aggregation.
    - Missing values are missing at random for interpolation.

Inputs:
    - Data   : data/raw/*_raw.parquet
    - Config : SERIES_CLEANING_CONFIG in step1b_clean_series.py

Outputs:
    - Data   : data/interim/cleaned/*_cleaned.parquet (One file per cleaned series)
    - Tables : output/tables/data_quality_report.csv
    - Tables : output/tables/quality_anomalies/*.csv (One file per detected anomaly type)
    - Tables : output/tables/series_dictionary.csv

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step1b_clean_series.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from core_py.analytics.metadata import SERIES_REGISTRY, SeriesMeta
from core_py.config import (
    ANOMALIES_DIR,
    COLLECTION_START_DATE,
    DATA_CLEANED_DIR,
    DATA_RAW_DIR,
    END_DATE,
    NOAA_STATIONS,
    OUTPUT_TABLES,
)
from core_py.infra.io_utils import load_parquet
from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row

log = logging.getLogger(__name__)


# %% ===========================================================================
# Data Structures
# ==============================================================================


@dataclass
class SeriesAuditReport:
    """Record representing quality control metrics for a single raw series."""

    series: str
    n_obs: int
    n_duplicates: int
    n_out_of_bounds: int
    n_nan_before: int
    n_nan_after: int
    missing_method: str | None


# %% ===========================================================================
# Helpers — Preprocessing & Loading
# ==============================================================================


def _preprocess_gas_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the EIA SEDS annual gas weights before standard cleaning."""
    # Map state back to station ID
    state_to_station = {v.state: k for k, v in NOAA_STATIONS.items()}
    
    df = df[df["state"].isin(state_to_station.keys())].copy()
    df["station"] = df["state"].map(state_to_station)
    
    # Calculate relative weight per year (which is mapped to date YYYY-01-01)
    totals = df.groupby("date")["NG_Consumption_raw"].transform("sum")
    df["NG_Consumption_Weight"] = df["NG_Consumption_raw"] / totals
    
    return df[["date", "state", "station", "NG_Consumption_raw", "NG_Consumption_Weight"]]


def load_individual_raw_series(report: LogAccumulator, 
    var_name: str, cfg: SeriesMeta, raw_dir: Path = DATA_RAW_DIR
) -> tuple[pd.DataFrame, int]:
    """Reads an individual raw file and returns the DataFrame.

    Multi-station weather series retain station column without spatial aggregation.
    Duplicates are detected and saved, but kept in the data to fail fast if necessary.

    Args:
        var_name (str): The name of the variable.
        cfg (SeriesMeta): Metadata configuration for the series.
        raw_dir (Path, optional): Directory containing raw data. Defaults to DATA_RAW_DIR.

    Returns:
        tuple[pd.DataFrame, int]: A tuple containing the DataFrame 
            and the number of duplicates found.
    """
    raw_filename = f"{cfg.name}_raw.parquet"
    path = raw_dir / raw_filename
    df_raw = load_parquet(path, set_date_index=False)
    if df_raw is None:
        log.warning(
            f"  [Load Raw] {path.name} not found in {raw_dir} -- returning empty DataFrame."
        )
        return pd.DataFrame(), 0

    # 1. Identifier et sauvegarder les doublons sans les supprimer (Fail-Fast)
    if df_raw.index.name == "date" or isinstance(df_raw.index, pd.DatetimeIndex):
        df_raw = df_raw.reset_index()

    duplicate_mask = df_raw.duplicated(keep="first")
    n_dup = duplicate_mask.sum()

    if n_dup > 0:
        ANOMALIES_DIR.mkdir(parents=True, exist_ok=True)
        dup_path = ANOMALIES_DIR / f"duplicates_{var_name}.csv"
        df_raw[duplicate_mask].to_csv(dup_path, index=False)
        log.info(
            f"  [Duplicates] {var_name} ({path.name}): {n_dup} fully identical rows detected and saved to {dup_path.name} (not removed)"
        )

    return df_raw, n_dup


# %% ===========================================================================
# Helpers — Temporal Reindexing on Complete Grid
# ==============================================================================


def step1b_reindex_time_grid(report: LogAccumulator, 
    df: pd.DataFrame,
    cfg: SeriesMeta,
    var_name: str,
) -> tuple[pd.DataFrame, int]:
    """Reindexes each series on its complete temporal grid [T_min, T_max].

    Grid frequencies:
      - "daily_business": weekdays (Monday to Friday, excluding weekends)
      - "daily_calendar", "weekly", "monthly": all calendar days
    Inserts a missing value (NaN) for each initially absent day and logs the result.

    Args:
        df (pd.DataFrame): The raw DataFrame.
        cfg (SeriesMeta): The metadata configuration for the series.
        var_name (str): The name of the variable.

    Returns:
        tuple[pd.DataFrame, int]: A tuple containing the reindexed DataFrame
            and the number of missing days added as NaNs.
    """
    if df.empty:
        return df, 0

    df_work = df.copy()
    
    # Ensure 'date' is a column
    if "date" not in df_work.columns and isinstance(df_work.index, pd.DatetimeIndex):
        df_work = df_work.reset_index()

    if cfg.frequency == "daily_business":
        freq = "B"
    elif cfg.frequency == "weekly":
        freq = "W-THU"
    elif cfg.frequency == "monthly":
        freq = "ME"
    else:  # daily_calendar
        freq = "D"

    n_before = len(df_work)

    if "station" in df_work.columns:
        # Reindex per station independently based on its OWN min/max date
        def _reindex_station(grp):
            grp = grp.set_index("date")
            if "station" in grp.columns:
                grp = grp.drop(columns="station")
            s_min, s_max = grp.index.min(), grp.index.max()
            t_dates = pd.date_range(start=s_min, end=s_max, freq=freq, name="date")
            return grp.reindex(t_dates)

        df_reindexed = df_work.groupby("station").apply(_reindex_station)
        # Returns a DataFrame with MultiIndex ["station", "date"]
        # Reset index turns them into columns, then set "date" as index
        df_reindexed = df_reindexed.reset_index().set_index("date")
        df_reindexed.index.name = "date"
    else:
        df_temp = df_work.set_index("date")
        if cfg.frequency == "daily_business" and var_name not in ["NG_Futures", "DEMUSD"]:
            t_dates = pd.bdate_range(start=df_temp.index.min(), end=END_DATE, name="date")
            df_reindexed = df_temp.reindex(t_dates)
        else:
            if freq == "ME":
                df_temp.index = df_temp.index + pd.offsets.MonthEnd(0)
                df_temp = df_temp.groupby(level=0).last()
            df_reindexed = df_temp.asfreq(freq)
            df_reindexed.index.name = "date"

    n_after = len(df_reindexed)
    n_added = n_after - n_before

    global_min = df_reindexed.index.min().date() if not df_reindexed.empty else None
    global_max = df_reindexed.index.max().date() if not df_reindexed.empty else None

    if n_added > 0:
        report.add_record(
            "reindex", var_name=var_name, status=f"{n_added} missing rows inserted", period=f"{global_min} to {global_max}"
        )
    else:
        report.add_record(
            "reindex", var_name=var_name, status="complete temporal grid", period=f"{global_min} to {global_max}"
        )

    return df_reindexed, n_added


# %% ===========================================================================
# Helpers — Out of Bounds Treatment
# ==============================================================================


def step2_detect_and_treat_out_of_bounds(report: LogAccumulator, 
    df: pd.DataFrame,
    value_column: str,
    valid_bounds: tuple[float | None, float | None, bool] | None,
    valid_categories: set[str] | None,
    anomalies_dir: Path = ANOMALIES_DIR,
) -> tuple[pd.DataFrame, int]:
    """Detect and treat 'Out of Bounds' data points.

    Converts values outside the valid bounds or not in the valid categories
    to NaN and exports the anomalies to a CSV file.

    Args:
        df (pd.DataFrame): The reindexed DataFrame.
        value_column (str): The name of the column to check.
        valid_bounds (tuple | None): Tuple of (lower, upper, strict_lower) bounds.
        valid_categories (set[str] | None): Set of allowed categories.
        anomalies_dir (Path, optional): Directory to save anomaly CSVs. Defaults to ANOMALIES_DIR.

    Returns:
        tuple[pd.DataFrame, int]: A tuple containing the treated DataFrame
            and the number of out-of-bounds values detected.
    """
    df_treated = df.copy()
    n_oob = 0
    anomalies_dir.mkdir(parents=True, exist_ok=True)

    if (
        valid_bounds is not None or valid_categories is not None
    ) and value_column in df_treated.columns:
        s = df_treated[value_column]
        mask_oob = pd.Series(False, index=s.index)

        if valid_categories is not None:
            mask_oob = s.notna() & (~s.isin(valid_categories))
        elif valid_bounds is not None:
            lower, upper, strict_lower = valid_bounds
            if lower is not None:
                mask_oob |= s.notna() & ((s <= lower) if strict_lower else (s < lower))
            if upper is not None:
                mask_oob |= s.notna() & (s > upper)

        n_oob = mask_oob.sum()
        if n_oob > 0:
            oob_df = df_treated.loc[mask_oob]
            oob_path = anomalies_dir / f"out_of_bounds_{value_column}.csv"
            oob_df.to_csv(oob_path, index=True)
            report.add_record(
                "oob", var_name=value_column, count=n_oob, save_name=oob_path.name
            )
            df_treated.loc[mask_oob, value_column] = np.nan

    return df_treated, n_oob


# %% ===========================================================================
# Helpers — Data Imputation (per Station)
# ==============================================================================


def step3_detect_and_impute_nans(report: LogAccumulator, 
    df: pd.DataFrame,
    missing_method: str | None,
    missing_max_gap: int | None,
    var_name: str,
    value_column: str,
    anomalies_dir: Path = ANOMALIES_DIR,
) -> tuple[pd.DataFrame, dict[str, int | str]]:
    """Detect NaNs for a series and impute them based on the configuration.

    Logs missing values to a CSV file and applies the specified imputation
    method (e.g., 'ffill', 'linear', 'bfill', 'drop') per station if applicable.

    Args:
        df (pd.DataFrame): The DataFrame with out-of-bounds treated.
        missing_method (str | None): The imputation method to use.
        missing_max_gap (int | None): The maximum consecutive NaNs to fill.
        var_name (str): The name of the variable.
        value_column (str): The column containing the data to impute.
        anomalies_dir (Path, optional): Directory to save anomaly CSVs. Defaults to ANOMALIES_DIR.

    Returns:
        tuple[pd.DataFrame, dict[str, int | str]]: A tuple containing the imputed DataFrame
            and a dictionary of NaN statistics.
    """
    df_imputed = df.copy()
    anomalies_dir.mkdir(parents=True, exist_ok=True)

    if value_column not in df_imputed.columns:
        return df_imputed, {
            "n_nan_before": 0,
            "n_nan_after": 0,
            "missing_method": "None",
        }

    s_initial = df_imputed[value_column]
    n_nan_before = s_initial.isna().sum()

    if n_nan_before > 0:
        miss_df = df_imputed.loc[s_initial.isna()]
        miss_path = anomalies_dir / f"missing_{var_name}.csv"
        miss_df.to_csv(miss_path, index=True)
        report.add_record(
            "nan", var_name=var_name, count=n_nan_before, save_name=miss_path.name
        )

    # Imputation
    if missing_method is None:
        pass
    else:
        # Reset index temporarily to protect against Duplicate Axis ValueError during assignment
        is_date_index = df_imputed.index.name == "date" or isinstance(df_imputed.index, pd.DatetimeIndex)
        if is_date_index:
            df_work = df_imputed.reset_index()
        else:
            df_work = df_imputed.copy()

        target = (
            df_work.groupby("station", group_keys=False)[value_column]
            if "station" in df_work.columns
            else df_work[value_column]
        )
        
        if missing_method == "ffill":
            df_work[value_column] = target.ffill(limit=missing_max_gap)
        elif missing_method in ("linear", "time"):
            if "station" in df_work.columns:
                df_work[value_column] = target.apply(
                    lambda s: s.interpolate(
                        method=missing_method, limit=missing_max_gap
                    )
                )
            else:
                df_work[value_column] = target.interpolate(
                    method=missing_method, limit=missing_max_gap
                )
        elif missing_method == "bfill":
            df_work[value_column] = target.bfill(limit=missing_max_gap)
        elif missing_method == "drop":
            df_work = df_work.dropna(subset=[value_column])

        # Restore index
        if is_date_index and "date" in df_work.columns:
            df_imputed = df_work.set_index("date")
        else:
            df_imputed = df_work

    n_nan_after = df_imputed[value_column].isna().sum()
    n_imputed = max(0, n_nan_before - n_nan_after)

    if missing_method is None or n_nan_before == 0:
        method_str = "None"
    elif n_imputed > 0:
        method_str = f"{missing_method} (max_gap={missing_max_gap})"
    else:
        method_str = "None (Historical Gap)"

    nan_stats = {
        "n_nan_before": n_nan_before,
        "n_nan_after": n_nan_after,
        "missing_method": method_str,
    }

    return df_imputed, nan_stats


# %% ===========================================================================
# Helpers — Save Cleaned Series
# ==============================================================================


def step4_save_cleaned_series(report: LogAccumulator, 
    df_clean: pd.DataFrame,
    var_name: str,
    cleaned_filename: str,
    cleaned_dir: Path = DATA_CLEANED_DIR,
) -> Path:
    """Save each cleaned series (with station if available) to a dedicated file.

    Args:
        df_clean (pd.DataFrame): The fully cleaned and imputed DataFrame.
        var_name (str): The name of the variable being saved.
        cleaned_filename (str): The name of the output Parquet file.
        cleaned_dir (Path, optional): Directory to save the cleaned data. Defaults to DATA_CLEANED_DIR.

    Returns:
        Path: The absolute path to the saved file.
    """
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    from core_py.infra.io_utils import save_to_parquet
    
    out_path = cleaned_dir / cleaned_filename
    save_to_parquet(df_clean, out_path, series_name=var_name)
    report.add_record("saved", var_name=var_name, path=out_path.name)
    return out_path


# %% ===========================================================================
# Helpers — CSV Report Generation
# ==============================================================================


def step5_generate_quality_report(
    audit_reports: list[SeriesAuditReport],
    output_path: Path = OUTPUT_TABLES / "data_quality_report.csv",
) -> pd.DataFrame:
    """Generate the data quality report with required metrics per series.

    Args:
        audit_reports (list[SeriesAuditReport]): A list of audit report objects.
        output_path (Path, optional): Path to save the report CSV. Defaults to OUTPUT_TABLES / "data_quality_report.csv".

    Returns:
        pd.DataFrame: A DataFrame of the generated report.
    """
    import dataclasses

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_report = pd.DataFrame([dataclasses.asdict(r) for r in audit_reports])
    df_report.rename(
        columns={
            "series": "Series",
            "n_obs": "Observations",
            "n_duplicates": "Duplicates",
            "n_out_of_bounds": "Out of Bounds",
            "n_nan_before": "Initial NaNs",
            "n_nan_after": "Residual NaNs",
            "missing_method": "Imputation Method",
        },
        inplace=True,
    )

    required_cols = [
        "Series",
        "Observations",
        "Duplicates",
        "Out of Bounds",
        "Initial NaNs",
        "Residual NaNs",
        "Imputation Method",
    ]
    df_report = df_report[required_cols]
    df_report.to_csv(output_path, index=False)
    return df_report


# %% ===========================================================================
# Orchestrator — run_step1b
# ==============================================================================



def _print_step1b_report(report: LogAccumulator):
    print_section_header("STEP 1B — Data Quality Audit & Cleaning")
    
    log.info("1. Read raw series (from data/raw/).")
    for msg in report.metrics["read"]:
        log.info(msg.get("message", "") if isinstance(msg, dict) else msg)
        
    log.info("2. Detect duplicates.")
    log.info(f" → {report.counters['duplicates']} serie(s) with duplicated lines")
    
    log.info("3. Reindex series on complete temporal grid.")
    print_table_header(["Variable", "Status", "Period"], [25, 30, 24])
    for rec in report.metrics["reindex"]:
        if isinstance(rec, dict):
            print_table_row([rec.get("var_name"), rec.get("status"), rec.get("period")], [25, 30, 24])
            
    log.info("4. Detect and treat out-of-bounds anomalies.")
    print_table_header(["Variable", "Out-of-bound value(s) converted to NaN", "Save (output/tables/quality_anomalies/)"], [25, 42, 40])
    for rec in report.metrics["oob"]:
        if isinstance(rec, dict):
            print_table_row([rec.get("var_name"), rec.get("count"), rec.get("save_name")], [25, 42, 40])
            
    log.info("5. Detect and impute NaNs.")
    print_table_header(["Variable", "NaN(s) detected", "Save (output/tables/quality_anomalies/)"], [25, 17, 42])
    for rec in report.metrics["nan"]:
        if isinstance(rec, dict):
            print_table_row([rec.get("var_name"), rec.get("count"), rec.get("save_name")], [25, 17, 42])

    log.info("OUTPUTS (individual cleaned series, data quality report and series dictionary).")
    print_table_header(["Variable", "Output File (data/interim/cleaned/)"], [30, 40])
    for rec in report.metrics["saved"]:
        if isinstance(rec, dict):
            print_table_row([rec.get("var_name"), rec.get("path")], [30, 40])
        else:
            log.info(rec)
    log.info(" → data_quality_report.csv exported to output/tables/")
    log.info(" → series_dictionary.csv exported to output/tables/")
    log.info("STEP 1B complete.")


def run_step1b() -> list[SeriesAuditReport]:
    report = LogAccumulator()
    """Execute Step 1b data quality audit and cleaning on all raw series.

    Reads raw data from `data/raw/`, processes them individually (including
    weather series by station without spatial aggregation), and saves cleaned
    series to `data/interim/cleaned/`. It also generates an audit report.

    Returns:
        list[SeriesAuditReport]: A list containing the audit reports for each processed series.
    """
    
    all_series_reports: list[SeriesAuditReport] = []

    for var_name, cfg in SERIES_REGISTRY.items():
        raw_filename = f"{cfg.name}_raw.parquet"
        raw_path = DATA_RAW_DIR / raw_filename
        if not raw_path.exists():
            log.warning(
                f"  [STEP 1B] {var_name}: {raw_filename} not found in data/raw/ -- ignored."
            )
            continue

        report.add_record("read", f" → {var_name}_raw.parquet")

        try:
            # Load raw DataFrame (preserving station structure for weather)
            df_raw, n_dup = load_individual_raw_series(report, var_name, cfg, DATA_RAW_DIR)
            if df_raw.empty:
                log.warning(f"  [STEP 1B] {var_name}: empty raw data -- ignored.")
                continue
                
            if var_name == "NG_Consumption":
                df_raw = _preprocess_gas_weights(df_raw)
                
            # FEMA_Disasters is an event registry (n rows/date): reindexing not applicable
            # annually frequency: reindexing not applicable
            if var_name == "FEMA_Disasters" or cfg.frequency == "annually":
                df_grid, _n_dates_added = df_raw, 0
            else:
                df_grid, _n_dates_added = step1b_reindex_time_grid(report, df_raw, cfg, var_name)
            raw_col = f"{cfg.name}_raw"
            df_oob_treated, n_oob = step2_detect_and_treat_out_of_bounds(
                report,
                df_grid,
                raw_col,
                cfg.valid_bounds,
                cfg.valid_categories,
                ANOMALIES_DIR,
            )
            df_imputed, nan_stats = step3_detect_and_impute_nans(
                report,
                df_oob_treated,
                cfg.missing_method,
                cfg.missing_max_gap,
                var_name,
                raw_col,
                ANOMALIES_DIR,
            )
            cleaned_filename = f"{cfg.name}.parquet"
            step4_save_cleaned_series(report, df_imputed, raw_col, cleaned_filename, DATA_CLEANED_DIR)
            series_report = SeriesAuditReport(
                series=var_name,
                n_obs=len(df_imputed),
                n_duplicates=n_dup,
                n_out_of_bounds=n_oob,
                n_nan_before=int(nan_stats["n_nan_before"]),
                n_nan_after=int(nan_stats["n_nan_after"]),
                missing_method=str(nan_stats["missing_method"]),
            )
            all_series_reports.append(series_report)

        except Exception as exc:  # noqa: BLE001
            log.error(f"  [STEP 1B] {var_name}: unexpected error -- {exc}")
    if all_series_reports:
        step5_generate_quality_report(
            all_series_reports, OUTPUT_TABLES / "data_quality_report.csv"
        )


        from core_py.analytics.metadata import export_series_dictionary_csv

        export_series_dictionary_csv()
        _print_step1b_report(report)
    return all_series_reports


def _log_series_quality_summary(reports: list[SeriesAuditReport]) -> None:
    """Log a concise summary table of all series audit results.

    Args:
        reports (list[SeriesAuditReport]): The list of generated audit reports.
    """
    log.info("\n" + "=" * 70)
    log.info("STEP 1B — Series Quality Summary")
    log.info("=" * 70)
    log.info(f"  {'Series':<22} {'Obs':>7} {'OOB':>6} {'NaN->':>8}")
    log.info("  " + "-" * 50)
    for r in reports:
        log.info(
            f"  {r.series:<22} {r.n_obs:>7,} "
            f"{r.n_out_of_bounds:>6} "
            f"{r.n_nan_before:>4}->{r.n_nan_after:<4}"
        )
    log.info("=" * 70)


# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_step1b()
