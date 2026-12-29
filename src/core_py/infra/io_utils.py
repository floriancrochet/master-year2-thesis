"""
==============================================================================
Input/Output Operations

Description:
    Provides standardized utilities to interact with the file system, handling 
    directory creation and the standardized reading/writing of DataFrames 
    into Parquet format.

Methodology:
    - Encapsulates pandas I/O operations (to_parquet, read_parquet).
    - Enforces standardized index and column formats during serialization.

Assumptions:
    - Target directories have appropriate write permissions.
    - DataFrames are correctly formatted prior to saving.

Inputs:
    - Data : Pandas DataFrames (in memory)

Outputs:
    - Files : .parquet files written to disk

Execution:
    Not directly executable - Imported by the pipeline.
    Example: `from core_py.infra.io_utils import save_to_parquet`
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging
from pathlib import Path

import pandas as pd


# %% ===========================================================================
# Helpers — Parquet I/O Operations
# ==============================================================================

def save_to_parquet(df, path, series_name: str | None = None, label: str = ""):
    """Save a DataFrame to Parquet, enforcing a standard date index.

    The format enforcement involves:
      1. Detecting and resetting any temporal index.
      2. Renaming the temporal column to 'date'.
      3. Converting 'date' values to datetime.date.
      4. If series_name is provided, renaming that column to match the file stem 
         and placing it in the second position (Tidy Data).

    Args:
        df (pd.DataFrame): The DataFrame to save.
        path (Path | str): Output file path.
        series_name (str, optional): The name of the main series column to rename to file stem.
        label (str, optional): Label for logging. Defaults to "".

    Returns:
        pd.DataFrame: The saved DataFrame.
    """
    log = logging.getLogger(__name__)
    df_save = df.copy()

    # 1. Detect and reset any temporal index
    if isinstance(df_save.index, pd.DatetimeIndex) or str(df_save.index.name).lower() in ("date", "period", "time", "datetime", "date_time"):
        df_save = df_save.reset_index()

    # 2. Identify temporal column
    if "date" not in df_save.columns:
        dt_cols = [c for c in df_save.columns if pd.api.types.is_datetime64_any_dtype(df_save[c])]
        if dt_cols:
            df_save = df_save.rename(columns={dt_cols[0]: "date"})
        else:
            time_cands = ("period", "time", "date_time", "datetime", "observation_date", "declarationdate")
            found = next((c for c in df_save.columns if c.lower() in time_cands), None)
            if found:
                df_save = df_save.rename(columns={found: "date"})

    # 3 & 4. Convert and reorder
    if "date" in df_save.columns:
        df_save["date"] = pd.to_datetime(df_save["date"]).dt.date
        
        # Enforce Tidy Data order & Inject filename into column name
        if series_name and series_name in df_save.columns:
            stem = Path(path).stem
            df_save = df_save.rename(columns={series_name: stem})
            cols = ["date", stem] + [c for c in df_save.columns if c not in ("date", stem)]
        else:
            cols = ["date"] + [c for c in df_save.columns if c != "date"]
            
        df_save = df_save[cols]

    df_save.to_parquet(path)
    if label:
        log.debug(f" → {len(df_save):,} observations [{label}] saved to {Path(path).name}")
    else:
        # Also print general save log like in step1a if desired, but we can just use logging
        pass
        
    return df_save


def load_parquet(path, set_date_index: bool = True):
    """Load a Parquet file, optionally standardizing the date index.

    Args:
        path (Path | str): Path to the parquet file.
        set_date_index (bool, optional): Whether to set the 'date' column as DatetimeIndex. Defaults to True.

    Returns:
        pd.DataFrame | None: The loaded DataFrame, or None if the file doesn't exist.
    """
    p = Path(path)
    if not p.exists():
        return None

    df = pd.read_parquet(p)
    if set_date_index and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    
    return df


def setup_directories() -> None:
    """Creates necessary output and interim directories for the pipeline.
    
    Ensures that all required directory paths exist. If they do not, 
    they are created, including any necessary intermediate parent directories.
    """
    from core_py.config import (
        ANOMALIES_DIR,
        DATA_CLEANED_DIR,
        DATA_COMPUTATIONS_DIR,
        DATA_FEATURES_DIR,
        DATA_FINAL_DIR,
        DATA_INTERIM_DIR,
        DATA_MIDAS_DIR,
        DATA_RAW_DIR,
        DATA_TRANSFORMED_DIR,
        DATA_VARIABLES_DIR,
        OUTPUT_FIGURES,
        OUTPUT_TABLES,
    )

    for _d in [
        DATA_RAW_DIR,
        DATA_INTERIM_DIR,
        DATA_CLEANED_DIR,
        DATA_FEATURES_DIR,
        DATA_COMPUTATIONS_DIR,
        DATA_VARIABLES_DIR,
        DATA_FINAL_DIR,
        DATA_MIDAS_DIR,
        DATA_TRANSFORMED_DIR,
        OUTPUT_TABLES,
        OUTPUT_FIGURES,
        ANOMALIES_DIR,
    ]:
        _d.mkdir(parents=True, exist_ok=True)



