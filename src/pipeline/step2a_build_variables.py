"""
==============================================================================
STEP 2A — Build Dependent and Exogenous Variables, and Consolidate

Description:
    Computes the dependent variable (Realized Volatility) and constructs all
    exogenous features by applying spatial aggregations, interpolations, and
    domain-specific transformations (e.g., storage deviations, basis spread).
    Finally, consolidates all series into distinct frequency dataframes.

Methodology:
    1. Read cleaned series.
    2. Build the dependent variable HH_Spot_RV.
    3. Construct exogenous features (HDD/CDD, Storage Deviations, Spliced Futures).
    4. Consolidate into specific frequencies (daily_business, daily_calendar, weekly, monthly).

Assumptions:
    - Weather indices are aggregated using static SEDS state-level gas consumption weights.
    - Splicing of futures contracts occurs at the rollover date.

Inputs:
    - Data   : data/interim/cleaned/*_cleaned.parquet
    - Config : VARIABLE_REGISTRY in metadata.py

Outputs:
    - Data   : data/interim/computations/*.parquet (One file per computed variable)
    - Data   : data/interim/features/*.parquet (One file per feature)
    - Data   : data/interim/variables/*.parquet (One DataFrame per frequency)

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step2a_build_variables.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from core_py.analytics.metadata import VARIABLE_REGISTRY, SERIES_REGISTRY
from core_py.analytics.metrics import compute_log_returns, compute_monthly_rv
from core_py.config import (
    CLIMATE_START_DATE,
    COLLECTION_START_DATE,
    DATA_CLEANED_DIR,
    DATA_COMPUTATIONS_DIR,
    DATA_FEATURES_DIR,
    DATA_VARIABLES_DIR,
    END_DATE,
    INITIAL_TRAIN_END,
    NOAA_STATIONS,
    SEDS_PUBLICATION_LAG_YEARS,
    START_DATE,
)
from core_py.infra.io_utils import load_parquet, save_to_parquet
from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row

log = logging.getLogger(__name__)


# %% ===========================================================================
# Dependent Variable (HH_Spot_RV) & Returns
# ==============================================================================


def compute_assets_rv(label: str, col: str, fname: str, report: LogAccumulator) -> dict[str, pd.Series]:
    """Load price data and compute both daily log returns and monthly realized volatility.

    Args:
        label (str): The label for the asset (used for naming the returns series).
        col (str): The column name containing the price data in the parquet file.
        fname (str): The filename of the parquet file to load from the cleaned data directory.

    Returns:
        dict[str, pd.Series]: A dictionary with keys 'returns' and 'rv', or empty if failed.
    """
    path = DATA_CLEANED_DIR / fname
    if not path.exists():
        log.warning(f"  File not found: {fname}")
        return {}
    df = pd.read_parquet(path)
    report.add_record('read', f' → {fname}')
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    else:
        df.index = pd.to_datetime(df.index)

    if col not in df.columns:
        return {}

    prices = df[col].dropna()
    r = compute_log_returns(prices)
    r.name = f"{label}_returns"
    rv = compute_monthly_rv(r)
    return {"returns": r, "rv": rv}


# %% ===========================================================================
# Exogenous Variables
# ==============================================================================

def _aggregate_weather_metric(fname: str, val_col: str, df_weights: pd.DataFrame) -> pd.Series | None:
    path = DATA_CLEANED_DIR / fname
    df_w = load_parquet(path)
    if df_w is None or df_w.empty:
        return None
        
    if "date" in df_w.columns:
        df_w["date"] = pd.to_datetime(df_w["date"])
    else:
        df_w = df_w.reset_index(names="date")
        df_w["date"] = pd.to_datetime(df_w["date"])
        
    if df_weights.empty:
        df_w["NG_Consumption_Weight"] = 0.1
    else:
        # Weather files identify stations by name, SEDS weights by station ID: map IDs to names.
        id_to_name = {sid: st.name for sid, st in NOAA_STATIONS.items()}
        w = df_weights[["date", "station", "NG_Consumption_Weight"]].copy()
        w["station"] = w["station"].map(id_to_name)
        if w["station"].isna().any() or set(w["station"]) != set(df_w["station"].unique()):
            raise ValueError("SEDS weights and weather stations do not match.")

        # Real-time weights: year t uses the consumption of year t - lag. Years without any
        # published weight (start of the sample) use the first available year.
        w["year"] = pd.to_datetime(w["date"]).dt.year + SEDS_PUBLICATION_LAG_YEARS
        w_wide = w.pivot(index="year", columns="station", values="NG_Consumption_Weight")
        years = range(df_w["date"].dt.year.min(), df_w["date"].dt.year.max() + 1)
        w_long = (
            w_wide.reindex(years).bfill().ffill()
            .rename_axis("year").reset_index()
            .melt(id_vars="year", var_name="station", value_name="NG_Consumption_Weight")
        )
        df_w["year"] = df_w["date"].dt.year
        df_w = df_w.merge(w_long, on=["year", "station"], how="left", validate="many_to_one")
        if df_w["NG_Consumption_Weight"].isna().any():
            raise ValueError("Missing SEDS weight for at least one station-year.")

    if val_col in df_w.columns:
        def weighted_avg(g):
            mask = g[val_col].notna() & g["NG_Consumption_Weight"].notna()
            if not mask.any():
                return np.nan
            return np.average(g.loc[mask, val_col], weights=g.loc[mask, "NG_Consumption_Weight"])
            
        res = df_w.groupby("date").apply(weighted_avg)
        return pd.Series(res, name=val_col)
    return None

def process_hdd_cdd_weighted(report: LogAccumulator) -> dict[str, pd.DataFrame]:
    """Aggregate state-level HDD and CDD into national indices using SEDS consumption weights.

    The state-level metrics are weighted to reflect actual natural gas demand density.
    Computes both the national average and the anomalies relative to a rolling 5-year mean.

    Returns:
        dict[str, pd.DataFrame]: A dictionary containing 'monthly' and 'daily' DataFrames
            of the HDD and CDD anomalies.
    """
    # SEDS (State Energy Data System) weighting: We weight state-level HDD/CDD by historical natural gas consumption 
    # to construct a national index that reflects actual residential/commercial demand density.
    report.add_record("read", " → NG_Consumption.parquet")
    df_weights = load_parquet(DATA_CLEANED_DIR / "NG_Consumption.parquet")
    if df_weights is None:
        df_weights = pd.DataFrame(columns=["date", "station", "NG_Consumption_Weight"])
    elif "date" not in df_weights.columns:
        df_weights = df_weights.reset_index(names="date")
    df_weights["date"] = pd.to_datetime(df_weights["date"])

    df_daily = pd.DataFrame()
    
    # Identify HDD and CDD series dynamically from SERIES_REGISTRY
    hdd_cdd_series = [
        name for name, meta in SERIES_REGISTRY.items()
        if meta.group == "Weather" and meta.primary_source == "NOAA_CDO"
    ]
    
    for val_col in hdd_cdd_series:
        fname = f"{val_col}.parquet"
        s_nat = _aggregate_weather_metric(fname, val_col, df_weights)
        if s_nat is not None:
            df_daily[f"{val_col}_national"] = s_nat

    if not all(f"{col}_national" in df_daily.columns for col in hdd_cdd_series):
        return {"monthly": pd.DataFrame(), "daily": pd.DataFrame()}

    hdd_nat = df_daily["HDD_national"].dropna()
    cdd_nat = df_daily["CDD_national"].dropna()
    save_to_parquet(hdd_nat.to_frame(), DATA_FEATURES_DIR / "HDD_national.parquet", series_name="HDD_national")
    if 'report' in locals():
        report.add_record("features", var_name="HDD_national", path="data/interim/features/HDD_national.parquet")
    save_to_parquet(cdd_nat.to_frame(), DATA_FEATURES_DIR / "CDD_national.parquet", series_name="CDD_national")
    if 'report' in locals():
        report.add_record("features", var_name="CDD_national", path="data/interim/features/CDD_national.parquet")

    hdd_anom = hdd_nat - hdd_nat.rolling(window=1825, min_periods=1825).mean()
    cdd_anom = cdd_nat - cdd_nat.rolling(window=1825, min_periods=1825).mean()
    hdd_anom.name = "HDD_anomaly"
    cdd_anom.name = "CDD_anomaly"

    save_to_parquet(hdd_anom.to_frame(), DATA_FEATURES_DIR / "HDD_anomaly.parquet", series_name="HDD_anomaly")
    if 'report' in locals():
        report.add_record("features", var_name="HDD_anomaly", path="data/interim/features/HDD_anomaly.parquet")
    save_to_parquet(cdd_anom.to_frame(), DATA_FEATURES_DIR / "CDD_anomaly.parquet", series_name="CDD_anomaly")
    if 'report' in locals():
        report.add_record("features", var_name="CDD_anomaly", path="data/interim/features/CDD_anomaly.parquet")

    df_anom_daily = pd.DataFrame({"HDD_anomaly": hdd_anom, "CDD_anomaly": cdd_anom})
    return {"daily": df_anom_daily}


def process_secondary_weather_weighted(report: LogAccumulator) -> dict[str, pd.DataFrame]:
    """Aggregate state-level secondary weather variables into national indices.

    Weights wind, humidity, precipitation, and solar radiation by state-level
    natural gas consumption weights. Computes both the national averages and
    anomalies relative to a rolling 5-year mean.

    Returns:
        dict[str, pd.DataFrame]: A dictionary containing 'monthly' and 'daily'
            DataFrames of the weather anomalies.
    """
    report.add_record("read", " → NG_Consumption.parquet")
    df_weights = load_parquet(DATA_CLEANED_DIR / "NG_Consumption.parquet")
    if df_weights is None:
        df_weights = pd.DataFrame(columns=["date", "station", "NG_Consumption_Weight"])
    elif "date" not in df_weights.columns:
        df_weights = df_weights.reset_index(names="date")
    df_weights["date"] = pd.to_datetime(df_weights["date"])

    df_daily = pd.DataFrame()
    
    # Identify secondary weather series dynamically (OpenMeteo)
    secondary_weather_series = [
        name for name, meta in SERIES_REGISTRY.items()
        if meta.group == "Weather" and meta.primary_source == "OpenMeteo"
    ]
    
    for val_col in secondary_weather_series:
        fname = f"{val_col}.parquet"
        col_name = val_col.lower()
        s_nat = _aggregate_weather_metric(fname, val_col, df_weights)
        if s_nat is not None:
            df_daily[col_name] = s_nat

    if df_daily.empty:
        return {"daily": pd.DataFrame(), "monthly": pd.DataFrame()}

    for col in df_daily.columns:
        if col in ["wind", "humidity", "precip", "solar"]:
            cap_col = col.capitalize()
            save_to_parquet(
                df_daily[[col]].dropna().rename(columns={col: f"{cap_col}_national"}),
                DATA_FEATURES_DIR / f"{cap_col}_national.parquet",
                series_name=f"{cap_col}_national"
            )
            report.add_record("features", var_name=f"{cap_col}_national", path=f"data/interim/features/{cap_col}_national.parquet")
    anomalies = pd.DataFrame(index=df_daily.index)
    for col in df_daily.columns:
        s = df_daily[col].dropna()
        anomalies[f"{col}_anomaly"] = s - s.rolling(window=1825, min_periods=1825).mean()

    for val_col in secondary_weather_series:
        col_lower = val_col.lower()
        if f"{col_lower}_anomaly" in anomalies.columns:
            save_to_parquet(
                anomalies[[f"{col_lower}_anomaly"]].rename(
                    columns={f"{col_lower}_anomaly": f"{val_col}_anomaly"}
                ),
                DATA_FEATURES_DIR / f"{val_col}_anomaly.parquet",
                series_name=f"{val_col}_anomaly"
            )
            report.add_record("features", var_name=f"{val_col}_anomaly", path=f"data/interim/features/{val_col}_anomaly.parquet")

    return {"daily": anomalies}


def process_disaster_anomalies(report: LogAccumulator) -> dict[str, pd.DataFrame]:
    """Process daily disaster counts and compute anomalies.

    Calculates the daily number of climate-related disasters and computes
    the anomaly relative to a rolling 5-year mean.

    Returns:
        dict[str, pd.DataFrame]: A dictionary containing 'monthly' and 'daily'
            DataFrames of the disaster anomalies.
    """
    fema_path = DATA_CLEANED_DIR / "FEMA_Disasters.parquet"
    report.add_record("read", " → FEMA_Disasters.parquet")
    if not fema_path.exists():
        return {"daily": pd.DataFrame(), "monthly": pd.DataFrame()}

    df_raw = pd.read_parquet(fema_path)
    if "date" in df_raw.columns:
        df_raw["date"] = pd.to_datetime(df_raw["date"])
        df_raw = df_raw.set_index("date")
    df_raw.index = pd.to_datetime(df_raw.index)

    dates = pd.date_range(start=CLIMATE_START_DATE, end=END_DATE, freq="D")
    df_daily = pd.DataFrame(index=dates)
    df_daily.index.name = "date"

    if (
        "disasterNumber" in df_raw.columns
        or "incidentType" in df_raw.columns
        or "FEMA_Disasters" in df_raw.columns
    ):
        df_daily["Disaster_count"] = (
            df_raw.groupby(level=0).size().reindex(dates, fill_value=0)
        )
    elif "Disaster_total_count" in df_raw.columns:
        df_daily["Disaster_count"] = df_raw.reindex(dates)[
            "Disaster_total_count"
        ].fillna(0)
    else:
        df_daily["Disaster_count"] = 0

    save_to_parquet(
        df_daily[["Disaster_count"]], DATA_FEATURES_DIR / "Disaster_count.parquet", series_name="Disaster_count"
    )
    if 'report' in locals():
        report.add_record("features", var_name="Disaster_count", path="data/interim/features/Disaster_count.parquet")
    df_daily["Disaster_anomaly"] = (
        df_daily["Disaster_count"]
        - df_daily["Disaster_count"].rolling(window=1825, min_periods=1825).mean()
    )
    df_daily["Disaster_anomaly"] = df_daily["Disaster_anomaly"].fillna(0)

    save_to_parquet(
        df_daily[["Disaster_anomaly"]], DATA_FEATURES_DIR / "Disaster_anomaly.parquet", series_name="Disaster_anomaly"
    )
    if 'report' in locals():
        report.add_record("features", var_name="Disaster_anomaly", path="data/interim/features/Disaster_anomaly.parquet")
    return {"daily": df_daily}


def process_eia_storage_deviation(report: LogAccumulator) -> dict[str, pd.Series]:
    """Compute the deviation of natural gas storage from its 5-year seasonal average.

    Merges modern (2010-2024) and legacy (1994-2009) series to create a spliced storage
    history. Then calculates the weekly deviation and aggregates it to monthly.

    Returns:
        dict[str, pd.Series]: A dictionary containing 'weekly' and 'monthly'
            storage deviations.
    """
    p_modern = DATA_CLEANED_DIR / "NG_Storage_v2.parquet"
    report.add_record("read", " → NG_Storage_v2.parquet")
    s_modern = pd.Series(dtype=float)
    if p_modern.exists():
        s_modern = pd.read_parquet(p_modern).set_index("date")["NG_Storage_v2"]
        s_modern.index = pd.to_datetime(s_modern.index)

    p_legacy = DATA_CLEANED_DIR / "NG_Storage_v1.parquet"
    report.add_record("read", " → NG_Storage_v1.parquet")
    s_legacy = pd.Series(dtype=float)
    if p_legacy.exists():
        s_legacy = pd.read_parquet(p_legacy).set_index("date")["NG_Storage_v1"]
        s_legacy.index = pd.to_datetime(s_legacy.index)

    w_grid = pd.date_range("1994-01-01", END_DATE, freq="W-THU")
    storage = pd.Series(index=w_grid, dtype=float)
    if not s_modern.empty:
        storage = storage.combine_first(s_modern)
    if not s_legacy.empty:
        storage = storage.combine_first(s_legacy)

    storage = storage.dropna().sort_index()
    if storage.empty:
        return {"weekly": pd.Series(dtype=float), "monthly": pd.Series(dtype=float)}

    df_temp = storage.to_frame("NG_Storage")
    idx = pd.DatetimeIndex(df_temp.index)
    df_temp["week"] = idx.isocalendar().week
    df_temp["year"] = idx.isocalendar().year
    df_temp = df_temp.sort_values(["week", "year"])
    df_temp["avg_5y_seasonal"] = df_temp.groupby("week")["NG_Storage"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=2).mean()
    )

    df_temp = df_temp.sort_index()
    df_temp["avg_5y_seasonal"] = df_temp["avg_5y_seasonal"].ffill()
    dev = storage - df_temp["avg_5y_seasonal"]
    dev.name = "Storage_Dev"

    save_to_parquet(
        storage.to_frame("NG_Storage"), DATA_COMPUTATIONS_DIR / "NG_Storage_spliced.parquet", series_name="NG_Storage"
    )
    if 'report' in locals():
        report.add_record("features", var_name="NG_Storage", path="data/interim/computations/NG_Storage_spliced.parquet")
    save_to_parquet(dev.to_frame(), DATA_FEATURES_DIR / "Storage_Dev.parquet", series_name="Storage_Dev")
    if 'report' in locals():
        report.add_record("features", var_name="Storage_Dev", path="data/interim/features/Storage_Dev.parquet")

    return {"weekly": dev}


def splice_and_aggregate_financials(report: LogAccumulator) -> pd.DataFrame:
    """Splice and aggregate various financial time series to daily business frequency.

    Merges and forward-fills WTI, Brent, USD Index, VIX, HH Spot, EURUSD (spliced
    with DEM), Gold (spliced with XAU), and Natural Gas Futures. Also imputes
    missing OVX values using a regression on WTI realized volatility.

    Returns:
        pd.DataFrame: A DataFrame containing the aggregated monthly financial variables.
    """
    b_idx = pd.bdate_range(COLLECTION_START_DATE, END_DATE)
    df = pd.DataFrame(index=b_idx)
    df.index.name = "date"

    for fname in [
        "WTI_Price.parquet",
        "Brent_Price.parquet",
        "Dollar_Index.parquet",
        "VIX.parquet",
        "HH_Spot.parquet",
        "OVX.parquet",
    ]:
        path = DATA_CLEANED_DIR / fname
        if path.exists():
            s = pd.read_parquet(path)
            if "date" in s.columns:
                s["date"] = pd.to_datetime(s["date"])
                s = s.set_index("date")
            else:
                s.index = pd.to_datetime(s.index)
            col_name = s.columns[0]
            df[col_name] = s.reindex(df.index).ffill()

    # EURUSD
    p_eur = DATA_CLEANED_DIR / "EURUSD.parquet"
    p_dem = DATA_CLEANED_DIR / "DEMUSD.parquet"
    report.add_record("read", " → EURUSD.parquet")
    report.add_record("read", " → DEMUSD.parquet")
    if p_eur.exists():
        s_eur = pd.read_parquet(p_eur)
        s_eur["date"] = (
            pd.to_datetime(s_eur["date"]) if "date" in s_eur.columns else s_eur.index
        )
        s_eur = s_eur.set_index("date")["EURUSD"]
        if p_dem.exists():
            s_dem = pd.read_parquet(p_dem)
            s_dem["date"] = (
                pd.to_datetime(s_dem["date"])
                if "date" in s_dem.columns
                else s_dem.index
            )
            s_dem = 1.95583 / s_dem.set_index("date")["DEMUSD"]
            b_grid = pd.date_range(COLLECTION_START_DATE, END_DATE, freq="B")
            s_dem_d = s_dem.reindex(b_grid).ffill()
            save_to_parquet(s_dem_d.to_frame("DEMUSD"), DATA_COMPUTATIONS_DIR / "DEMUSD_scaled.parquet", series_name="DEMUSD")
            if 'report' in locals():
                report.add_record("features", var_name="DEMUSD", path="data/interim/computations/DEMUSD_scaled.parquet")
            s_eur = s_eur.combine_first(s_dem_d).dropna()
        df["EURUSD"] = s_eur.reindex(df.index).ffill()

    # Gold
    p_gold = DATA_CLEANED_DIR / "Gold_Price.parquet"
    p_xau = DATA_CLEANED_DIR / "XAU.parquet"
    report.add_record("read", " → Gold_Price.parquet")
    report.add_record("read", " → XAU.parquet")
    if p_gold.exists():
        s_gold = pd.read_parquet(p_gold)
        s_gold["date"] = (
            pd.to_datetime(s_gold["date"]) if "date" in s_gold.columns else s_gold.index
        )
        s_gold = s_gold.set_index("date")["Gold_Price"]
        if p_xau.exists():
            s_xau = pd.read_parquet(p_xau)
            s_xau["date"] = (
                pd.to_datetime(s_xau["date"])
                if "date" in s_xau.columns
                else s_xau.index
            )
            s_xau = s_xau.set_index("date")["XAU"]
            # Scale both series at the same date: the first gold futures observation (splice date).
            splice_date = s_gold.dropna().index[0]
            scale_ratio = s_gold.dropna().iloc[0] / s_xau.dropna().loc[:splice_date].iloc[-1]
            s_xau_scaled = s_xau * scale_ratio
            save_to_parquet(s_xau_scaled.to_frame("XAU"), DATA_COMPUTATIONS_DIR / "XAU_scaled.parquet", series_name="XAU")
            if 'report' in locals():
                report.add_record("features", var_name="XAU", path="data/interim/computations/XAU_scaled.parquet")
            s_gold = s_gold.combine_first(s_xau_scaled).dropna()
        df["Gold_Price"] = s_gold.reindex(df.index).ffill()

    # Futures
    p_ngc1 = DATA_CLEANED_DIR / "NG_Futures.parquet"
    p_ngf = DATA_CLEANED_DIR / "NG_Futures_NGF.parquet"
    report.add_record("read", " → NG_Futures.parquet")
    report.add_record("read", " → NG_Futures_NGF.parquet")
    if p_ngc1.exists():
        s_ngc1 = pd.read_parquet(p_ngc1)
        s_ngc1["date"] = (
            pd.to_datetime(s_ngc1["date"]) if "date" in s_ngc1.columns else s_ngc1.index
        )
        s_ngc1 = s_ngc1.set_index("date")["NG_Futures"]
        if p_ngf.exists():
            s_ngf = pd.read_parquet(p_ngf)
            s_ngf["date"] = (
                pd.to_datetime(s_ngf["date"])
                if "date" in s_ngf.columns
                else s_ngf.index
            )
            s_ngf = s_ngf.set_index("date")["NG_Futures_NGF"]
            s_ngc1 = s_ngc1.combine_first(s_ngf).dropna()
        df["NG_Futures"] = s_ngc1.reindex(df.index).ffill()

    # OVX
    if "WTI_Price" in df.columns and "OVX" in df.columns:
        s_wti = df["WTI_Price"].dropna()
        s_wti = s_wti[s_wti > 0]
        r_wti = 100 * np.log(s_wti / s_wti.shift(1))
        rv_wti_22d = np.sqrt(252 * (r_wti**2).rolling(22).mean()).dropna()

        s_ovx = df["OVX"].dropna()
        df_reg = pd.DataFrame({"ovx": s_ovx, "rv_wti": rv_wti_22d}).dropna()
        df_reg = df_reg[df_reg["rv_wti"] > 0]
        # The backcast is estimated on data known at the first forecast origin only.
        df_reg = df_reg.loc[:INITIAL_TRAIN_END]

        if len(df_reg) > 100:
            x_val = np.log(df_reg["rv_wti"].values)
            y_val = np.log(df_reg["ovx"].values)
            beta, alpha = np.polyfit(x_val, y_val, 1)
            pd.DataFrame([{
                "alpha": alpha, "beta": beta, "r_squared": np.corrcoef(x_val, y_val)[0, 1] ** 2,
                "n_obs": len(df_reg), "start": df_reg.index.min().date(), "end": df_reg.index.max().date(),
            }]).to_csv(DATA_COMPUTATIONS_DIR / "OVX_backcast_regression.csv", index=False)
            missing_ovx_idx = df.index[df["OVX"].isna()]
            if len(missing_ovx_idx) > 0:
                rv_sub = rv_wti_22d.reindex(missing_ovx_idx).ffill().bfill()
                rv_sub = np.maximum(rv_sub, 0.1)
                ovx_pred = np.exp(alpha + beta * np.log(rv_sub))
                df.loc[missing_ovx_idx, "OVX"] = ovx_pred

    for col in ["EURUSD", "Gold_Price", "OVX"]:
        if col in df.columns:
            save_to_parquet(
                df[[col]].dropna(),
                DATA_FEATURES_DIR / f"{col}.parquet",
                series_name=col
            )
            if 'report' in locals():
                report.add_record("features", var_name=col, path=f"data/interim/features/{col}.parquet")
            
    if "NG_Futures" in df.columns:
        save_to_parquet(
            df[["NG_Futures"]].dropna(), DATA_COMPUTATIONS_DIR / "NG_Futures_spliced.parquet", series_name="NG_Futures"
        )
    if 'report' in locals():
        report.add_record("features", var_name="NG_Futures", path="data/interim/computations/NG_Futures_spliced.parquet")

    monthly: dict[str, pd.Series] = {}
    for c in [
        "WTI_Price",
        "Brent_Price",
        "EURUSD",
        "Dollar_Index",
        "Gold_Price",
        "HH_Spot",
        "NG_Futures",
    ]:
        if c in df.columns:
            monthly[c] = df[c].resample("ME").last()

    for c in ["OVX", "VIX"]:
        if c in df.columns:
            monthly[c] = df[c].resample("ME").mean()

    df_m = pd.DataFrame(monthly)
    return df_m


def compute_basis(
    df_financial_monthly: pd.DataFrame, df_futures_daily: pd.DataFrame
) -> pd.Series:
    """Compute the basis spread between Henry Hub spot price and nearby futures.

    The basis spread represents the difference between the physical spot price
    and the nearby futures contract, proxying physical market tightness and convenience yield.

    Args:
        df_financial_monthly (pd.DataFrame): Monthly financial data containing 'HH_Spot'.
        df_futures_daily (pd.DataFrame): Daily futures data containing the spliced NG futures.

    Returns:
        pd.Series: A monthly pandas Series of the computed basis spread.
    """
    # The Basis Spread represents the difference between the physical spot price (Henry Hub) 
    # and the nearby futures contract. It serves as a proxy for physical market tightness and convenience yield.
    if "HH_Spot" not in df_financial_monthly.columns:
        return pd.Series(dtype=float, name="Basis")
    spot = df_financial_monthly["HH_Spot"]
    fut_col = "NG_Futures" if "NG_Futures" in df_futures_daily.columns else None
    if fut_col is None:
        return pd.Series(dtype=float, name="Basis")
    futures_m = df_futures_daily[fut_col].resample("ME").last()
    basis = (spot - futures_m).dropna()
    basis.name = "Basis_Spread"
    return basis


def compute_futures_returns(report: LogAccumulator) -> pd.DataFrame:
    """Compute investable monthly returns and realized variance of nearby NG futures.

    The nearby contract expires three trading days before the delivery month. The position
    rolls into the second contract (RNGC2) at the close of the day before expiry, so the last
    trading day, often distorted by delivery squeezes, is never held. On the expiry day and
    on the next day (when the nearby price switches contract), returns are computed on the new
    contract. Once the second contract is no longer published (EIA stopped in April 2024),
    the position is flat on these two days.

    Returns:
        pd.DataFrame: Monthly 'Futures_Return' (simple return) and 'Futures_RV'
            (sum of squared daily log returns).
    """
    c1 = load_parquet(DATA_COMPUTATIONS_DIR / "NG_Futures_spliced.parquet").iloc[:, 0]
    trading_days = pd.concat(
        [load_parquet(DATA_CLEANED_DIR / f"{f}.parquet").iloc[:, 0] for f in ("NG_Futures", "NG_Futures_NGF")],
        axis=1,
    ).dropna(how="all").index
    c1 = c1.reindex(trading_days).dropna()
    c2 = load_parquet(DATA_CLEANED_DIR / "NG_Futures_C2.parquet").iloc[:, 0].reindex(c1.index)

    log_ret = np.log(c1).diff()
    for _, days in c1.groupby(c1.index.to_period("M")):
        if len(days) < 10:
            continue
        expiry = days.index[-3]
        pos = c1.index.get_loc(expiry)
        c2_before, c2_expiry = c2.iloc[pos - 1], c2.iloc[pos]
        log_ret.iloc[pos] = np.log(c2_expiry / c2_before) if pd.notna(c2_before * c2_expiry) else 0.0
        if pos + 1 < len(c1):
            log_ret.iloc[pos + 1] = np.log(c1.iloc[pos + 1] / c2_expiry) if pd.notna(c2_expiry) else 0.0

    log_ret = log_ret.dropna()
    out = pd.DataFrame({
        "Futures_Return": np.exp(log_ret.resample("ME").sum()) - 1.0,
        "Futures_RV": (log_ret**2).resample("ME").sum(),
    })
    out.index.name = "date"
    save_to_parquet(out, DATA_COMPUTATIONS_DIR / "NG_Futures_Returns.parquet")
    report.add_record("features", var_name="NG_Futures_Returns", path="data/interim/computations/NG_Futures_Returns.parquet")
    return out


def compute_behavioral_variables(monthly_index: pd.DatetimeIndex, report: LogAccumulator) -> pd.DataFrame:
    """Computes behavioral finance proxy variables (SAD, January dummy).

    - SAD (Seasonal Affective Disorder): Proxies mood-driven seasonality by 
      calculating the number of night hours exceeding the summer baseline 
      (assuming latitude of New York, 40°N). Uses standard astronomical 
      solar declination formulas.

    Args:
        monthly_index (pd.DatetimeIndex): The monthly temporal index.

    Returns:
        pd.DataFrame: A dataframe containing 'SAD' and 'January_dummy'.
    """
    LAT_RAD = np.radians(40.0)
    MAX_DAYLIGHT_HRS = 14.5
    rows: list[dict] = []
    for date in monthly_index:
        doy = date.dayofyear
        decl = -23.45 * np.cos(np.radians(360.0 * (doy + 10) / 365.0))
        cos_w = np.clip(-np.tan(LAT_RAD) * np.tan(np.radians(decl)), -1.0, 1.0)
        daylight_hrs = 2.0 * np.degrees(np.arccos(cos_w)) / 15.0
        night_hrs = 24.0 - daylight_hrs
        sad = max(0.0, night_hrs - (24.0 - MAX_DAYLIGHT_HRS))
        rows.append(
            {
                "date": date,
                "SAD": round(sad, 4),
                "January_dummy": int(date.month == 1),
            }
        )
    df_beh = pd.DataFrame(rows).set_index("date")
    for col in df_beh.columns:
        save_to_parquet(df_beh[[col]], DATA_FEATURES_DIR / f"{col}.parquet", series_name=col)
        if report:
            report.add_record("features", var_name=col, path=f"data/interim/features/{col}.parquet")
    return df_beh


def process_wti_brent_rv(report: LogAccumulator) -> pd.DataFrame:
    """Compute and save monthly realized volatility for WTI and Brent crude oil.

    Loads the respective price series, computes log returns, and calculates
    the monthly realized volatility for each.

    Returns:
        pd.DataFrame: A DataFrame containing the RV of WTI and Brent.
    """
    out: dict[str, pd.Series] = {}
    for label, col, fname in [
        ("WTI", "WTI_Price", "WTI_Price.parquet"),
        ("Brent", "Brent_Price", "Brent_Price.parquet"),
    ]:
        res = compute_assets_rv(label, col, fname, report)
        if res:
            out[f"{label}_RV"] = res["rv"]
    if not out:
        return pd.DataFrame()
    df_out = pd.DataFrame(out)
    for col in df_out.columns:
        save_to_parquet(df_out[[col]], DATA_FEATURES_DIR / f"{col}.parquet", series_name=col)
        report.add_record("features", var_name=col, path=f"data/interim/features/{col}.parquet")
    return df_out


# %% ===========================================================================
# Consolidation
# ==============================================================================


def _load_and_merge(
    file_list: list[Path], index_range: pd.DatetimeIndex
) -> pd.DataFrame:
    """Load multiple parquet files and merge them along a specified datetime index.

    Args:
        file_list (list[Path]): A list of file paths to parquet files.
        index_range (pd.DatetimeIndex): The target date range for reindexing.

    Returns:
        pd.DataFrame: A merged and reindexed DataFrame containing all columns
            from the input files.
    """
    df_out = pd.DataFrame(index=index_range)
    for path in file_list:
        df = load_parquet(path)
        if df is not None:
            dt_idx = pd.DatetimeIndex(pd.to_datetime(df.index))
            if index_range.freqstr == "ME" or index_range.freqstr == "M":
                dt_idx = dt_idx.to_period("M").to_timestamp() + pd.offsets.MonthEnd(0)
            df.index = dt_idx
            df = df.loc[~df.index.duplicated(keep="last")]
            for col in df.columns:
                if col not in df_out.columns:
                    df_out[col] = df.reindex(df_out.index)[col]
    return df_out

def build_monthly_aggregates(report: LogAccumulator) -> None:
    """Build _monthly.parquet aggregates for all non-monthly variables in the registry."""
    log.debug("  [Aggregates] Building _monthly.parquet for non-monthly variables...")
    
    for var_name, meta in VARIABLE_REGISTRY.items():
        if meta.frequency == "monthly":
            continue
            
        p_feat = DATA_FEATURES_DIR / f"{var_name}.parquet"
        p_clean = DATA_CLEANED_DIR / f"{var_name}.parquet"
        
        path_to_load = p_feat if p_feat.exists() else (p_clean if p_clean.exists() else None)
        if not path_to_load:
            continue
            
        df = pd.read_parquet(path_to_load)
        if df.empty:
            continue
            
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
        else:
            df.index = pd.to_datetime(df.index)
            
        col_to_agg = var_name
        if col_to_agg not in df.columns:
            if len(df.columns) == 1:
                col_to_agg = df.columns[0]
            else:
                continue
                
        # Determine aggregation method based on group and name
        method = "last"
        if meta.group == "Volatility":
            method = "mean"
        elif meta.group == "Energy":
            method = "mean"
        elif meta.group == "Weather":
            if any(x in var_name for x in ["CDD", "HDD", "Precip", "Solar", "Disaster"]):
                method = "sum"
            else:
                method = "mean"
        
        resampled = df[col_to_agg].resample("ME")
        if method == "sum":
            s_m = resampled.sum(min_count=1)
        elif method == "mean":
            s_m = resampled.mean()
        else:
            s_m = resampled.last()
            
        s_m.name = f"{var_name}_monthly"
        save_to_parquet(s_m.to_frame(), DATA_FEATURES_DIR / f"{var_name}_monthly.parquet", series_name=s_m.name)
        if report:
            report.add_record("features", var_name=s_m.name, path=f"data/interim/features/{s_m.name}.parquet")





def _print_step2a_report(report: LogAccumulator):
    print_section_header("STEP 2A — Build Dependent and Exogenous Variables, and Consolidate")
    log.info("1. Read cleaned series (from data/cleaned/).")
    for msg in report.metrics["read"]:
        log.info(msg.get("message", "") if isinstance(msg, dict) else msg)
    log.info("2. Build the dependent variable HH_Spot_RV.")
    print_table_header(["Variable", "Subfolder (data/interim/)", "File"], [30, 26, 35])
    for msg in report.metrics["rv"]:
        if isinstance(msg, dict):
            p = str(msg.get("path", ""))
            parts = p.split("/")
            subfolder = parts[-2] if len(parts) >= 2 else ""
            filename = parts[-1]
            print_table_row([msg.get("var_name"), subfolder, filename], [30, 26, 35])
        else:
            log.info(msg)
            
    log.info("3. Construct exogenous features (HDD/CDD, Storage Deviations, Spliced Futures).")
    print_table_header(["Variable", "Subfolder (data/interim/)", "File"], [30, 26, 35])
    for msg in report.metrics["features"]:
        if isinstance(msg, dict):
            p = str(msg.get("path", ""))
            parts = p.split("/")
            subfolder = parts[-2] if len(parts) >= 2 else ""
            filename = parts[-1]
            print_table_row([msg.get("var_name"), subfolder, filename], [30, 26, 35])
        else:
            log.info(msg)
    log.info("4. Consolidate into specific frequencies (daily_business, daily_calendar, weekly, monthly).")
    log.info("OUTPUTS (consolidated datasets)")
    for msg in report.metrics["consolidated"]:
        log.info(msg.get("message", "") if isinstance(msg, dict) else msg)
    log.info("STEP 2A complete.")


# %% ===========================================================================
# Orchestrator — run_step2a
# ==============================================================================

def run_step2a(
    collection_start_date: str = COLLECTION_START_DATE, end_date: str = END_DATE
) -> dict[str, pd.DataFrame]:
    report = LogAccumulator()
    """Execute the full construction of the dependent variable HH_Spot_RV, exogenous variables, and grouping.

    Args:
        collection_start_date (str, optional): The start date for output variables.
            Defaults to COLLECTION_START_DATE.
        end_date (str, optional): The end date for output variables.
            Defaults to END_DATE.

    Returns:
        dict[str, pd.DataFrame]: A dictionary mapping frequency names (e.g., 'daily', 'monthly')
            to their consolidated DataFrames.
    """
    
    DATA_VARIABLES_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Dependent Variable
    res_hh = compute_assets_rv("NG", "HH_Spot", "HH_Spot.parquet", report)
    if not res_hh:
        log.error("Failed to compute HH Spot RV.")
        rv = pd.Series(dtype=float, name="HH_Spot_RV")
    else:
        rv = res_hh["rv"]
        rv.name = "HH_Spot_RV"
        save_to_parquet(rv.to_frame(), DATA_FEATURES_DIR / "HH_Spot_RV.parquet", series_name="HH_Spot_RV")
        report.add_record("rv", var_name="HH_Spot_RV", path="data/interim/features/HH_Spot_RV.parquet")

        # 2. Exogenous Variables
    process_hdd_cdd_weighted(report)
    process_secondary_weather_weighted(report)
    process_disaster_anomalies(report)
    process_eia_storage_deviation(report)
    df_financial_monthly = splice_and_aggregate_financials(report)

    # Investable returns for the economic utility evaluation (Step 7)
    compute_futures_returns(report)

    # Monthly spot returns (descriptive only: the spot price is not investable)
    if "HH_Spot" in df_financial_monthly.columns:
        hh_m = df_financial_monthly["HH_Spot"].dropna()
        hh_returns = np.log(hh_m / hh_m.shift(1)).dropna()
        save_to_parquet(hh_returns.to_frame("HH_Spot_Returns"), DATA_COMPUTATIONS_DIR / "HH_Spot_Returns.parquet", series_name="HH_Spot_Returns")
        report.add_record("features", var_name="HH_Spot_Returns", path="data/interim/computations/HH_Spot_Returns.parquet")

    df_fut = pd.DataFrame()
    p_fut = DATA_COMPUTATIONS_DIR / "NG_Futures_spliced.parquet"
    if p_fut.exists():
        df_fut = pd.read_parquet(p_fut).rename(columns={"NG_Futures_spliced": "NG_Futures"})
        if "date" in df_fut.columns:
            df_fut["date"] = pd.to_datetime(df_fut["date"])
            df_fut = df_fut.set_index("date")

    basis = compute_basis(df_financial_monthly, df_fut)
    if not basis.empty:
        save_to_parquet(basis.to_frame(), DATA_FEATURES_DIR / "Basis_Spread.parquet", series_name="Basis_Spread")
        report.add_record("features", var_name="Basis_Spread", path="data/interim/features/Basis_Spread.parquet")

    m_idx = pd.date_range(collection_start_date, end_date, freq="ME")
    compute_behavioral_variables(m_idx, report)

    process_wti_brent_rv(report)

    build_monthly_aggregates(report)
    
        # 3. Consolidation
    consolidated_results: dict[str, pd.DataFrame] = {}
    frequencies = {
        "daily_business": pd.bdate_range(collection_start_date, end_date),
        "daily_calendar": pd.date_range(collection_start_date, end_date, freq="D"),
        "weekly": pd.date_range(collection_start_date, end_date, freq="W-THU"),
        "monthly": pd.date_range(collection_start_date, end_date, freq="ME"),
    }

    freq_files = {freq: [] for freq in frequencies}
    for var_name, meta in VARIABLE_REGISTRY.items():
        if meta.is_target:
            continue
            
        if meta.frequency in freq_files:
            feat_path = DATA_FEATURES_DIR / f"{var_name}.parquet"
            clean_path = DATA_CLEANED_DIR / f"{var_name}.parquet"
            if feat_path.exists():
                freq_files[meta.frequency].append(feat_path)
            elif clean_path.exists():
                freq_files[meta.frequency].append(clean_path)

        # AUTOMATIC INCLUSION OF _monthly EQUIVALENTS
        # If the primary series is high frequency, we check if its monthly aggregated
        # version was generated and saved as _monthly.parquet by the step2a functions.
        if meta.frequency != "monthly":
            monthly_feat_path = DATA_FEATURES_DIR / f"{var_name}_monthly.parquet"
            if monthly_feat_path.exists():
                freq_files["monthly"].append(monthly_feat_path)

    log.debug("4. Save consolidated datasets.")
    for freq, idx in frequencies.items():
        idx.name = "date"
        if not freq_files[freq]:
            continue
        df_merged = _load_and_merge(freq_files[freq], idx)
        

        df_save = df_merged.reset_index()
        df_save["date"] = pd.to_datetime(df_save["date"]).dt.date
        df_save.to_parquet(DATA_VARIABLES_DIR / f"{freq}.parquet", index=False)
        consolidated_results[freq] = df_merged
        report.add_record("consolidated", f" → {freq}.parquet ({df_merged.shape[0]}, {df_merged.shape[1]}) saved in data/interim/variables/")

    _print_step2a_report(report)
    return consolidated_results


# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_step2a()
