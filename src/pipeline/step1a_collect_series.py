"""
==============================================================================
STEP 1A — Raw Data Collection (Multi-source & Multi-frequency)

Description:
    Collects raw time series data from various APIs and generic sources
    (FRED, EIA, Yahoo, NOAA, FEMA, FRED_MD) to build the foundational dataset.

Methodology:
    - Dynamically spawn parallel workers to fetch generic series.
    - Execute specialized logic for complex datasets (NOAA, FEMA, FRED_MD).

Assumptions:
    - Series are collected "as is" with no transformation, aggregation, or
      imputation applied at this stage.

Inputs:
    - Config : config.py (API Endpoints, Keys)
    - Metadata : metadata.py (SERIES_REGISTRY)

Outputs:
    - Data : data/raw/*_raw.parquet (One file per collected series)

Execution:
    $ PYTHONPATH=src uv run python src/pipeline/step1a_collect_series.py
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import concurrent.futures
import csv
import logging
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import requests
from core_py.analytics.metadata import SERIES_REGISTRY
from core_py.config import (
    CLIMATE_START_DATE,
    COLLECTION_START_DATE,
    CPU_CANDIDATE_URLS,
    CPU_GITHUB_REPO_NAME,
    CPU_GITHUB_REPO_OWNER,
    DATA_RAW_DIR,
    EIA_API_KEY,
    END_DATE,
    FRED_MD_SERIES,
    NOAA_API_KEY,
    NOAA_STATIONS,
)
from core_py.infra.api_clients import (
    _fetch_bundesbank_csv,
    _fetch_eia_series,
    _fetch_fred_first_release,
    _fetch_fred_series,
    _fetch_github_repo_files,
    _fetch_eia_excel,
    _fetch_eia_seds_csv,
    _fetch_noaa_cdo_station_chunk,
    _fetch_open_meteo_chunk,
    _fetch_openfema_disasters,
    _fetch_uncertainty_index,
    _fetch_with_fallbacks,
    _fetch_yfinance_series,
)
from core_py.infra.io_utils import load_parquet, save_to_parquet
from core_py.infra.reporting import LogAccumulator, print_section_header, print_table_header, print_table_row
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

log = logging.getLogger(__name__)


# %% ===========================================================================
# Helpers — Private General
# ==============================================================================


def _parse_year_month_index(df: pd.DataFrame) -> pd.DataFrame:
    """Build a monthly DatetimeIndex from integer Year and Month columns.

    Args:
        df (pd.DataFrame): A DataFrame containing 'Year' and 'Month' columns.

    Returns:
        pd.DataFrame: The DataFrame with a new monthly 'date' DatetimeIndex.
    """
    mask = (
        pd.to_numeric(df["Year"], errors="coerce").notna()
        & pd.to_numeric(df["Month"], errors="coerce").notna()
    )
    df = df[mask].copy()
    df["Year"] = df["Year"].astype(int)
    df["Month"] = df["Month"].astype(int)
    df["date"] = pd.to_datetime(df[["Year", "Month"]].assign(Day=1)) + pd.offsets.MonthEnd(0)
    return df.set_index("date")


def _date_chunks(start: str, end: str, chunk_years: int = 5) -> list[tuple[str, str]]:
    """Split the [start, end] interval into sub-ranges of at most chunk_years years.

    Args:
        start (str): The start date in YYYY-MM-DD format.
        end (str): The end date in YYYY-MM-DD format.
        chunk_years (int, optional): The maximum number of years per chunk. Defaults to 5.

    Returns:
        list[tuple[str, str]]: A list of (start_date, end_date) string tuples for each chunk.
    """
    s = pd.to_datetime(start)
    e = pd.to_datetime(end)
    chunks: list[tuple[str, str]] = []
    curr = s
    while curr <= e:
        curr_end = min(
            curr + pd.DateOffset(years=chunk_years) - pd.Timedelta(days=1), e
        )
        chunks.append((curr.strftime("%Y-%m-%d"), curr_end.strftime("%Y-%m-%d")))
        curr = curr_end + pd.Timedelta(days=1)
    return chunks


# %% ===========================================================================
# Complex Source — Weather & Disasters (NOAA, Open-Meteo, FEMA)
# ==============================================================================


def collect_noaa_temperature_daily(report: LogAccumulator) -> pd.DataFrame:
    """Download daily TMIN/TMAX for each station defined in NOAA_STATIONS via
    the NOAA CDO API v2 (requires a free API token).

    Cache-first, per station: only the stations of NOAA_STATIONS missing from
    HDD_raw.parquet and CDD_raw.parquet are downloaded.
    Delete both files to force a fresh download.

    Derived variables per station:
      T_avg_F  = (TMAX + TMIN) / 2  [°F]
      HDD      = max(0, 65 − T_avg_F)   — heating degree days
      CDD      = max(0, T_avg_F − 65)   — cooling degree days

    Output files:
        HDD_raw.parquet: columns [date, HDD, station, weight]
        CDD_raw.parquet: columns [date, CDD, station, weight]
        Both in long format (one row per station per day).

    Returns:
        pd.DataFrame: A long-format DataFrame with columns [HDD, CDD, station, weight]
            representing daily multi-station temperature data.
    """
    hdd_path = DATA_RAW_DIR / "HDD_raw.parquet"
    cdd_path = DATA_RAW_DIR / "CDD_raw.parquet"

    df_cached = None
    cached_stations: set[str] = set()
    if hdd_path.exists() and cdd_path.exists():
        df_cached = pd.read_parquet(hdd_path).merge(
            pd.read_parquet(cdd_path), on=["date", "station"], how="inner", validate="one_to_one"
        ).rename(columns={"HDD_raw": "HDD", "CDD_raw": "CDD"})
        cached_stations = set(df_cached["station"].unique())
        if {st.name for st in NOAA_STATIONS.values()} <= cached_stations:
            for var in ("HDD_raw", "CDD_raw"):
                report.add_record("series", var_name=var, obs=f"{len(df_cached):,}", source="Local", action="Loaded")
            return df_cached

    log.debug("1C — Downloading NOAA temperature data (HDD/CDD)...")

    headers = {"token": NOAA_API_KEY}
    session = requests.Session()
    retry = Retry(
        total=1, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))  # type: ignore[arg-type]

    all_frames: list[pd.DataFrame] = []

    for station_id, station in NOAA_STATIONS.items():
        station_name = station.name
        if station_name in cached_stations:
            continue
        log.debug(f"  Station: {station_name}  ({station_id})")
        chunks: list[pd.DataFrame] = []

        current = pd.Timestamp(CLIMATE_START_DATE)
        end_ts = pd.Timestamp(END_DATE)

        while current <= end_ts:
            chunk_end = min(
                current + pd.DateOffset(years=1) - pd.Timedelta(days=1),
                end_ts,
            )
            c_start_str = current.strftime("%Y-%m-%d")
            c_end_str = chunk_end.strftime("%Y-%m-%d")
            try:
                records = _fetch_noaa_cdo_station_chunk(
                    station_id, c_start_str, c_end_str, session, headers
                )
                if records:
                    chunks.append(pd.DataFrame(records))
                time.sleep(0.5)  # Respect NOAA rate limit (5 req/s max)
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    f"    Error {station_name} "
                    f"[{current:%Y-%m}–{chunk_end:%Y-%m}]: {exc}"
                )
            current = chunk_end + pd.Timedelta(days=1)

        if not chunks:
            log.warning(f"  No data for station {station_name} — skipping")
            continue

        df_st = pd.concat(chunks, ignore_index=True)
        df_st["date"] = pd.to_datetime(df_st["date"])
        pivot = df_st.pivot_table(
            index="date",
            columns="datatype",
            values="value",
            aggfunc=lambda x: x.iloc[0],
        )
        if {"TMAX", "TMIN"}.issubset(pivot.columns):
            pivot["T_avg_F"] = (pivot["TMAX"] + pivot["TMIN"]) / 2
            pivot["HDD"] = (65 - pivot["T_avg_F"]).clip(lower=0)
            pivot["CDD"] = (pivot["T_avg_F"] - 65).clip(lower=0)
            pivot["station"] = station_name
            all_frames.append(pivot[["HDD", "CDD", "station"]])
            log.debug(f" → {station_name}: {len(pivot):,} days")

    if not all_frames:
        log.error("No NOAA data collected. Check NOAA_API_KEY.")
        return pd.DataFrame()

    df_all = pd.concat(all_frames)
    if df_cached is not None:
        df_cached["date"] = pd.to_datetime(df_cached["date"])
        df_all = pd.concat([df_cached.set_index("date")[["HDD", "CDD", "station"]], df_all])
        df_all.index.name = "date"

    # Save HDD_raw.parquet & CDD_raw.parquet
    df_hdd = df_all[["HDD", "station"]].copy().reset_index()
    save_to_parquet(df_hdd, DATA_RAW_DIR / "HDD_raw.parquet", series_name="HDD", label="NOAA CDO API v2")
    report.add_record("series", var_name="HDD_raw", obs=f"{len(df_hdd):,}", source="NOAA_CDO (GHCND)", action="Downloaded & saved")

    df_cdd = df_all[["CDD", "station"]].copy().reset_index()
    save_to_parquet(df_cdd, DATA_RAW_DIR / "CDD_raw.parquet", series_name="CDD", label="NOAA CDO API v2")
    report.add_record("series", var_name="CDD_raw", obs=f"{len(df_cdd):,}", source="NOAA_CDO (GHCND)", action="Downloaded & saved")

    return df_all


def collect_secondary_weather_daily(report: LogAccumulator) -> pd.DataFrame:
    """Download daily wind speed, relative humidity, precipitation, and solar radiation
    for each station defined in NOAA_STATIONS via the Open-Meteo Historical Weather API.

    Cache-first: if weather parquet files already exist, load and return them.

    Returns:
        pd.DataFrame: A date-indexed DataFrame containing the secondary weather variables
            (Wind, Humidity, Precip, Solar) for all stations.
    """
    weather_paths = {
        "Wind": DATA_RAW_DIR / "Wind_raw.parquet",
        "Humidity": DATA_RAW_DIR / "Humidity_raw.parquet",
        "Precip": DATA_RAW_DIR / "Precip_raw.parquet",
        "Solar": DATA_RAW_DIR / "Solar_raw.parquet",
    }
    cached_stations = set()
    df_cached = None
    if all(p.exists() for p in weather_paths.values()):
        log.debug("1C (Ext.) — Open-Meteo Weather: loading existing cache to check for missing stations...")
        dfs = [pd.read_parquet(p) for p in weather_paths.values()]
        df_cached = dfs[0][["date", "station"]].copy()
        for var, df_var in zip(weather_paths.keys(), dfs):
            df_cached[f"{var}_raw"] = df_var[f"{var}_raw"]
            
        cached_stations = set(df_cached["station"].unique())
        
        if len(cached_stations) >= len(NOAA_STATIONS):
            log.debug("  Secondary weather data fully cached. Skipping collection.")
            for var in weather_paths.keys():
                report.add_record("series", var_name=f"{var}_raw", obs=f"{len(df_cached):,}", source="Local", action="Loaded")
            return df_cached
        else:
            log.info(f"  Partial cache found ({len(cached_stations)}/{len(NOAA_STATIONS)} stations). Resuming collection for missing stations...")

    log.debug("1C (Ext.) — Downloading missing secondary weather data from Open-Meteo...")
    all_frames: list[pd.DataFrame] = []
    hourly_rate_limited = False  # True once the hourly quota is exhausted

    for station in NOAA_STATIONS.values():
        station_name = station.name
        if station_name in cached_stations:
            log.debug(f"  Station: {station_name} already cached. Skipping.")
            continue

        if hourly_rate_limited:
            log.warning(
                f"  Skipping station {station_name} (hourly Open-Meteo limit active — "
                "restart the pipeline after the next full hour to resume)."
            )
            continue

        lat, lon = station.lat, station.lon
        log.debug(f"  Station: {station_name} ({lat}, {lon})")
        station_frames: list[pd.DataFrame] = []

        for c_start, c_end in _date_chunks(
            CLIMATE_START_DATE, END_DATE, chunk_years=30
        ):
            if hourly_rate_limited:
                log.warning(
                    f"  Skipping remaining chunks for {station_name} (hourly Open-Meteo limit reached)."
                )
                break

            df_chunk, is_limited = _fetch_open_meteo_chunk(lat, lon, c_start, c_end)
            if is_limited:
                hourly_rate_limited = True
            if df_chunk is not None:
                station_frames.append(df_chunk)
            time.sleep(1.5)  # Polite delay

        if station_frames:
            df_station = pd.concat(station_frames).sort_index()
            df_station["station"] = station_name
            all_frames.append(df_station.reset_index())
            log.debug(f" → {station_name}: {len(df_station):,} days")

        # Persist partial results immediately so progress is not lost on interruption
        if hourly_rate_limited and all_frames:
            log.warning(
                "  Hourly Open-Meteo quota reached — saving partial results and exiting "
                "weather collection. Re-run the pipeline after the next full hour to complete."
            )
            break

    if not all_frames:
        if df_cached is not None:
            log.warning("No new Open-Meteo data collected. Returning partial cache.")
            return df_cached
        log.error("No Open-Meteo data collected.")
        return pd.DataFrame()


    df_new = pd.concat(all_frames, ignore_index=True)
    if df_cached is not None:
        df_all = pd.concat([df_cached, df_new], ignore_index=True)
    else:
        df_all = df_new

    # Save each series in its own individual parquet file
    for var, path in weather_paths.items():
        df_var = df_all[["date", var, "station"]].copy()
        save_to_parquet(df_var, path, series_name=var, label=f"Open-Meteo {var}")
        report.add_record("series", var_name=f"{var}_raw", obs=f"{len(df_var):,}", source="OpenMeteo (Historical)", action="Downloaded & saved")

    return df_all  # type: ignore[return-value]


def collect_fema_disasters_daily(report: LogAccumulator) -> pd.DataFrame:
    """Download natural disaster declarations from the OpenFEMA API.

    Filters for climate/weather-related incidents.
    Cache-first: if FEMA_Disasters_raw.parquet already exists, load and return it.

    Returns:
        pd.DataFrame: A DataFrame containing filtered natural disaster declarations,
            sorted by date.
    """
    cache_path = DATA_RAW_DIR / "FEMA_Disasters_raw.parquet"
    cached = load_parquet(cache_path, set_date_index=False)
    if cached is not None:
        log.debug(
            "1C (FEMA) — FEMA Disasters: loading from cache (delete to re-download)..."
        )
        report.add_record("series", var_name="FEMA_Disasters_raw", obs=f"{len(cached):,}", source="Local", action="Loaded")
        return cached

    log.debug("1C (FEMA) — Downloading disaster declarations from OpenFEMA...")
    df_raw = _fetch_openfema_disasters(CLIMATE_START_DATE, END_DATE)

    if df_raw.empty:
        log.error("No FEMA disaster data collected.")
        return pd.DataFrame()

    df_raw["date"] = pd.to_datetime(df_raw["declarationDate"]).dt.tz_localize(None)
    df_raw = df_raw.rename(columns={"incidentType": "FEMA_Disasters"})
    df_out = df_raw[
        ["date", "disasterNumber", "placeCode", "FEMA_Disasters"]
    ].sort_values("date")
    df_saved = save_to_parquet(df_out, cache_path, series_name="FEMA_Disasters", label="OpenFEMA API v2")
    report.add_record("series", var_name="FEMA_Disasters_raw", obs=f"{len(df_saved):,}", source="OpenFEMA", action="Downloaded & saved")
    return df_saved


# %% ===========================================================================
# Complex Source — Macroeconomics (FRED-MD)
# ==============================================================================


def collect_fred_md(report: LogAccumulator) -> pd.DataFrame:
    """Download the FRED-MD macro series as first published (ALFRED vintages).

    Revised data would let the models see information published years later. Each monthly
    change is therefore measured in the first vintage where the observation appears, and
    the changes are chained into a level series (see `_fetch_fred_first_release`).
    Series are saved as separate parquet files, with a CSV mapping them to their tcodes
    and a CSV listing the publication date of every observation.

    Returns:
        pd.DataFrame: A consolidated DataFrame of all fetched FRED-MD series.
    """
    log.debug("1G — Downloading FRED-MD series via fredapi (per-series)...")
    series_dict: dict[str, pd.Series] = {}
    first_releases: list[pd.DataFrame] = []

    def fetch_series(code):
        difference = "level" if FRED_MD_SERIES[code] == 2 else "log"
        s, releases = _fetch_fred_first_release(code, difference)
        first_releases.append(releases)
        return code, s

    with concurrent.futures.ThreadPoolExecutor(max_workers=5, thread_name_prefix="Worker") as executor:
        future_to_code = {
            executor.submit(fetch_series, code): code for code in FRED_MD_SERIES
        }
        for future in concurrent.futures.as_completed(future_to_code):
            code = future_to_code[future]
            try:
                c, s = future.result()
                series_dict[c] = s
                report.add_record("series", var_name=f"{code}_raw", obs=f"{len(s):,}", source=f"FRED_MD ({code})", action="Downloaded & saved")
            except Exception as exc:  # noqa: BLE001
                log.warning(f"  FRED-MD {code}: {exc}")

    if not series_dict:
        log.error("  FRED-MD: no series collected.")
        return pd.DataFrame()

    df = pd.DataFrame(series_dict)
    df.index = pd.to_datetime(df.index).to_period("M").to_timestamp() + pd.offsets.MonthEnd(0)
    df.index.name = "date"
    df = df.loc[COLLECTION_START_DATE:END_DATE]
    for code in df.columns:
        save_to_parquet(df[[code]], DATA_RAW_DIR / f"{code}_raw.parquet", series_name=code, label=f"FRED-MD {code}")

    pd.concat(first_releases).to_csv(DATA_RAW_DIR / "fred_md_release_dates.csv", index=False)

    with open(DATA_RAW_DIR / "fred_md_tcodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "tcode"])
        for k, v in FRED_MD_SERIES.items():
            if k in df.columns:
                w.writerow([k, v])

    log.debug(
        f" → {df.shape} FRED-MD series saved (each to its own <code_raw>.parquet)"
    )
    return df


# %% ===========================================================================
# Complex Source — Global Activity & Uncertainty (Kilian, EPU, GEPU, GPR, CPU)
# ==============================================================================


def collect_kilian_index(report: LogAccumulator) -> pd.DataFrame:
    """Download Kilian's Global Real Economic Activity Index from FRED (IGREA).

    Returns:
        pd.DataFrame: A date-indexed DataFrame containing the IGREA series, or an empty DataFrame if failed.
    """
    log.debug("1H — Downloading Kilian Global Economic Activity Index (FRED: IGREA)...")
    try:
        df = _fetch_fred_series("IGREA", col_name="Kilian_Index").to_frame()
        df_saved = save_to_parquet(df, DATA_RAW_DIR / "Kilian_Index_raw.parquet", series_name="Kilian_Index", label="FRED IGREA")
        report.add_record("series", var_name="Kilian_Index_raw", obs=f"{len(df_saved):,}", source="LutzKilian (IGREA)", action="Downloaded & saved")
        return df_saved
    except Exception as exc:  # noqa: BLE001
        log.warning(f"  FRED IGREA unavailable: {exc}")
        log.debug(" → Download manually from: https://fred.stlouisfed.org/series/IGREA")
        return pd.DataFrame()


def _fetch_epu() -> pd.Series | None:
    """EPU: U.S. Economic Policy Uncertainty (Baker, Bloom & Davis 2016)."""
    def _parse_year_month(df):
        if {"Year", "Month"}.issubset(df.columns):
            return _parse_year_month_index(df)
        return df

    return _fetch_uncertainty_index(
        index_name="EPU",
        fred_code="USEPUINDXM",
        excel_urls=str(SERIES_REGISTRY["EPU"].primary_url),
        column_keywords=("Three_Component", "EPU_Overall", "EPU", "News_Based", "Policy_Uncert", "Uncertainty_Index"),
        date_processing_fn=_parse_year_month
    )


def _fetch_gepu() -> pd.Series | None:
    """GEPU: Global Economic Policy Uncertainty."""
    def _parse_year_month(df):
        if {"Year", "Month"}.issubset(df.columns):
            return _parse_year_month_index(df)
        return df

    s = _fetch_uncertainty_index(
        index_name="GEPU",
        fred_code="GEPUCURRENT",
        excel_urls=str(SERIES_REGISTRY["GEPU"].primary_url),
        date_processing_fn=_parse_year_month
    )
    if s is not None:
        s = s.bfill()
    return s


def _fetch_gpr() -> pd.Series | None:
    """GPR: Geopolitical Risk Index (Caldara & Iacoviello 2022)."""
    def _parse_date(df):
        date_col = next((c for c in df.columns if "date" in c.lower() or "month" in c.lower()), None)
        if date_col:
            df = df.copy()  # Défragmentation de la mémoire pour supprimer le PerformanceWarning
            df["date"] = pd.to_datetime(df[date_col])
            df = df.set_index("date")
        return df

    return _fetch_uncertainty_index(
        index_name="GPR",
        fred_code=None,
        excel_urls=str(SERIES_REGISTRY["GPR"].primary_url),
        excel_engine="xlrd",
        date_processing_fn=_parse_date
    )


def _fetch_cpu() -> pd.Series | None:
    """CPU: Climate Policy Uncertainty (Gavriilidis, Känzig, Raghavan and Stock 2026)."""
    candidate_urls = list(CPU_CANDIDATE_URLS)
    files = _fetch_github_repo_files(CPU_GITHUB_REPO_OWNER, CPU_GITHUB_REPO_NAME)
    matching = [f for f in files if f.startswith("cpu_") and f.endswith(".xlsx")]
    if matching:
        latest = max(matching)
        candidate_urls.insert(
            0,
            f"https://raw.githubusercontent.com/{CPU_GITHUB_REPO_OWNER}/{CPU_GITHUB_REPO_NAME}/main/{latest}",
        )

    def _parse_cpu_date(df):
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        if date_col:
            df["date"] = pd.to_datetime(
                df[date_col].astype(str), format="%YM%m", errors="coerce"
            ) + pd.offsets.MonthEnd(0)
            df = df.dropna(subset=["date"]).set_index("date")
        return df

    return _fetch_uncertainty_index(
        index_name="CPU",
        fred_code=None,
        excel_urls=candidate_urls,
        excel_kwargs={"sheet_name": "data", "header": 0},
        column_keywords=("cpu_index_narrow", "cpu"),
        date_processing_fn=_parse_cpu_date
    )


def collect_uncertainty_indices(report: LogAccumulator) -> pd.DataFrame:
    """Download four policy/geopolitical uncertainty indices (EPU, GEPU, GPR, CPU).

    Downloads each index, merges them into a single DataFrame, and saves each
    column as a separate parquet file in the raw data directory.

    Returns:
        pd.DataFrame: A date-indexed DataFrame containing the uncertainty indices.
    """
    log.debug("1K — Downloading uncertainty indices (EPU, GEPU, GPR, CPU)...")
    fetchers = {
        "EPU": _fetch_epu,
        "GEPU": _fetch_gepu,
        "GPR": _fetch_gpr,
        "CPU": _fetch_cpu,
    }
    indices = {name: s for name, fn in fetchers.items() if (s := fn()) is not None}

    if not indices:
        log.error("No uncertainty indices collected.")
        return pd.DataFrame()

    df_unc = pd.concat(list(indices.values()), axis=1, sort=True)
    df_unc.index = pd.to_datetime(df_unc.index)
    df_unc.index.name = "date"
    df_unc = df_unc.loc[COLLECTION_START_DATE:END_DATE]

    for col in df_unc.columns:
        save_to_parquet(
            df_unc[[col]].dropna(),
            DATA_RAW_DIR / f"{col}_raw.parquet",
            series_name=col,
            label=f"Uncertainty {col}",
        )
        report.add_record("series", var_name=f"{col}_raw", obs=f"{len(df_unc[[col]].dropna()):,}", source=f"PolicyUncertainty ({col})", action="Downloaded & saved")

    return df_unc


# %% ===========================================================================
# Orchestrator — run_step1a
# ==============================================================================



def _build_callable(source: str, code: str, url: str | None, frequency: str = "daily") -> Callable[[], Any]:
    """Build a fetch callable for a generic source.

    Args:
        source (str): The name of the data source (e.g., 'FRED', 'YahooFinance', 'EIA_API_v2').
        code (str): The series code/identifier for the source.
        url (str | None): The specific URL, required for some sources like EIA.
        frequency (str): The frequency of the data, defaulting to 'daily'.

    Returns:
        Callable[[], Any]: A zero-argument function that executes the fetch when called.

    Raises:
        ValueError: If the source is unknown or if a required URL is missing.
    """
    if source == "FRED":
        return lambda: _fetch_fred_series(code)
    elif source == "YahooFinance":
        return lambda: _fetch_yfinance_series(code)
    elif source == "EIA_API_v2":
        if not url:
            raise ValueError(f"URL missing for EIA_API_v2 code {code}")
        # Map our internal frequency to EIA expected frequency
        eia_freq = "daily" if frequency.startswith("daily") else frequency
        return lambda: _fetch_eia_series(url, code, frequency=eia_freq)
    elif source == "EIA_Excel":
        if not url:
            raise ValueError(f"URL missing for EIA_Excel code {code}")
        return lambda: _fetch_eia_excel(url, code)
    elif source == "EIA_SEDS":
        if not url:
            raise ValueError(f"URL missing for EIA_SEDS code {code}")
        return lambda: _fetch_eia_seds_csv(url, code)
    elif source == "Bundesbank":
        if not url:
            raise ValueError(f"URL missing for Bundesbank code {code}")
        return lambda: _fetch_bundesbank_csv(url, col_name=code)
    raise ValueError(f"Unknown generic source: {source}")


def _collect_generic_series(name: str, meta: Any, report: LogAccumulator) -> pd.DataFrame:
    """Collect a generic series using its primary and fallback metadata configurations.

    Args:
        name (str): The unique name of the series.
        meta (Any): The metadata object containing source, code, and URL information.

    Returns:
        pd.DataFrame: A date-indexed DataFrame of the fetched series, or empty if failed.
    """
    callables = []
    # We build a list of callable functions for the primary and fallback sources.
    # The _fetch_with_fallbacks orchestrator will try them sequentially until one succeeds.
    # Primary
    callables.append(
        (
            f"{meta.primary_source} ({meta.primary_code})",
            _build_callable(meta.primary_source, meta.primary_code, meta.primary_url, meta.frequency),
        )
    )
    # Fallback
    if meta.fallback_source and meta.fallback_code:
        callables.append(
            (
                f"{meta.fallback_source} ({meta.fallback_code})",
                _build_callable(
                    meta.fallback_source, meta.fallback_code, meta.fallback_url or meta.primary_url, meta.frequency
                ),
            )
        )

    df = _fetch_with_fallbacks(callables)
    if df is not None and not df.empty:
        if name in ("NG_Storage_v1", "NG_Storage_v2"):
            if isinstance(df, pd.Series):
                df.index = df.index + pd.Timedelta(days=6)
            else:
                if "date" in df.columns:
                    df["date"] = df["date"] + pd.Timedelta(days=6)
                else:
                    df.index = df.index + pd.Timedelta(days=6)

        df.name = meta.name
        save_to_parquet(
            df.to_frame() if isinstance(df, pd.Series) else df,
            DATA_RAW_DIR / f"{meta.name}_raw.parquet",
            series_name=meta.name,
            label=f"{meta.group} {meta.name}",
        )
        report.add_record("series", var_name=f"{meta.name}_raw", obs=f"{len(df):,}", source=f"{meta.primary_source} ({meta.primary_code})", action="Downloaded & saved")
        return df
    return pd.DataFrame()


def _print_step1a_report(report: LogAccumulator):
    print_section_header("STEP 1A — Raw Data Collection (Metadata-Driven & Hybrid)")
    if "series" in report.metrics:
        print_table_header(["Variable", "Observations", "Source", "Action"], [22, 15, 40, 20])
        for msg in report.metrics["series"]:
            if isinstance(msg, dict):
                print_table_row(
                    [msg.get("var_name"), msg.get("obs"), msg.get("source"), msg.get("action")],
                    [22, 15, 40, 20]
                )
            else:
                for line in msg.split("\n"):
                    log.info(line)
    log.info("STEP 1A complete.")


def collect_all_series(skip_noaa: bool = False) -> dict[str, pd.DataFrame]:
    report = LogAccumulator()
    """Execute all raw data collection routines (Step 1A) using a hybrid approach.

    Runs specialized collection routines for complex datasets and dynamically spawns
    parallel workers to fetch generic series based on the metadata registry.

    Args:
        skip_noaa (bool, optional): If True, skips the NOAA temperature data collection
            which can be slow. Defaults to False.

    Returns:
        dict[str, pd.DataFrame]: A dictionary mapping series names to their collected DataFrames.
    """
    
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))

    results: dict[str, pd.DataFrame] = {}


    # 1. Register complex tasks that need specialized logic
    complex_tasks = [
        ("secondary_weather", collect_secondary_weather_daily),
        ("fema_disasters", collect_fema_disasters_daily),
        ("fred_md", collect_fred_md),
        ("uncertainty", collect_uncertainty_indices),
        ("kilian", collect_kilian_index),
    ]
    if not skip_noaa:
        complex_tasks.append(("noaa", collect_noaa_temperature_daily))
    else:
        log.info("  [STEP 1A] NOAA skipped (--skip-noaa flag).")

    log.debug("Dynamically spawn parallel workers to fetch generic series.")
    # 2. Filter generic series that can be fetched automatically
    complex_sources = {
        "FRED_MD", 
        "NOAA_CDO", 
        "OpenMeteo", 
        "OpenFEMA", 
        "PolicyUncertainty",
        "GitHub",
        "LutzKilian"
    }
    
    complex_series_names = {
        name for name, meta in SERIES_REGISTRY.items()
        if meta.primary_source in complex_sources
    }

    generic_series = [
        (name, meta)
        for name, meta in SERIES_REGISTRY.items()
        if name not in complex_series_names
    ]

    # 3. Parallel Execution with ThreadPoolExecutor
    # I/O bound API requests are highly parallelizable. We use a ThreadPoolExecutor
    # to significantly reduce the pipeline wall-time by fetching independent generic series concurrently.
    with concurrent.futures.ThreadPoolExecutor(max_workers=5, thread_name_prefix="Worker") as executor:
        future_to_name = {}

        # Submit complex tasks
        for name, func in complex_tasks:
            future = executor.submit(func, report)
            future_to_name[future] = name

        # Submit generic tasks
        for name, meta in generic_series:
            log.debug(f"[{meta.group}] Scheduling download for {meta.name}...")
            future = executor.submit(_collect_generic_series, name, meta, report)
            future_to_name[future] = meta.name

        # Collect results as they complete
        for future in concurrent.futures.as_completed(future_to_name):
            name = future_to_name[future]
            try:
                results[name] = future.result()
            except Exception as exc:  # noqa: BLE001
                log.error(f"  [STEP 1A] {name} failed unexpectedly: {exc}")
                results[name] = pd.DataFrame()

    _print_step1a_report(report)
    return results


# %% ===========================================================================
# Entry point
# ==============================================================================

if __name__ == "__main__":
    import sys
    skip_noaa = "--skip-noaa" in sys.argv
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    collect_all_series(skip_noaa=skip_noaa)