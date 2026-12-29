"""
==============================================================================
External API Clients & Fetchers

Description:
    Consolidates network communication functions for asynchronous and 
    sequential retrieval of raw data via various external APIs (FRED, EIA, 
    Yahoo, NOAA, Open-Meteo, FEMA, GitHub).

Methodology:
    - Defines robust fetchers with automatic retries, backoff, and timeouts.
    - Handles asynchronous requests for high-throughput APIs.

Assumptions:
    - The host machine has stable outbound network access.
    - API keys provided in .env are valid and have sufficient quota.

Inputs:
    - Data : API Endpoints and connection parameters
    - File : .env (API Keys)

Outputs:
    - Data : JSON responses or raw DataFrames from APIs

Execution:
    Not directly executable - Imported by the pipeline.
    Example: `from core_py.infra.api_clients import _fetch_fred_series`
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import io
import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import openmeteo_requests
import requests_cache

from core_py.analytics.metadata import SERIES_REGISTRY
from core_py.config import (
    COLLECTION_START_DATE,
    DEFAULT_HTTP_HEADERS,
    DEFAULT_HTTP_TIMEOUT,
    EIA_API_KEY,
    END_DATE,
    FRED_API_KEY,
)
from fredapi import Fred
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger(__name__)

# %% ===========================================================================
# API Configuration & Base Components
# ==============================================================================

# Setup the Open-Meteo API client globally with HTTP cache only.
# NOTE: No automatic retry wrapper — rate-limit retries are handled
# explicitly inside _fetch_open_meteo_chunk to avoid burning quota
# with silent urllib3 retry storms on 429 responses.
_om_cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
openmeteo_client = openmeteo_requests.Client(session=_om_cache_session)  # type: ignore[arg-type]

# Fallback session for explicit HTTP requests if needed
_global_session = requests.Session()
fred = Fred(api_key=FRED_API_KEY)


def _fetch_with_fallbacks(callables: list[tuple[str, Callable[[], Any]]]) -> Any:
    """Execute a list of fallback callables sequentially until one succeeds."""
    for name, func in callables:
        try:
            log.debug(f"  Attempting: {name}...")
            result = func()
            if result is not None and not (isinstance(result, (pd.Series, pd.DataFrame)) and result.empty):
                return result
        except Exception as exc:
            log.warning(f"  {name} error: {exc}")
    log.error("All fallback sources failed.")
    return None


# %% ===========================================================================
# Specific Data Fetchers
# ==============================================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
)
def _fetch_eia_series(
    url: str,
    series_id: str,
    col_name: str | None = None,
    frequency: str = "daily",
    start_date: str = COLLECTION_START_DATE,
    end_date: str = END_DATE,
) -> pd.Series:
    """Fetch all pages from an EIA API v2 endpoint for a given series ID."""
    import time
    time.sleep(1.0)  # Async throttling to prevent rate limiting
    
    records: list[dict] = []
    offset = 0
    length = 5000
    while True:
        params: dict[str, Any] = {
            "api_key": EIA_API_KEY,
            "frequency": frequency,
            "data[0]": "value",
            "start": start_date,
            "end": end_date,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": length,
        }
        
        # Support dynamic facets if series_id is formatted like "process=VGM0;duoarea=NUS"
        if "=" in series_id:
            for facet in series_id.split(";"):
                if "=" in facet:
                    k, v = facet.split("=", 1)
                    params[f"facets[{k}][]"] = v
        else:
            params["facets[series][]"] = series_id
            
        resp = requests.get(url, params=params, timeout=45)
        resp.raise_for_status()
        data = resp.json().get("response", {}).get("data", [])
        if not data:
            break
        records.extend(data)
        if len(data) < length:
            break
        offset += length

    if not records:
        return pd.Series(dtype=float, name=col_name)

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["period"])
    target_col = col_name or "value"
    df[target_col] = pd.to_numeric(df["value"], errors="coerce")
    s = df.set_index("date")[target_col].sort_index()
    s.index.name = "date"
    return s


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
)
def _fetch_fred_series(
    series_id: str,
    col_name: str | None = None,
    observation_start: str = COLLECTION_START_DATE,
    observation_end: str = END_DATE,
) -> pd.Series:
    """Fetch a single series from FRED via fredapi."""
    s = fred.get_series(
        series_id, observation_start=observation_start, observation_end=observation_end
    )
    if col_name:
        s.name = col_name
    s.index = pd.to_datetime(s.index)
    s.index.name = "date"
    return s


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
)
def _fetch_yfinance_series(
    ticker_symbol: str,
    start_date: str = COLLECTION_START_DATE,
    end_date: str = END_DATE,
    col_name: str | None = None,
) -> pd.Series:
    """Fetch daily closing price series for a given ticker from Yahoo Finance."""
    df = yf.download(ticker_symbol, start=start_date, end=end_date, progress=False)[
        ["Close"]
    ]
    if df.empty:
        return pd.Series(dtype=float, name=col_name)
    s = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s.index.name = "date"
    if col_name:
        s.name = col_name
    return s.sort_index()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=4, max=20),
    retry=retry_if_exception_type(Exception),
)
def _fetch_excel_from_url(
    url: str,
    engine: str | None = None,
    sheet_name: str | int = 0,
    header: int = 0,
) -> pd.DataFrame:
    """Download an Excel file from a remote URL via HTTP GET and parse with pandas."""
    resp = requests.get(url, timeout=DEFAULT_HTTP_TIMEOUT, headers=DEFAULT_HTTP_HEADERS)
    resp.raise_for_status()
    kwargs: dict = {"header": header}
    if sheet_name is not None:
        kwargs["sheet_name"] = sheet_name
    if engine:
        kwargs["engine"] = engine
    return pd.read_excel(io.BytesIO(resp.content), **kwargs)


def _fetch_uncertainty_index(
    index_name: str,
    fred_code: str | None,
    excel_urls: str | list[str] | None,
    excel_engine: str = "openpyxl",
    excel_kwargs: dict | None = None,
    column_keywords: tuple[str, ...] | None = None,
    date_processing_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.Series | None:
    """Generic function to fetch uncertainty indices with FRED and Excel fallbacks."""
    callables = []

    if fred_code:
        def try_fred():
            s = _fetch_fred_series(fred_code, col_name=index_name)
            log.debug(f" → {index_name} downloaded via FRED API ({fred_code}: {len(s):,} obs)")
            return s
        callables.append((f"FRED {fred_code}", try_fred))

    if excel_urls:
        urls = [excel_urls] if isinstance(excel_urls, str) else excel_urls
        for url in urls:
            def try_url(u=url):
                kwargs = excel_kwargs or {}
                df = _fetch_excel_from_url(u, engine=excel_engine, **kwargs)
                
                if date_processing_fn:
                    df = date_processing_fn(df)
                
                if column_keywords:
                    col = next(
                        (c for c in df.columns if any(kw.lower() in c.lower() for kw in column_keywords) and c not in ("Year", "Month")),
                        None
                    )
                else:
                    col = next((c for c in df.columns if index_name.lower() in c.lower() or c.upper() in (index_name, f"{index_name}C", f"{index_name}H")), None)

                if col:
                    s = pd.to_numeric(df[col], errors="coerce").rename(index_name)
                    log.debug(f" → {index_name} downloaded via Excel fallback (column='{col}')")
                    return s
                return None
            callables.append((f"Excel URL {url.split('/')[-1][:20]}", try_url))

    res = _fetch_with_fallbacks(callables)
    if isinstance(res, pd.DataFrame) and not res.empty:
        return res.iloc[:, 0]
    return res if isinstance(res, pd.Series) else None


def _fetch_alfred_vintages(series_id: str) -> pd.DataFrame:
    """Fetch every published value of a FRED series, with the date it was published.

    Args:
        series_id (str): The FRED series code.

    Returns:
        pd.DataFrame: Columns 'date', 'start' and 'end' (validity period of the value), 'value'.
    """
    vintages: list[str] = requests.get(
        "https://api.stlouisfed.org/fred/series/vintagedates",
        params={"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json", "limit": 10000},
        timeout=60,
    ).json()["vintage_dates"]
    # Before the sample, only the last vintage matters; the API accepts 2,000 vintages at most.
    before = [v for v in vintages if v < COLLECTION_START_DATE]
    realtime_start = before[-1] if before else vintages[0]
    records: list[dict] = []
    offset = 0
    while True:
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json",
                "realtime_start": realtime_start, "realtime_end": "9999-12-31",
                "observation_start": COLLECTION_START_DATE, "observation_end": END_DATE,
                "limit": 100000, "offset": offset,
            },
            timeout=120,
        )
        if not resp.ok:  # the default message would write the API key to the logs
            raise RuntimeError(f"ALFRED request failed for {series_id} (HTTP {resp.status_code})")
        batch = resp.json()["observations"]
        records.extend(batch)
        offset += len(batch)
        if len(batch) < 100000:
            break
    df = pd.DataFrame(records)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df.rename(columns={"realtime_start": "start", "realtime_end": "end"})[
        ["date", "start", "end", "value"]
    ].dropna()


def _value_at(vintages: pd.DataFrame, date: pd.Timestamp, vintage: str) -> float:
    """Return the value of an observation as known on a given vintage date (NaN if unknown)."""
    known = vintages[(vintages["date"] == date) & (vintages["start"] <= vintage) & (vintages["end"] >= vintage)]
    return float(known["value"].iloc[0]) if len(known) else float("nan")


def _fetch_fred_first_release(series_id: str, difference: str) -> tuple[pd.Series, pd.DataFrame]:
    """Build a monthly series whose changes are those first published.

    The change of month t is measured inside the first vintage containing month t, so that
    rebasing and later revisions never enter the data. Months published before the first
    archived vintage use that vintage. Changes are chained from the first available level.

    M2REAL is only archived since 2014: it is rebuilt from its components (M2SL deflated by
    CPIAUCSL), each taken in the vintage available when the later of the two is published.

    Args:
        series_id (str): The FRED series code.
        difference (str): 'log' (growth rates) or 'level' (first differences).

    Returns:
        tuple[pd.Series, pd.DataFrame]: The chained series and the publication dates.
    """
    components = ["M2SL", "CPIAUCSL"] if series_id == "M2REAL" else [series_id]
    data = [_fetch_alfred_vintages(c) for c in components]

    months = pd.date_range(COLLECTION_START_DATE, END_DATE, freq="MS")
    rows = []
    for t in months:
        releases = [d.loc[d["date"] == t, "start"] for d in data]
        if any(r.empty for r in releases):
            continue
        vintage = max(r.min() for r in releases)
        values = [(_value_at(d, t, vintage), _value_at(d, t - pd.DateOffset(months=1), vintage)) for d in data]
        current, previous = values[0]
        if len(values) == 2:
            current, previous = (values[0][k] / values[1][k] * 100 for k in (0, 1))
        change = np.log(current / previous) if difference == "log" else current - previous
        rows.append({"series": series_id, "date": t, "release_date": vintage, "value": current, "change": change})

    releases_df = pd.DataFrame(rows)
    changes = releases_df.set_index("date")["change"].copy()
    first = releases_df["value"].iloc[0]
    changes.iloc[0] = 0.0
    if changes.isna().any():
        raise ValueError(f"{series_id}: missing first-release change")
    level = first * np.exp(changes.cumsum()) if difference == "log" else first + changes.cumsum()
    level.name = series_id
    return level, releases_df


def _fetch_noaa_cdo_station_chunk(
    station_id: str,
    start_date: str,
    end_date: str,
    session: requests.Session,
    headers: dict,
) -> list[dict]:
    """Fetch raw TMAX/TMIN records for a single station and date window from NOAA CDO API v2.

    Args:
        station_id (str): The NOAA station ID (e.g., 'GHCND:USW00094728').
        start_date (str): The start date of the chunk in YYYY-MM-DD format.
        end_date (str): The end date of the chunk in YYYY-MM-DD format.
        session (requests.Session): The active requests session used for the API call.
        headers (dict): The HTTP headers including the API token.

    Returns:
        list[dict]: A list of dictionary records containing the weather data.
    """
    BASE_URL = str(SERIES_REGISTRY["HDD"].primary_url)
    TIMEOUT = (8, 60)
    params = {
        "datasetid": "GHCND",
        "stationid": station_id,
        "datatypeid": "TMAX,TMIN",
        "startdate": start_date,
        "enddate": end_date,
        "limit": 1000,
        "units": "standard",  # Fahrenheit
    }
    r = session.get(BASE_URL, headers=headers, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json().get("results", [])


_OPEN_METEO_MINUTELY_WAIT_S: int = 65  # seconds to wait after a minutely rate-limit hit
_OPEN_METEO_MAX_MINUTELY_RETRIES: int = 5  # max consecutive minutely retries per chunk


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=4, max=20),
    retry=retry_if_exception_type(requests.RequestException),
)
def _fetch_open_meteo_chunk(
    lat: float, lon: float, c_start: str, c_end: str
) -> tuple[pd.DataFrame | None, bool]:
    """Fetch a single date chunk for coordinates from Open-Meteo Historical Weather API.

    Handles two distinct API rate-limit tiers:
    - **Minutely limit**: waits ``_OPEN_METEO_MINUTELY_WAIT_S`` seconds then retries
      up to ``_OPEN_METEO_MAX_MINUTELY_RETRIES`` times before giving up on this chunk.
    - **Hourly limit**: immediately signals the caller via ``is_limited=True`` so the
      outer loop can skip remaining work and avoid burning further quota.

    Args:
        lat (float): The latitude of the location.
        lon (float): The longitude of the location.
        c_start (str): The start date of the chunk in YYYY-MM-DD format.
        c_end (str): The end date of the chunk in YYYY-MM-DD format.

    Returns:
        tuple[pd.DataFrame | None, bool]: A tuple containing:
            - A date-indexed pandas DataFrame with weather variables, or None if failed.
            - A boolean flag indicating if an **hourly** API rate limit was reached
              (caller should pause all further requests until the next hour).
    """
    url = str(SERIES_REGISTRY["Wind"].primary_url)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": c_start,
        "end_date": c_end,
        "daily": ["wind_speed_10m_max", "relative_humidity_2m_mean", "precipitation_sum", "shortwave_radiation_sum"],
        "temperature_unit": "fahrenheit",
        "timezone": "auto"
    }

    responses = None  # guaranteed to be set before use; None signals exhausted retries
    for minutely_attempt in range(1, _OPEN_METEO_MAX_MINUTELY_RETRIES + 1):
        try:
            responses = openmeteo_client.weather_api(url, params=params)
            break  # Success — exit the minutely-retry loop
        except openmeteo_requests.OpenMeteoRequestsError as e:
            reason = str(e)
            if "minute" in reason.lower():
                log.warning(
                    f"      Open-Meteo minutely limit reached (attempt {minutely_attempt}/"
                    f"{_OPEN_METEO_MAX_MINUTELY_RETRIES}): '{reason}'. "
                    f"Waiting {_OPEN_METEO_MINUTELY_WAIT_S}s before retrying..."
                )
                time.sleep(_OPEN_METEO_MINUTELY_WAIT_S)
                if minutely_attempt == _OPEN_METEO_MAX_MINUTELY_RETRIES:
                    log.warning(
                        "      Open-Meteo minutely limit persists after max retries. "
                        "Skipping this chunk (not halting collection)."
                    )
                    return None, False  # Chunk skipped — caller keeps going
                continue
            # Hourly (or unknown) quota — signal caller to halt further requests
            log.warning(
                f"      Open-Meteo quota reached: '{reason}'. Halting Open-Meteo collection."
            )
            return None, True

    if responses is None:
        # All minutely retries exhausted without a successful response
        log.warning("      Open-Meteo: no response after all minutely retries. Skipping chunk.")
        return None, False

    # Process first location
    response = responses[0]
    daily = response.Daily()
    if daily is None:
        raise RuntimeError("Open-Meteo response is missing 'daily' data.")

    v0, v1, v2, v3 = (daily.Variables(i) for i in range(4))
    if v0 is None or v1 is None or v2 is None or v3 is None:
        raise RuntimeError("Open-Meteo response is missing expected daily variables.")

    daily_data = {
        "date": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit="s", utc=True),
            end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left"
        ).tz_localize(None),  # Make naive to match previous behavior
        "Wind": v0.ValuesAsNumpy(),
        "Humidity": v1.ValuesAsNumpy(),
        "Precip": v2.ValuesAsNumpy(),
        "Solar": v3.ValuesAsNumpy()
    }

    df_chunk = pd.DataFrame(data=daily_data).set_index("date")
    return df_chunk, False


def _fetch_openfema_disasters(
    start_date: str = COLLECTION_START_DATE,
    end_date: str = END_DATE,
    climate_incidents: tuple[str, ...] = (
        "Hurricane",
        "Severe Storm",
        "Flood",
        "Fire",
        "Snowstorm",
        "Tornado",
        "Severe Ice Storm",
        "Tropical Storm",
        "Coastal Storm",
        "Winter Storm",
        "Freezing",
        "Drought",
    ),
) -> pd.DataFrame:
    """Download complete disaster data via CSV to bypass API JSON timeouts.

    Args:
        start_date (str, optional): Start date in YYYY-MM-DD format. Defaults to COLLECTION_START_DATE.
        end_date (str, optional): End date in YYYY-MM-DD format. Defaults to END_DATE.
        climate_incidents (tuple[str, ...], optional): A tuple of incident types to filter for. Defaults to climate-related disasters.

    Returns:
        pd.DataFrame: A DataFrame containing the filtered disaster declarations.
    """

    url = str(SERIES_REGISTRY["FEMA_Disasters"].primary_url)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    log.debug(
        "  [OpenFEMA API] Downloading full database via CSV to bypass 503 errors..."
    )

    try:
        # Request generous timeout (60s) as file is ~15MB
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()

        # Read CSV directly into memory
        df = pd.read_csv(io.StringIO(r.text), low_memory=False)

    except requests.exceptions.RequestException as exc:
        log.error(f"  [OpenFEMA API] CSV download failed: {exc}")
        return pd.DataFrame()

    log.debug("  [OpenFEMA API] Raw data downloaded. Filtering locally...")

    # 1. Ultra-fast filtering by dates
    # Filter FEMA dates (ISO8601) textually without heavy conversion
    start_str = f"{start_date}T00:00:00.000Z"
    end_str = f"{end_date}T23:59:59.000Z"

    mask_dates = (df["declarationDate"] >= start_str) & (
        df["declarationDate"] <= end_str
    )

    # 2. Filter by incident types
    mask_incidents = df["incidentType"].isin(climate_incidents)

    # Apply masks
    df_filtered = df[mask_dates & mask_incidents].copy()

    # 3. Select target columns

    cols_to_keep = [
        "disasterNumber",
        "declarationDate",
        "incidentType",
        "placeCode",
    ]

    final_cols = [col for col in cols_to_keep if col in df_filtered.columns]

    df_final = df_filtered[final_cols].copy()

    log.debug(
        f"  [OpenFEMA API] Success: {len(df_final)} geographical records extracted."
    )

    return df_final


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
)
def _fetch_github_repo_files(owner: str, repo: str) -> list[str]:
    """Query GitHub REST API for file names in root directory of a repository.

    Args:
        owner (str): The repository owner (user or organization).
        repo (str): The repository name.

    Returns:
        list[str]: A list of file names found in the root directory.
    """
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/"
    try:
        r_git = requests.get(url, timeout=10)
        if r_git.status_code == 200:
            return [
                f["name"] for f in r_git.json() if isinstance(f, dict) and f.get("name")
            ]
    except Exception as exc:  # noqa: BLE001
        log.warning(f"Error: {exc}")
    return []


def _fetch_eia_excel(url: str, series_code: str) -> pd.Series:
    """Download an EIA Excel file and extract a specific series by its code.
    
    Reads the Excel file dynamically. Looks for the exact series code in the
    header (usually row 2 in 'Data 1' sheet for EIA files).
    For the legacy series 'NW_EPG0_SAO_R48_BCF', it filters the dates strictly
    up to 2009-12-31 to seamlessly splice with the EIA API v2 modern data.

    Args:
        url (str): The URL of the EIA Excel file.
        series_code (str): The exact code of the series to extract (e.g., NW_EPG0_SAO_R48_BCF).

    Returns:
        pd.Series: A date-indexed pandas Series containing the extracted data.
    """
    try:
        # Load the Data 1 sheet, skipping the first row (the title row). The second row contains the codes.
        df = pd.read_excel(url, sheet_name="Data 1", header=1)
        
        if series_code not in df.columns:
            # Fallback search if exact column matching fails due to whitespace
            found_col = next((c for c in df.columns if series_code in str(c)), None)
            if not found_col:
                log.warning(f"  Column containing '{series_code}' not found in the Excel file.")
                return pd.Series(dtype=float, name=series_code)
            series_code = found_col

        date_col = next((c for c in df.columns if str(c).lower().strip() in ["date", "sourcekey"]), None)
        if not date_col:
            log.warning("  Date column not found in the Excel file.")
            return pd.Series(dtype=float, name=series_code)
            
        df = df[[date_col, series_code]].rename(columns={date_col: "date"})
        
        # Drop the first row which contains descriptions (e.g. 'Date' under 'Sourcekey')
        df = df.iloc[1:].copy()
        
        df["date"] = pd.to_datetime(df["date"])
        
        # Filter for the legacy period if this is the legacy series
        if "NW_EPG0_SAO_R48_BCF" in series_code:
            end_date = pd.to_datetime("2009-12-31")
            df = df[(df["date"] <= end_date)]
            
        s = df.set_index("date")[series_code]
        s.index.name = "date"
        s.name = series_code
        return s.sort_index()
    except Exception as exc:  # noqa: BLE001
        log.warning(f"  Failed to fetch EIA storage from Excel: {exc}")
        return pd.Series(dtype=float, name=series_code)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
)
def _fetch_eia_seds_csv(url: str, msn_code: str) -> pd.DataFrame:
    """Fetch EIA SEDS data from CSV and extract a specific MSN code.
    
    Args:
        url (str): The URL of the EIA SEDS CSV file.
        msn_code (str): The MSN code to extract (e.g., NGRCP).

    Returns:
        pd.DataFrame: A DataFrame with columns ['year', 'state', msn_code].
    """
    try:
        # Load the CSV, low_memory=False because the SEDS file has many columns
        df = pd.read_csv(url, low_memory=False)
        
        # Filter for the specific MSN code
        df = df[df["MSN"] == msn_code].copy()
        
        # Identify year columns (those that are numeric, like "1960" to "2024")
        year_cols = [c for c in df.columns if str(c).isdigit()]
        
        # Keep only State and year columns
        cols_to_keep = ["State"] + year_cols
        df = df[cols_to_keep]
        
        # Melt the dataframe to get 'year', 'state', 'value'
        df_melted = df.melt(
            id_vars=["State"],
            value_vars=year_cols,
            var_name="year",
            value_name=msn_code,
        )
        
        df_melted = df_melted.rename(columns={"State": "state"})
        df_melted["year"] = pd.to_numeric(df_melted["year"], errors="coerce")
        df_melted[msn_code] = pd.to_numeric(df_melted[msn_code], errors="coerce")
        
        # Drop rows with NaN years or values
        df_melted = df_melted.dropna(subset=["year", msn_code])
        df_melted["year"] = df_melted["year"].astype(int)
        
        # Filter based on COLLECTION_START_DATE year
        start_year = int(str(COLLECTION_START_DATE).split("-")[0])
        df_melted = df_melted[df_melted["year"] >= start_year]
        
        # Convert year to date
        df_melted["date"] = pd.to_datetime(df_melted["year"].astype(str) + "-01-01")
        
        # Rename msn_code to NG_Consumption
        df_melted = df_melted.rename(columns={msn_code: "NG_Consumption"})
        
        return df_melted[["date", "state", "NG_Consumption"]]
    except Exception as exc:  # noqa: BLE001
        log.warning(f"  Failed to fetch EIA SEDS CSV: {exc}")
        return pd.DataFrame(columns=["date", "state", "NG_Consumption"])


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
)
def _fetch_bundesbank_csv(
    url: str,
    col_name: str | None = None,
) -> pd.Series:
    """Fetch historical exchange rate data from Bundesbank custom CSV endpoint.
    
    Filters data to only include dates >= COLLECTION_START_DATE.
    """
    try:
        import io
        import requests
        
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        
        # The Bundesbank CSV has a variable-length metadata header.
        # We find the first row that looks like a date (YYYY-MM-DD).
        data_lines = []
        for line in response.text.splitlines():
            if len(line) >= 10 and line[:4].isdigit() and line[4] == '-' and line[7] == '-':
                data_lines.append(line)
                
        if not data_lines:
            log.warning(f"  Bundesbank CSV format unexpected for {col_name} (No dates found).")
            return pd.Series(dtype=float, name=col_name)
            
        csv_content = "\n".join(data_lines)
        df = pd.read_csv(
            io.StringIO(csv_content),
            sep=";",
            header=None,
            usecols=[0, 1],
            names=["date", "value"],
            decimal=","
        )
        
        df["date"] = pd.to_datetime(df["date"])
        
        # Truncate to COLLECTION_START_DATE
        start_date = pd.to_datetime(COLLECTION_START_DATE)
        df = df[df["date"] >= start_date]
        
        # Replace German comma decimals with dots and convert to float
        df["value"] = df["value"].astype(str).str.replace(",", ".")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        
        s = df.set_index("date")["value"].sort_index()
        s.name = col_name
        return s
    except Exception as exc:  # noqa: BLE001
        log.warning(f"  Failed to fetch Bundesbank CSV: {exc}")
        return pd.Series(dtype=float, name=col_name)
