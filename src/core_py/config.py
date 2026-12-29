"""
==============================================================================
Configuration Registry

Description:
    Central configuration file for the ETL data pipeline. Defines all 
    absolute project paths, sample period bounds, and API constants.
    It also loads secrets from the local .env file.

Methodology:
    - Centralizes all path definitions utilizing pathlib for OS-independence.
    - Loads environment variables upon initialization.

Assumptions:
    - The .env file exists in the project root with the required keys.
    - The directory structure aligns with the path definitions.

Inputs:
    - File : .env (API keys)

Outputs:
    - Variables : Configuration constants

Execution:
    Not directly executable - Imported by the pipeline.
    Example: `from core_py.config import DATA_RAW_DIR`
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================
import os
from dataclasses import dataclass
from pathlib import Path

from core_py.analytics.metadata import SERIES_REGISTRY, VARIABLE_REGISTRY
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# %% ===========================================================================
# Project Paths
# ==============================================================================
# Root = 3 levels above this file  (src/python/config.py → project root)
ROOT_DIR         = Path(__file__).resolve().parent.parent.parent
DATA_RAW_DIR              = ROOT_DIR / "data" / "raw"
DATA_INTERIM_DIR          = ROOT_DIR / "data" / "interim"
DATA_CLEANED_DIR          = DATA_INTERIM_DIR / "cleaned"   # Step 1b (Cleaned raw series)
DATA_FEATURES_DIR         = DATA_INTERIM_DIR / "features"  # Step 2b (Engineered features)
DATA_COMPUTATIONS_DIR     = DATA_INTERIM_DIR / "computations" # Step 2b (Intermediate files)
DATA_VARIABLES_DIR        = DATA_INTERIM_DIR / "variables" # Step 2c (Consolidated datasets)
DATA_FINAL_DIR            = ROOT_DIR / "data" / "final"
DATA_MIDAS_DIR            = DATA_FINAL_DIR / "midas_matrices" # Step 4 (MIDAS lag matrices)
DATA_TRANSFORMED_DIR      = DATA_FINAL_DIR / "transformed_variables" # Step 3 (Transformed multi-frequency datasets)
OUTPUT_TABLES            = ROOT_DIR / "output" / "tables"
OUTPUT_FIGURES           = ROOT_DIR / "output" / "figures"
ANOMALIES_DIR            = OUTPUT_TABLES / "quality_anomalies"


# %% ===========================================================================
# Sample Period
# ==============================================================================
COLLECTION_START_DATE = "1996-08-01"  # Pre-sample coverage for differencing & lag initialization
CLIMATE_START_DATE    = "1991-12-01"  # Extended 5-year coverage for weather/disaster rolling anomalies
START_DATE            = "1998-02-28"  # Target dissertation sample period
END_DATE              = "2024-12-31"
INITIAL_TRAIN_END     = "2012-01-31"  # First forecast origin: any parameter estimated once uses data up to here only
SEDS_PUBLICATION_LAG_YEARS = 2        # State gas consumption of year Y is only known during year Y+1

# %% ===========================================================================
# API Keys
# ==============================================================================
# Set as environment variables, or replace the defaults below.
FRED_API_KEY = os.getenv("FRED_API_KEY")
NOAA_API_KEY = os.getenv("NOAA_API_KEY")
EIA_API_KEY  = os.getenv("EIA_API_KEY")

# %% ===========================================================================
# MIDAS Parameters
# ==============================================================================
MIDAS_LAGS_DAILY_BUSINESS  = 22   # ~1 trading month of daily lags
MIDAS_LAGS_DAILY_CALENDAR  = 31   # Full month including weekends/holidays
MIDAS_LAGS_WEEKLY = 4    # ~4 weekly lags per month



# %% ===========================================================================
# NOAA Weather Stations & Gas-Consumption Weights
# ==============================================================================
# Weights approximate share of residential gas consumption by city.
# Source: EIA State Energy Data System (SEDS) — residential natural gas.

@dataclass
class WeatherStation:
    id: str
    name: str
    state: str
    lat: float
    lon: float

NOAA_STATIONS: dict[str, WeatherStation] = {
    "GHCND:USW00094789": WeatherStation("GHCND:USW00094789", "New York JFK", "NY", 40.6413, -73.7781),
    "GHCND:USW00094846": WeatherStation("GHCND:USW00094846", "Chicago O'Hare", "IL", 41.9742, -87.9073),
    "GHCND:USW00012960": WeatherStation("GHCND:USW00012960", "Houston Intercont", "TX", 29.9802, -95.3397),
    "GHCND:USW00014739": WeatherStation("GHCND:USW00014739", "Boston Logan", "MA", 42.3601, -71.0096),
    "GHCND:USW00094847": WeatherStation("GHCND:USW00094847", "Detroit Metro", "MI", 42.2162, -83.3554),
    "GHCND:USW00013874": WeatherStation("GHCND:USW00013874", "Atlanta Hartsfield", "GA", 33.6407, -84.4277),
    "GHCND:USW00023174": WeatherStation("GHCND:USW00023174", "Los Angeles LAX", "CA", 33.9416, -118.4085),
    "GHCND:USW00013739": WeatherStation("GHCND:USW00013739", "Philadelphia Intl", "PA", 39.8729, -75.2437),
    "GHCND:USW00014922": WeatherStation("GHCND:USW00014922", "Minneapolis", "MN", 44.8848, -93.2223),
    "GHCND:USW00014820": WeatherStation("GHCND:USW00014820", "Cleveland Hopkins", "OH", 41.4108, -81.8498),
}



# Backward compatibility helpers
FRED_MD_SERIES: dict[str, int] = {
    k: VARIABLE_REGISTRY[k].tcode 
    for k, v in SERIES_REGISTRY.items() 
    if v.primary_source == "FRED_MD" and k in VARIABLE_REGISTRY
}


# %% ===========================================================================
# Central Network Configuration & External API Endpoints
# ==============================================================================
DEFAULT_HTTP_TIMEOUT = 45
DEFAULT_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


GAS_BASINS = ["Haynesville", "Marcellus", "Utica", "Appalachia"]

CPU_GITHUB_REPO_OWNER = "dkaenzig"
CPU_GITHUB_REPO_NAME = "Climate-Policy-Uncertainty-Index"
CPU_CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/dkaenzig/Climate-Policy-Uncertainty-Index/main/cpu_2026-05.xlsx",
    "https://raw.githubusercontent.com/dkaenzig/Climate-Policy-Uncertainty-Index/main/cpu_2026-01.xlsx",
]

