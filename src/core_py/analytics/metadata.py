"""
==============================================================================
Metadata Registry

Description:
    Metadata-driven architecture module. Defines the dictionaries
    (SERIES_REGISTRY and VARIABLE_REGISTRY) that dictate how each time series
    is collected, quality-checked, and transformed.

Methodology:
    - Centralizes metadata attributes (frequency, source, tcode) in registries.
    - Used by pipeline steps to dynamically orchestrate data processing.

Assumptions:
    - The schema of the registries conforms to expected metadata fields.

Inputs:
    - None (Static configuration)

Outputs:
    - Registry : SERIES_REGISTRY
    - Registry : VARIABLE_REGISTRY

Execution:
    Not directly executable - Imported by the pipeline.
    Example: `from core_py.analytics.metadata import SERIES_REGISTRY`
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

from dataclasses import dataclass
from typing import Literal


# %% ===========================================================================
# Constants & Schema Enums
# ==============================================================================

@dataclass
class SeriesMeta:
    name: str
    description: str
    group: str
    unit: str
    frequency: Literal["daily_business", "daily_calendar", "weekly", "monthly", "annually"]
    primary_source: Literal[
        "EIA_API_v2",
        "EIA_Excel",
        "FRED",
        "FRED_MD",
        "NOAA_CDO",
        "BakerHughes",
        "YahooFinance",
        "LutzKilian",
        "PolicyUncertainty",
        "GitHub",
        "OpenMeteo",
        "OpenFEMA",
        "Bundesbank",
        "EIA_SEDS",
    ]
    primary_code: str
    primary_url: str | None = None
    fallback_source: str | None = None
    fallback_code: str | None = None
    fallback_url: str | None = None
    valid_bounds: tuple[float | None, float | None, bool] | None = None
    valid_categories: set[str] | None = None
    missing_method: str | None = None
    missing_max_gap: int | None = None
    is_splicing_source: bool = False


@dataclass
class VariableMeta:
    name: str
    description: str
    group: str
    unit: str
    frequency: Literal["daily_business", "daily_calendar", "weekly", "monthly", "annually"]
    tcode: int
    is_target: bool = False
    is_weather: bool = False
    is_spliced: bool = False
    # Months after month end before the observation is published (0 = known at month end).
    # Measured on ALFRED release dates (FEDFUNDS, INDPRO, M2REAL, PAYEMS, RPI, EPU, EMV, GEPU,
    # Kilian); EIA reports production two months later; GPR and CPU are set from their providers.
    publication_delay: int = 0


# %% ===========================================================================
# Series Registry
# ==============================================================================

SERIES_REGISTRY: dict[str, SeriesMeta] = {
    # ── Energy ──────────────────────────────────────────────────────────────

    "Gas_Rig_Count": SeriesMeta(
        name="Gas_Rig_Count",
        description="U.S. Natural Gas Rotary Rig Count",
        group="Energy",
        unit="Count",
        frequency="monthly",
        primary_source="EIA_API_v2",
        primary_code="E_ERTRRG_XR0_NUS_C",
        primary_url="https://api.eia.gov/v2/natural-gas/enr/drill/data/",
        valid_bounds=(0.0, 5000.0, False),
    ),
    "HH_Spot": SeriesMeta(
        name="HH_Spot",
        description="Henry Hub Natural Gas Spot Price",
        group="Energy",
        unit="USD/MMBtu",
        frequency="daily_business",
        primary_source="EIA_API_v2",
        primary_code="RNGWHHD",
        primary_url="https://api.eia.gov/v2/natural-gas/pri/fut/data/",
        fallback_source="FRED",
        fallback_code="DHHNGSP",
        valid_bounds=(0.1, 100.0, True),
        missing_method="ffill",
        missing_max_gap=10,
    ),
    "NG_Futures": SeriesMeta(
        name="NG_Futures",
        description="NYMEX Henry Hub Natural Gas Futures (Nearby Contract)",
        group="Energy",
        unit="USD/MMBtu",
        frequency="daily_business",
        primary_source="EIA_API_v2",
        primary_code="RNGC1",
        primary_url="https://api.eia.gov/v2/natural-gas/pri/fut/data/",
        fallback_source="YahooFinance",
        fallback_code="NG=F",
        valid_bounds=(0.1, 100.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "NG_Futures_NGF": SeriesMeta(
        name="NG_Futures_NGF",
        description="NYMEX Henry Hub Natural Gas Futures (Yahoo Finance fallback)",
        group="Energy",
        unit="USD/MMBtu",
        frequency="daily_business",
        primary_source="YahooFinance",
        primary_code="NG=F",
        valid_bounds=(0.1, 100.0, True),
        missing_method="ffill",
        missing_max_gap=5,
        is_splicing_source=True,
    ),
    "NG_Production": SeriesMeta(
        name="NG_Production",
        description="U.S. Natural Gas Marketed Production",
        group="Energy",
        unit="MMcf",
        frequency="monthly",
        primary_source="EIA_API_v2",
        primary_code="N9050US2",
        primary_url="https://api.eia.gov/v2/natural-gas/prod/sum/data/",
        valid_bounds=(0.0, 5000000.0, False),
    ),
    "NG_Storage_v1": SeriesMeta(
        name="NG_Storage_v1",
        description="U.S. Underground Natural Gas Working Storage (Legacy)",
        group="Energy",
        unit="Bcf",
        frequency="weekly",
        primary_source="EIA_Excel",
        primary_code="NW_EPG0_SAO_R48_BCF",
        primary_url="https://www.eia.gov/dnav/ng/xls/NG_STOR_WKLY_S2_W.xls",
        valid_bounds=(0.0, 10000.0, False)
    ),
    "NG_Storage_v2": SeriesMeta(
        name="NG_Storage_v2",
        description="U.S. Underground Natural Gas Working Storage (Modern)",
        group="Energy",
        unit="Bcf",
        frequency="weekly",
        primary_source="EIA_API_v2",
        primary_code="NW2_EPG0_SWO_R48_BCF",
        primary_url="https://api.eia.gov/v2/natural-gas/stor/wkly/data/",
        fallback_source="EIA_Excel",
        fallback_code="NW2_EPG0_SWO_R48_BCF",
        fallback_url="https://www.eia.gov/dnav/ng/xls/NG_STOR_WKLY_S1_W.xls",
        valid_bounds=(0.0, 10000.0, False)
    ),
    # ── Financial ──────────────────────────────────────────────────────────────
    "Brent_Price": SeriesMeta(
        name="Brent_Price",
        description="Brent Crude Oil Spot Price",
        group="Financial",
        unit="USD/barrel",
        frequency="daily_business",
        primary_source="EIA_API_v2",
        primary_code="RBRTE",
        fallback_source="FRED",
        fallback_code="DCOILBRENTEU",
        primary_url="https://api.eia.gov/v2/petroleum/pri/spt/data/",
        valid_bounds=(0.0, 300.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "DEMUSD": SeriesMeta(
        name="DEMUSD",
        description="Deutsche Mark / U.S. Dollar Exchange Rate (Bundesbank Historical)",
        group="Financial",
        unit="USD/DEM",
        frequency="daily_business",
        primary_source="Bundesbank",
        primary_code="BBEX3.D.USD.DEM.AA.AC.000",
        primary_url="https://api.statistiken.bundesbank.de/rest/data/BBEX3/D.USD.DEM.AA.AC.000?format=csv",
        valid_bounds=(0.5, 5.0, True),
        missing_method="ffill",
        missing_max_gap=5,
        is_splicing_source=True,
    ),
    "Dollar_Index": SeriesMeta(
        name="Dollar_Index",
        description="ICE U.S. Dollar Index Futures (USDX)",
        group="Financial",
        unit="Index",
        frequency="daily_business",
        primary_source="YahooFinance",
        primary_code="DX-Y.NYB",
        fallback_source="FRED",
        fallback_code="DTWEXBGS",
        valid_bounds=(10.0, 300.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "EURUSD": SeriesMeta(
        name="EURUSD",
        description="U.S. Dollars to Euro Exchange Rate",
        group="Financial",
        unit="USD/EUR",
        frequency="daily_business",
        primary_source="FRED",
        primary_code="DEXUSEU",
        valid_bounds=(0.1, 5.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "Gold_Price": SeriesMeta(
        name="Gold_Price",
        description="COMEX Gold Futures (GC=F)",
        group="Financial",
        unit="USD/troy oz",
        frequency="daily_business",
        primary_source="YahooFinance",
        primary_code="GC=F",
        valid_bounds=(10.0, 10000.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "WTI_Price": SeriesMeta(
        name="WTI_Price",
        description="WTI Crude Oil Spot Price",
        group="Financial",
        unit="USD/barrel",
        frequency="daily_business",
        primary_source="EIA_API_v2",
        primary_code="RWTC",
        primary_url="https://api.eia.gov/v2/petroleum/pri/spt/data/",
        fallback_source="FRED",
        fallback_code="DCOILWTICO",
        valid_bounds=(-50.0, 300.0, False),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "NG_Futures_C2": SeriesMeta(
        name="NG_Futures_C2",
        description="NYMEX Henry Hub Natural Gas Futures (Second Contract, roll adjustment)",
        group="Financial",
        unit="USD/MMBtu",
        frequency="daily_business",
        primary_source="EIA_API_v2",
        primary_code="RNGC2",
        primary_url="https://api.eia.gov/v2/natural-gas/pri/fut/data/",
        valid_bounds=(0.1, 100.0, True),
        missing_method="ffill",
        missing_max_gap=5,
        is_splicing_source=True,
    ),
    "TB3MS": SeriesMeta(
        name="TB3MS",
        description="3-Month U.S. Treasury Bill Rate (risk-free rate, portfolio evaluation only)",
        group="Financial",
        unit="% p.a.",
        frequency="monthly",
        primary_source="FRED",
        primary_code="TB3MS",
        valid_bounds=(0.0, 30.0, False),
    ),
    "XAU": SeriesMeta(
        name="XAU",
        description="Philadelphia Gold and Silver Index (XAU Pre-2000)",
        group="Financial",
        unit="Index",
        frequency="daily_business",
        primary_source="YahooFinance",
        primary_code="^XAU",
        valid_bounds=(10.0, 500.0, True),
        missing_method="ffill",
        missing_max_gap=5,
        is_splicing_source=True,
    ),
    # ── Volatility ──────────────────────────────────────────────────────────────
    "EMV": SeriesMeta(
        name="EMV",
        description="Equity Market Volatility Tracker (Overall)",
        group="Volatility",
        unit="Index",
        frequency="monthly",
        primary_source="FRED",
        primary_code="EMVOVERALLEMV",
        valid_bounds=(0.0, 1000.0, True)
    ),
    "OVX": SeriesMeta(
        name="OVX",
        description="CBOE Crude Oil ETF Volatility Index",
        group="Volatility",
        unit="% p.a.",
        frequency="daily_business",
        primary_source="FRED",
        primary_code="OVXCLS",
        fallback_source="YahooFinance",
        fallback_code="^OVX",
        valid_bounds=(0.0, 300.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    "VIX": SeriesMeta(
        name="VIX",
        description="CBOE Volatility Index S&P 500",
        group="Volatility",
        unit="% p.a.",
        frequency="daily_business",
        primary_source="FRED",
        primary_code="VIXCLS",
        fallback_source="YahooFinance",
        fallback_code="^VIX",
        valid_bounds=(0.0, 200.0, True),
        missing_method="ffill",
        missing_max_gap=5,
    ),
    # ── Macro ──────────────────────────────────────────────────────────────
    "FEDFUNDS": SeriesMeta(
        name="FEDFUNDS",
        description="Effective Federal Funds Rate",
        group="Macro",
        unit="%",
        frequency="monthly",
        primary_source="FRED_MD",
        primary_code="FEDFUNDS",
        valid_bounds=(0.0, 30.0, False)
    ),
    "INDPRO": SeriesMeta(
        name="INDPRO",
        description="Industrial Production Index",
        group="Macro",
        unit="Index 2017=100",
        frequency="monthly",
        primary_source="FRED_MD",
        primary_code="INDPRO",
        valid_bounds=(10.0, 500.0, True)
    ),
    "M2REAL": SeriesMeta(
        name="M2REAL",
        description="Real M2 Money Stock",
        group="Macro",
        unit="Billion USD",
        frequency="monthly",
        primary_source="FRED_MD",
        primary_code="M2REAL",
        valid_bounds=(1000.0, 50000.0, True)
    ),
    "PAYEMS": SeriesMeta(
        name="PAYEMS",
        description="Total Nonfarm Employees",
        group="Macro",
        unit="Thousands",
        frequency="monthly",
        primary_source="FRED_MD",
        primary_code="PAYEMS",
        valid_bounds=(10000.0, 300000.0, True)
    ),
    "RPI": SeriesMeta(
        name="RPI",
        description="Real Personal Income",
        group="Macro",
        unit="Billion USD",
        frequency="monthly",
        primary_source="FRED_MD",
        primary_code="RPI",
        valid_bounds=(1000.0, 50000.0, True)
    ),
    # ── Uncertainty ──────────────────────────────────────────────────────────────
    "CPU": SeriesMeta(
        name="CPU",
        description="Climate Policy Uncertainty Index (Gavriilidis et al. 2026)",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        primary_source="GitHub",
        primary_code="cpu_index_narrow",
        primary_url="https://github.com/dkaenzig/Climate-Policy-Uncertainty-Index",
        valid_bounds=(0.0, 2000.0, True)
    ),
    "EPU": SeriesMeta(
        name="EPU",
        description="U.S. Economic Policy Uncertainty Index (Baker et al. 2016)",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        primary_source="PolicyUncertainty",
        primary_code="EPU",
        primary_url="https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx",
        fallback_source="FRED",
        fallback_code="USEPUINDXM",
        valid_bounds=(0.0, 2000.0, True),
    ),
    "GEPU": SeriesMeta(
        name="GEPU",
        description="Global Economic Policy Uncertainty Index (Davis 2016)",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        primary_source="PolicyUncertainty",
        primary_code="GEPU_current",
        primary_url="https://www.policyuncertainty.com/media/Global_Policy_Uncertainty_Data.xlsx",
        fallback_source="FRED",
        fallback_code="GEPUCURRENT",
        valid_bounds=(0.0, 2000.0, True),
    ),
    "GPR": SeriesMeta(
        name="GPR",
        description="Geopolitical Risk Index (Caldara & Iacoviello 2022)",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        primary_source="PolicyUncertainty",
        primary_code="GPR",
        primary_url="https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
        fallback_source="FRED",
        fallback_code="GPR",
        valid_bounds=(0.0, 2000.0, True),
    ),
    "Kilian_Index": SeriesMeta(
        name="Kilian_Index",
        description="Index of Global Real Economic Activity (Kilian 2009)",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        primary_source="LutzKilian",
        primary_code="KILIAN",
        fallback_source="FRED",
        fallback_code="KILIAN",
        valid_bounds=(-300.0, 300.0, False)
    ),
    # ── Weather ──────────────────────────────────────────────────────────────
    "CDD": SeriesMeta(
        name="CDD",
        description="Cooling Degree Days (SEDS Weighted National Aggregate)",
        group="Weather",
        unit="°F-days",
        frequency="daily_calendar",
        primary_source="NOAA_CDO",
        primary_code="CDD",
        primary_url="https://www.ncei.noaa.gov/cdo-web/api/v2/data",
        valid_bounds=(0.0, 100.0, False)
    ),
    "FEMA_Disasters": SeriesMeta(
        name="FEMA_Disasters",
        description="FEMA Natural Disaster Declarations (Total)",
        group="Weather",
        unit="Count",
        frequency="daily_calendar",
        primary_source="OpenFEMA",
        primary_code="DisasterDeclarationsSummaries-v2",
        primary_url="https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries.csv",
        valid_categories={
            "Severe Storm",
            "Flood",
            "Severe Ice Storm",
            "Tornado",
            "Fire",
            "Snowstorm",
            "Coastal Storm",
            "Drought",
            "Hurricane",
            "Freezing",
            "Tropical Storm",
            "Winter Storm",
        },
    ),
    "HDD": SeriesMeta(
        name="HDD",
        description="Heating Degree Days (SEDS Weighted National Aggregate)",
        group="Weather",
        unit="°F-days",
        frequency="daily_calendar",
        primary_source="NOAA_CDO",
        primary_code="HDD",
        primary_url="https://www.ncei.noaa.gov/cdo-web/api/v2/data",
        valid_bounds=(0.0, 100.0, False)
    ),
    "Humidity": SeriesMeta(
        name="Humidity",
        description="Relative Humidity Mean 2m (SEDS Weighted National Aggregate)",
        group="Weather",
        unit="%",
        frequency="daily_calendar",
        primary_source="OpenMeteo",
        primary_code="humidity",
        primary_url="https://archive-api.open-meteo.com/v1/archive",
        valid_bounds=(0.0, 100.0, False)
    ),
    "NG_Consumption": SeriesMeta(
        name="NG_Consumption",
        description="EIA SEDS Residential Natural Gas Consumption (State Level Weight Base)",
        group="Weather",
        unit="Million cubic feet",
        frequency="annually",
        primary_source="EIA_SEDS",
        primary_code="NGRCP",
        primary_url="https://www.eia.gov/state/seds/sep_use/total/csv/use_all_phy.csv"
    ),
    "Precip": SeriesMeta(
        name="Precip",
        description="Precipitation Sum (SEDS Weighted National Aggregate)",
        group="Weather",
        unit="mm",
        frequency="daily_calendar",
        primary_source="OpenMeteo",
        primary_code="precip",
        primary_url="https://archive-api.open-meteo.com/v1/archive",
        valid_bounds=(0.0, 200.0, False)
    ),
    "Solar": SeriesMeta(
        name="Solar",
        description="Shortwave Radiation Sum (SEDS Weighted National Aggregate)",
        group="Weather",
        unit="MJ/m²",
        frequency="daily_calendar",
        primary_source="OpenMeteo",
        primary_code="solar",
        primary_url="https://archive-api.open-meteo.com/v1/archive",
        valid_bounds=(0.0, 50.0, False)
    ),
    "Wind": SeriesMeta(
        name="Wind",
        description="Wind Speed Max 10m (SEDS Weighted National Aggregate)",
        group="Weather",
        unit="km/h",
        frequency="daily_calendar",
        primary_source="OpenMeteo",
        primary_code="wind",
        primary_url="https://archive-api.open-meteo.com/v1/archive",
        valid_bounds=(0.0, 150.0, False)
    ),
}

# %% ===========================================================================
# Variable Registry
# ==============================================================================

VARIABLE_REGISTRY: dict[str, VariableMeta] = {
    # ── Target ──────────────────────────────────────────────────────────────
    "HH_Spot_RV": VariableMeta(
        name="HH_Spot_RV",
        description="Realized Volatility of Henry Hub Spot",
        group="Target",
        unit="Variance",
        frequency="monthly",
        tcode=4,
        is_target=True,
    ),
    # ── Energy ──────────────────────────────────────────────────────────────
    "Basis_Spread": VariableMeta(
        name="Basis_Spread",
        description="Henry Hub Basis Spread (computed with spliced futures)",
        group="Energy",
        unit="USD/MMBtu",
        frequency="monthly",
        tcode=2,
        is_spliced=True,
    ),
    "Gas_Rig_Count": VariableMeta(
        name="Gas_Rig_Count",
        description="Natural Gas Rotary Rig Count",
        group="Energy",
        unit="Count",
        frequency="monthly",
        tcode=5,
    ),
    "NG_Production": VariableMeta(
        name="NG_Production",
        description="Natural Gas Marketed Production",
        group="Energy",
        unit="MMcf",
        frequency="monthly",
        tcode=5,
        publication_delay=2,
    ),
    "Storage_Dev": VariableMeta(
        name="Storage_Dev",
        description="Natural Gas Storage Deviation (computed from spliced history)",
        group="Energy",
        unit="Bcf",
        frequency="weekly",
        tcode=1,
        is_spliced=True,
    ),
    # ── Financial ──────────────────────────────────────────────────────────────
    "Brent_Price": VariableMeta(
        name="Brent_Price",
        description="Brent Crude Oil Spot Price",
        group="Financial",
        unit="USD/barrel",
        frequency="daily_business",
        tcode=5,
    ),
    "Dollar_Index": VariableMeta(
        name="Dollar_Index",
        description="ICE U.S. Dollar Index",
        group="Financial",
        unit="Index",
        frequency="daily_business",
        tcode=5,
    ),
    "EURUSD": VariableMeta(
        name="EURUSD",
        description="U.S. Dollars to Euro Exchange Rate (spliced with DEM)",
        group="Financial",
        unit="USD/EUR",
        frequency="daily_business",
        tcode=5,
        is_spliced=True,
    ),
    "Gold_Price": VariableMeta(
        name="Gold_Price",
        description="Gold Futures (spliced with XAU index)",
        group="Financial",
        unit="USD/troy oz",
        frequency="daily_business",
        tcode=5,
        is_spliced=True,
    ),
    "WTI_Price": VariableMeta(
        name="WTI_Price",
        description="WTI Crude Oil Spot Price",
        group="Financial",
        unit="USD/barrel",
        frequency="daily_business",
        tcode=5,
    ),
    # ── Volatility ──────────────────────────────────────────────────────────────
    "EMV": VariableMeta(
        name="EMV",
        description="Equity Market Volatility Tracker",
        group="Volatility",
        unit="Index",
        frequency="monthly",
        tcode=5,
        publication_delay=1,
    ),
    "OVX": VariableMeta(
        name="OVX",
        description="CBOE Crude Oil Volatility Index (backcasted via WTI RV)",
        group="Volatility",
        unit="% p.a.",
        frequency="daily_business",
        tcode=4,
        is_spliced=True,
    ),
    "Brent_RV": VariableMeta(
        name="Brent_RV",
        description="Realized Volatility of Brent",
        group="Volatility",
        unit="Variance",
        frequency="monthly",
        tcode=4,
    ),
    "WTI_RV": VariableMeta(
        name="WTI_RV",
        description="Realized Volatility of WTI",
        group="Volatility",
        unit="Variance",
        frequency="monthly",
        tcode=4,
    ),
    "VIX": VariableMeta(
        name="VIX",
        description="CBOE Volatility Index",
        group="Volatility",
        unit="% p.a.",
        frequency="daily_business",
        tcode=4,
    ),
    # ── Macro ──────────────────────────────────────────────────────────────
    "FEDFUNDS": VariableMeta(
        name="FEDFUNDS",
        description="Effective Federal Funds Rate",
        group="Macro",
        unit="%",
        frequency="monthly",
        tcode=2,
        publication_delay=1,
    ),
    "INDPRO": VariableMeta(
        name="INDPRO",
        description="Industrial Production Index",
        group="Macro",
        unit="Index",
        frequency="monthly",
        tcode=5,
        publication_delay=1,
    ),
    "M2REAL": VariableMeta(
        name="M2REAL",
        description="Real M2 Money Stock",
        group="Macro",
        unit="Billion USD",
        frequency="monthly",
        tcode=5,
        publication_delay=1,
    ),
    "PAYEMS": VariableMeta(
        name="PAYEMS",
        description="Total Nonfarm Employees",
        group="Macro",
        unit="Thousands",
        frequency="monthly",
        tcode=5,
        publication_delay=1,
    ),
    "RPI": VariableMeta(
        name="RPI",
        description="Real Personal Income",
        group="Macro",
        unit="Billion USD",
        frequency="monthly",
        tcode=5,
        publication_delay=2,
    ),
    # ── Uncertainty ──────────────────────────────────────────────────────────────
    "CPU": VariableMeta(
        name="CPU",
        description="Climate Policy Uncertainty Index",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        tcode=5,
        publication_delay=2,
    ),
    "EPU": VariableMeta(
        name="EPU",
        description="U.S. Economic Policy Uncertainty",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        tcode=5,
        publication_delay=1,
    ),
    "GEPU": VariableMeta(
        name="GEPU",
        description="Global Economic Policy Uncertainty",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        tcode=5,
        publication_delay=2,
    ),
    "GPR": VariableMeta(
        name="GPR",
        description="Geopolitical Risk Index",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        tcode=5,
        publication_delay=1,
    ),
    "Kilian_Index": VariableMeta(
        name="Kilian_Index",
        description="Index of Global Real Economic Activity",
        group="Uncertainty",
        unit="Index",
        frequency="monthly",
        tcode=1,
        publication_delay=2,
    ),
    # ── Behavioral ──────────────────────────────────────────────────────────────
    "January_dummy": VariableMeta(
        name="January_dummy",
        description="January Dummy",
        group="Behavioral",
        unit="Binary",
        frequency="monthly",
        tcode=1,
    ),
    "SAD": VariableMeta(
        name="SAD",
        description="Seasonal Affective Disorder",
        group="Behavioral",
        unit="Hours",
        frequency="monthly",
        tcode=1,
    ),
    # ── Weather ──────────────────────────────────────────────────────────────
    "CDD_anomaly": VariableMeta(
        name="CDD_anomaly",
        description="Cooling Degree Days Anomaly",
        group="Weather",
        unit="°F-days",
        frequency="daily_calendar",
        tcode=1,
        is_weather=True,
    ),
    "CDD_national": VariableMeta(
        name="CDD_national",
        description="National Cooling Degree Days",
        group="Weather",
        unit="°F-days",
        frequency="daily_calendar",
        tcode=1,
        is_weather=True,
    ),
    "Disaster_anomaly": VariableMeta(
        name="Disaster_anomaly",
        description="FEMA Disaster Declarations Anomaly",
        group="Weather",
        unit="Count",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Disaster_count": VariableMeta(
        name="Disaster_count",
        description="FEMA Disaster Declarations (Total)",
        group="Weather",
        unit="Count",
        frequency="daily_calendar",
        tcode=1,
    ),
    "HDD_anomaly": VariableMeta(
        name="HDD_anomaly",
        description="Heating Degree Days Anomaly",
        group="Weather",
        unit="°F-days",
        frequency="daily_calendar",
        tcode=1,
        is_weather=True,
    ),
    "HDD_national": VariableMeta(
        name="HDD_national",
        description="National Heating Degree Days",
        group="Weather",
        unit="°F-days",
        frequency="daily_calendar",
        tcode=1,
        is_weather=True,
    ),
    "Humidity_anomaly": VariableMeta(
        name="Humidity_anomaly",
        description="Relative Humidity Anomaly",
        group="Weather",
        unit="%",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Humidity_national": VariableMeta(
        name="Humidity_national",
        description="National Relative Humidity",
        group="Weather",
        unit="%",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Precip_anomaly": VariableMeta(
        name="Precip_anomaly",
        description="Precipitation Anomaly",
        group="Weather",
        unit="mm",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Precip_national": VariableMeta(
        name="Precip_national",
        description="National Precipitation",
        group="Weather",
        unit="mm",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Solar_anomaly": VariableMeta(
        name="Solar_anomaly",
        description="Shortwave Radiation Anomaly",
        group="Weather",
        unit="MJ/m²",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Solar_national": VariableMeta(
        name="Solar_national",
        description="National Shortwave Radiation",
        group="Weather",
        unit="MJ/m²",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Wind_anomaly": VariableMeta(
        name="Wind_anomaly",
        description="Wind Speed Anomaly",
        group="Weather",
        unit="km/h",
        frequency="daily_calendar",
        tcode=1,
    ),
    "Wind_national": VariableMeta(
        name="Wind_national",
        description="National Wind Speed",
        group="Weather",
        unit="km/h",
        frequency="daily_calendar",
        tcode=1,
    ),
}

from pathlib import Path


def export_series_dictionary_csv() -> Path:
    """Exports the master series registry to a clean CSV file.
    
    This CSV file serves as the intermediate source for the R LaTeX table exporter.

    Returns:
        Path: The absolute path to the generated CSV file.
    """
    import pandas as pd
    from core_py.config import OUTPUT_TABLES

    frequency_display_map: dict[str, str] = {
        "daily_business": "Daily (Business)",
        "daily_calendar": "Daily (Calendar)",
        "weekly": "Weekly",
        "monthly": "Monthly",
    }

    primary_source_display_map: dict[str, str] = {
        "EIA_API_v2": "EIA (API v2)",
        "FRED": "FRED",
        "FRED_MD": "FRED-MD",
        "NOAA_CDO": "NOAA (CDO)",
        "BakerHughes": "Baker Hughes",
        "YahooFinance": "Yahoo Finance",
        "LutzKilian": "Lutz Kilian",
        "PolicyUncertainty": "Policy Uncertainty",
        "OpenMeteo": "Open-Meteo",
        "OpenFEMA": "OpenFEMA",
    }

    rows = []
    for var_name, meta in SERIES_REGISTRY.items():
        freq_display = frequency_display_map.get(meta.frequency, meta.frequency)
        source_display = primary_source_display_map.get(
            meta.primary_source, meta.primary_source
        )
        rows.append(
            {
                "Series": var_name,
                "Description": meta.description,
                "Group": meta.group or "",
                "Unit": meta.unit,
                "Frequency": freq_display,
                "Primary Source": source_display,
                "Primary Code": meta.primary_code or "",
                "Missing Method": meta.missing_method or "",
                "Missing Max Gap": meta.missing_max_gap or "",
                "Source URL": meta.primary_url or "",
            }
        )
    df = pd.DataFrame(rows)
    out_path = OUTPUT_TABLES / "series_dictionary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def export_variable_dictionary_csv() -> Path:
    """Exports the master variable registry to a clean CSV file.

    Returns:
        Path: The absolute path to the generated CSV file.
    """
    import pandas as pd
    from core_py.config import OUTPUT_TABLES

    frequency_display_map: dict[str, str] = {
        "daily_business": "Daily (Business)",
        "daily_calendar": "Daily (Calendar)",
        "weekly": "Weekly",
        "monthly": "Monthly",
    }

    rows = []
    for var_name, meta in VARIABLE_REGISTRY.items():
        freq_display = frequency_display_map.get(meta.frequency, meta.frequency)
        rows.append(
            {
                "Variable": var_name,
                "Description": meta.description,
                "Group": meta.group,
                "Unit": meta.unit,
                "Frequency": freq_display,
                "Tcode": meta.tcode,
            }
        )
    df = pd.DataFrame(rows)
    out_path = OUTPUT_TABLES / "variable_dictionary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path
