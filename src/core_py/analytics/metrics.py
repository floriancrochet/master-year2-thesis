"""
==============================================================================
Mathematical & Statistical Metrics

Description:
    Defines pure statistical calculation functions, domain-specific 
    transformations (FRED-MD t-codes), and winsorization routines for 
    time series.

Methodology:
    - Implements standardized mathematical transformations (log returns, differences).
    - Applies FRED-MD specific transformation codes (t-codes).
    - Performs robust outlier treatment via winsorization.

Assumptions:
    - Input time series are Pandas Series or DataFrames with DateTime indices.
    - Missing values are handled correctly before passing to these functions.

Inputs:
    - Data : Pandas Series or DataFrames (numeric data)

Outputs:
    - Data : Transformed Pandas Series or DataFrames

Execution:
    Not directly executable - Imported by the pipeline.
    Example: `from core_py.analytics.metrics import apply_tcode`
==============================================================================
"""

# %% ===========================================================================
# Imports
# ==============================================================================

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# %% ===========================================================================
# Helpers — Mathematical Transformations
# ==============================================================================

def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute logarithmic returns from a series of prices.

    Args:
        prices (pd.Series): The price series.

    Returns:
        pd.Series: The computed log returns, with missing values dropped.
    """
    prices = prices[prices > 0]
    return np.log(prices).diff().dropna()


def compute_monthly_rv(returns: pd.Series, min_days: int = 10) -> pd.Series:
    """Compute monthly realized volatility from daily returns.

    Realized volatility is computed as the sum of squared daily returns.

    Args:
        returns (pd.Series): The daily log returns.
        min_days (int, optional): Minimum number of non-missing return days
            required per month. Defaults to 10.

    Returns:
        pd.Series: The monthly realized volatility (HH_Spot_RV).
    """
    sq = returns**2
    rv = sq.resample("ME").sum()
    nb = returns.resample("ME").count()
    rv = rv[nb >= min_days]
    rv.name = "HH_Spot_RV"
    return rv


TCODE_MAP = {
    1: "levels",
    2: "first difference",
    3: "second difference",
    4: "natural log",
    5: "first difference of natural log",
    6: "second difference of natural log",
    7: "first difference of percentage change",
}

def log_positive(series: pd.Series) -> pd.Series:
    """
    Take the logarithm of a series, whose non-positive values have none.

    A non-positive value (WTI settled at -36.98 USD on 20 April 2020) is replaced by the
    last positive one: the return is zero that day, and the next return covers the whole
    move. This is consistent with compute_log_returns, and uses past values only.

    Args:
        series (pd.Series): The raw time series.

    Returns:
        pd.Series: The logarithm of the series. Missing values stay missing.
    """
    invalid = series <= 0
    if invalid.any():
        log.warning(f"{series.name}: {int(invalid.sum())} non-positive value(s) replaced by the last positive one")
        series = series.mask(invalid, series.where(series > 0).ffill())
    return np.log(series)


def apply_tcode(series: pd.Series, tcode: int) -> pd.Series:
    """
    Apply a McCracken & Ng (2016) FRED-MD transformation code to a univariate
    series.

    Codes:
      1 = levels              (no transformation)
      2 = Δx_t               (first difference)
      3 = Δ²x_t              (second difference)
      4 = log(x_t)
      5 = Δlog(x_t)           (log-returns)
      6 = Δ²log(x_t)
      7 = Δ(x_t / x_{t-1} − 1)

    Args:
        series (pd.Series): The raw time series.
        tcode (int): The transformation code in {1, 2, 3, 4, 5, 6, 7}.

    Returns:
        pd.Series: The transformed series (may contain leading NaN from differencing).
    """
    s = series.copy()
    match tcode:
        case 1:
            return s
        case 2:
            return s.diff()
        case 3:
            return s.diff().diff()
        case 4:
            return log_positive(s)
        case 5:
            return log_positive(s).diff()
        case 6:
            return log_positive(s).diff().diff()
        case 7:
            return (s / s.shift(1) - 1).diff()
        case _:
            log.warning(f"Unknown TCode {tcode} — returning series unchanged")
            return s


# %% ===========================================================================
# Helpers — Statistical Outlier Handling
# ==============================================================================

def winsorize_series(
    series: pd.Series, lower: float = 0.01, upper: float = 0.99
) -> pd.Series:
    """
    Winsorize a series by replacing extreme values with percentiles.
    We apply winsorisation primarily to survey-based and text-based indices (like EPU or GPR) 
    to prevent extreme, non-fundamental outliers from dominating the variance and distorting 
    the out-of-sample volatility forecasts. 
    This function is never applied to HH_Spot_RV_log.

    Args:
        series (pd.Series): The series to winsorize.
        lower (float, optional): The lower quantile (default 1 %). Defaults to 0.01.
        upper (float, optional): The upper quantile (default 99 %). Defaults to 0.99.

    Returns:
        pd.Series: The clipped series.
    """
    return series.clip(
        lower=series.quantile(lower),
        upper=series.quantile(upper),
    )


def winsorize_series_realtime(
    series: pd.Series, initial_end: str, lower: float = 0.01, upper: float = 0.99
) -> pd.Series:
    """
    Winsorize a series without using observations posterior to the forecast origin.

    Up to `initial_end` (the first forecast origin) the bounds are the quantiles of the
    observations known at that date. Afterwards, the bounds at date t are the quantiles
    of the expanding sample ending in t.

    Args:
        series (pd.Series): The series to winsorize, indexed by date.
        initial_end (str): Date of the first forecast origin.
        lower (float, optional): The lower quantile. Defaults to 0.01.
        upper (float, optional): The upper quantile. Defaults to 0.99.

    Returns:
        pd.Series: The clipped series.
    """
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    initial = s.loc[:initial_end]
    lo = s.expanding().quantile(lower)
    hi = s.expanding().quantile(upper)
    lo.loc[:initial_end] = initial.quantile(lower)
    hi.loc[:initial_end] = initial.quantile(upper)
    out = s.clip(lower=lo, upper=hi)
    out.index = series.index
    return out

