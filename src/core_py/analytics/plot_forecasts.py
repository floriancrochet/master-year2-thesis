"""
==============================================================================
Forecast Figure — Realized Variance, Forecasts and Cumulative QLIKE Gains

Description:
    Draws the forecast figure of the dissertation: (a) realized variance with the
    forecasts of AR(12) and of the model with the lowest QLIKE loss; (b) the
    cumulative QLIKE gain of three models over AR(12), which shows when the gains
    are made.

Inputs:
    - Forecasts : output/models/{family}/forecasts/{model}_forecast.csv
    - Residuals : output/models/{family}/residuals/{model}_cv_residuals.csv

Outputs:
    - Figure : output/figures/forecasts/forecast_comparison.{pdf,png}

Execution:
    $ PYTHONPATH=src uv run python src/core_py/analytics/plot_forecasts.py
==============================================================================
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core_py.config import OUTPUT_TABLES

OUTPUT_DIR = OUTPUT_TABLES.parent
BENCHMARK = ("linear_models", "ar")
BEST_QLIKE = ("hybrid_models", "en_arx_xgboost")
COMPARED = [
    # family, model, label, color, vertical shift of the label (points)
    ("hybrid_models", "en_arx_xgboost", "EN-ARX-XGBoost", "#257de0", 5),
    ("nonlinear_models", "midas_en_rf_multi", "MIDAS-EN-RF", "#f47230", -5),
    ("linear_models", "en_harx", "EN-HARX", "#00b894", 0),
]
SPIKES = ["2021-02", "2024-01"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def load_forecast(family: str, model: str) -> pd.DataFrame:
    """Returns realized variance, its smeared forecast and the QLIKE loss by month."""
    folder = OUTPUT_DIR / "models" / family
    df = pd.read_csv(folder / "forecasts" / f"{model}_forecast.csv", parse_dates=["date"]).set_index("date")
    residuals = pd.read_csv(folder / "residuals" / f"{model}_cv_residuals.csv")
    if len(df) != residuals.shape[1]:
        raise ValueError(f"{model}: {len(df)} forecasts but {residuals.shape[1]} residual columns.")
    smearing = np.exp(residuals).mean().to_numpy()
    out = pd.DataFrame({"realized": np.exp(df["True_Value"]), "forecast": np.exp(df["Forecast_Value"]) * smearing})
    ratio = out["realized"] / out["forecast"]
    out["qlike"] = ratio - np.log(ratio) - 1
    return out


def style_axis(ax: plt.Axes) -> None:
    """Recessive grid and axes."""
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b0b0b0")
    ax.tick_params(colors=MUTED, labelsize=8)


def main() -> None:
    """Draws and saves the figure."""
    benchmark = load_forecast(*BENCHMARK)
    best = load_forecast(*BEST_QLIKE)
    spikes = [benchmark.loc[month].index[0] for month in SPIKES]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.6, 6.2), sharex=True, height_ratios=[1.15, 1])

    top.plot(benchmark.index, benchmark["realized"], color=INK, linewidth=1.0, label="Realized variance")
    top.plot(benchmark.index, benchmark["forecast"], color="#9a9a9a", linewidth=1.6, label="AR(12) forecast")
    top.plot(best.index, best["forecast"], color=COMPARED[0][3], linewidth=1.6, label="EN-ARX-XGBoost forecast")
    top.set_yscale("log")
    top.set_ylabel("Monthly variance (log scale)", fontsize=8.5, color=INK)
    top.set_title("(a) Realized variance and one-month-ahead forecasts", loc="left", fontsize=9.5, color=INK)
    top.legend(loc="upper left", ncol=3, fontsize=8, handlelength=1.6, columnspacing=1.4,
               frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    top.set_ylim(top=benchmark["realized"].max() * 3.5)
    style_axis(top)

    for family, model, label, color, shift in COMPARED:
        gain = (benchmark["qlike"] - load_forecast(family, model)["qlike"]).cumsum()
        bottom.plot(gain.index, gain, color=color, linewidth=1.8, label=label)
        bottom.annotate(
            label, (gain.index[-1], gain.iloc[-1]), xytext=(6, shift), textcoords="offset points",
            fontsize=8, color=INK, va="center",
        )
    bottom.axhline(0, color="#b0b0b0", linewidth=0.8)
    bottom.set_ylabel("Cumulative QLIKE gain", fontsize=8.5, color=INK)
    bottom.set_title("(b) Cumulative QLIKE gain over AR(12): a rise favors the model", loc="left", fontsize=9.5, color=INK)
    style_axis(bottom)
    bottom.xaxis.set_major_locator(mdates.YearLocator(2))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    for ax in (top, bottom):
        for date in spikes:
            ax.axvline(date, color=MUTED, linewidth=0.7, linestyle=(0, (3, 3)), zorder=0)
    for date in spikes:
        bottom.annotate(
            f"{date:%b %Y}", (date, 0.02), xycoords=("data", "axes fraction"), xytext=(-3, 0),
            textcoords="offset points", ha="right", fontsize=7.5, color=MUTED,
        )

    fig.align_ylabels()
    fig.tight_layout()
    folder = OUTPUT_DIR / "figures" / "forecasts"
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(folder / f"forecast_comparison.{extension}", dpi=300, bbox_inches="tight")
    print(f"Figure saved to {folder}")


if __name__ == "__main__":
    main()
