# Forecasting U.S. Natural Gas Realized Volatility: A High-Dimensional Mixed-Frequency Regularization and Hybrid Machine Learning Approach
*A Python and R pipeline for forecasting monthly Henry Hub natural gas realized volatility.*

---

## 🎯 Overview
This project tests whether **mixed-frequency predictors, machine learning, and hybrid models improve one-month-ahead forecasts of U.S. natural gas (Henry Hub) realized volatility**.  
This work was developed within the context of a **Master 2 dissertation in Econometrics and Statistics (Applied Econometrics Track)**.

**Main result:** The best models lower forecast errors (QLIKE by 17%, MSE by 8%), but none significantly outperforms a simple AR(12) autoregression.  
**Read more:** [Executive summary (4 pages)](./report/executive_summary.pdf) | [Dissertation](./report/dissertation.pdf)

**Objectives**
- Select predictors from daily, weekly, and monthly series with MIDAS-LASSO and MIDAS-Elastic Net
- Compare 40 linear, machine learning, and hybrid specifications out-of-sample
- Assess statistical significance and mean-variance economic utility against an AR(12) benchmark
- Interpret tree-based forecasts with TreeSHAP

---

## 🗄️ Data
- **Sources:** EIA, FRED and ALFRED, NOAA, Open-Meteo, OpenFEMA, Yahoo Finance, Bundesbank, PolicyUncertainty.com, GPR index (Caldara & Iacoviello), CPU index (`dkaenzig/Climate-Policy-Uncertainty-Index`)
- **Time Period:** 1997-01 to 2024-12 for Henry Hub prices; 1998-02 to 2024-12 for modeling (323 months)
- **Sample Split:** 168 in-sample months (1998-02 to 2012-01); 155 out-of-sample months (2012-02 to 2024-12)
- **Frequencies:** Daily (calendar and business), weekly, and monthly
- **Target Variable:** `HH_Spot_RV_log`, the log of monthly summed squared daily Henry Hub spot returns
- **Physical Predictors:** Degree days, wind, humidity, precipitation, solar radiation, disasters, storage, production, rig count
- **Financial Predictors:** WTI, Brent, and their realized variances, gold, EUR-USD, Dollar Index, VIX, OVX, spot-futures basis
- **Macroeconomic and Uncertainty Predictors:** INDPRO, PAYEMS, RPI, FEDFUNDS, M2REAL, Kilian Index, EPU, GEPU, EMV, GPR, CPU
- **Deterministic Predictors:** Seasonal Affective Disorder (SAD) index, January dummy
- **Dimensionality:** 40 predictors expanded to 231 monthly or 733 mixed-frequency features; 15 lags and averages of the target are added in the machine learning models
- **Missing Values:** Market closures were forward-filled; pre-2007 OVX values were imputed by log-linear regression on WTI volatility
- **Stationarity:** Price, activity, and uncertainty series were log-differenced; FEDFUNDS and the basis were first-differenced; VIX, OVX, and oil variances were log-transformed
- **Outliers:** EPU, GEPU, GPR, and CPU changes were winsorized at the 1% and 99% levels, using past observations only
- **Publication Delays:** Macroeconomic series use first-release values; lags not yet published at the forecast date are excluded
- **Data Availability:** Public sources; the collected series are stored in `data/raw/`

---

## 🧠 Methodology
- **Feature Selection:** LASSO, Elastic Net, U-MIDAS-LASSO, and U-MIDAS-Elastic Net with the one-standard-error penalty rule
- **Linear Models:** AR(12), HAR (1, 3, 6, and 12 months), ARX, and HARX estimated by OLS
- **Machine Learning Models:** Random Forest and XGBoost, with a custom QLIKE objective for XGBoost
- **Hybrid Models:** Linear forecast plus a Random Forest or XGBoost forecast of its leave-one-out residuals
- **Forecasting Scheme:** 168-month rolling window, monthly re-estimation, and hyperparameter tuning every 12 months
- **Cross-Validation:** Time-ordered rolling validation with a 120-month inner training window
- **Loss Functions:** QLIKE with Duan's smearing correction, log-space MSE, and out-of-sample R² against AR(12)
- **Significance Tests:** Model Confidence Set (10,000 stationary bootstrap replications, 10% level); Diebold-Mariano tests against AR(12) with Holm correction, and of each hybrid against its linear component
- **Economic Evaluation:** Mean-variance allocation between natural gas futures and Treasury bills, with risk aversion of 3 and 6
- **Diagnostics:** ADF, Phillips-Perron, KPSS, Zivot-Andrews, Jarque-Bera, Ljung-Box, ARCH-LM, Hurst exponent, VIF, and Granger causality

---

## ⚙️ Features
- **Collect raw series from public APIs with local Parquet storage**
- **Audit and clean each series with exported quality reports**
- **Build realized volatility, weather anomalies, storage deviations, and spliced futures series**
- **Construct MIDAS lag matrices for daily and weekly predictors**
- **Run descriptive statistics, stationarity tests, and causality tests**
- **Estimate 10 linear, 10 machine learning, and 20 hybrid models**
- **Evaluate forecasts with statistical losses, significance tests, and economic utility**
- **Generate TreeSHAP importance tables, summary plots, and dependence plots**
- **Export results to LaTeX tables and plot forecasts with cumulative gains**
- **Explore data, forecasts, SHAP plots, and coefficients in a Dash dashboard**

---

## 🧰 Tech Stack
- **Languages:** Python (3.11 or later; developed with 3.13), R 4.6.2
- **Data Manipulation:** pandas, NumPy, PyArrow / data.table, arrow, zoo
- **Data Collection:** fredapi, yfinance, openmeteo-requests, requests, requests-cache, tenacity
- **Modeling / ML:** scikit-learn, XGBoost, SHAP / glmnet
- **Econometrics:** forecast, urca, tseries, FinTS, lmtest, car, moments, pracma
- **Visualization:** Matplotlib, Plotly, Dash, Dash Mantine Components / ggplot2, ggcorrplot
- **Environment Management:** uv

---

## 📦 Installation

### Python Environment
```bash
git clone https://github.com/floriancrochet/master-year2-thesis.git
cd master-year2-thesis
uv sync
uv pip install shap matplotlib
```

### R Packages
```bash
Rscript -e 'install.packages(c("arrow", "car", "data.table", "FinTS", "forecast", "ggcorrplot", "ggplot2", "glmnet", "jsonlite", "lmtest", "moments", "pracma", "purrr", "tseries", "urca", "zoo"))'
```

### Dashboard Environment
```bash
uv venv dashboard/.venv
uv pip install --python dashboard/.venv/bin/python dash dash-mantine-components pandas plotly pyarrow scikit-learn xgboost
```

### API Keys
The keys are required only to collect the data again. Create a `.env` file at the project root:

```text
FRED_API_KEY=<your-fred-key>
NOAA_API_KEY=<your-noaa-key>
EIA_API_KEY=<your-eia-key>
```

---

## 💻 Usage Example

### Reproducing the Analysis / Execution Pipeline
*(Expected runtime: ~25 minutes with 8 parallel workers)*

```bash
uv run python src/main.py --skip-collection
```

This command uses the series stored in `data/raw/` and requires no API key.

### Full Execution With Data Collection
```bash
uv run python src/main.py
```

Some sources revise their data, so a new collection can change the results.

### Partial Execution
```bash
uv run python src/main.py --steps 5 6a 6b 6c 7 8
```

### LaTeX Tables and Forecast Figure
```bash
Rscript src/core_r/export_tables.R
PYTHONPATH=src uv run python src/core_py/analytics/plot_forecasts.py
```

### Dashboard
```bash
dashboard/.venv/bin/python dashboard/app.py
```

The dashboard is served at `http://127.0.0.1:8050`, with an interface in French. Individual pipeline steps are located in `src/pipeline/`.

---

## 📂 Project Structure

```text
master-year2-thesis/
│
├── src/
│   ├── main.py             # Pipeline orchestrator (CLI)
│   ├── pipeline/           # Steps 1a to 8 (Python and R)
│   ├── core_py/            # Configuration, metadata, API clients, metrics, forecast figure
│   └── core_r/             # LaTeX table export and R logging
├── dashboard/              # Dash application (app, pages, components, utils)
├── data/
│   ├── raw/                # Collected series
│   ├── interim/            # Cleaned series and engineered variables
│   └── final/              # Transformed variables, lags, and MIDAS matrices
├── output/
│   ├── figures/            # Dynamics, correlations, correlograms, forecasts, SHAP plots
│   ├── models/             # Fits, residuals, forecasts, and serialized models
│   └── tables/             # Metrics, statistics, selected features, LaTeX tables
├── report/                 # Dissertation and executive summary (PDF)
├── presentation/           # Defense slides (PDF, in French)
├── pyproject.toml          # Python dependencies and project configuration (uv)
├── uv.lock                 # Exact Python dependency tree (uv)
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📈 Results

### Performance Metrics
| Model | QLIKE | QLIKE Without Spikes | MSE (Log) | Out-of-Sample R² | Utility Gain (bp/year, Risk Aversion = 3) |
|-------|------:|---------------------:|----------:|-----------------:|------------------------------------------:|
| AR(12) (Benchmark)         | 1.237 | 0.516 | 1.160 | 0.000  | 0.0    |
| HAR                        | 1.202 | 0.513 | 1.179 | -0.017 | -48.2  |
| EN-HARX                    | 1.179 | 0.491 | 1.154 | 0.005  | -379.3 |
| MIDAS-EN-HARX              | 1.178 | 0.521 | 1.180 | -0.017 | -193.4 |
| MIDAS-EN-RF                | 1.054 | 0.508 | 1.064 | 0.083  | -26.1  |
| Random Forest (Univariate) | 1.085 | 0.539 | 1.110 | 0.043  | 35.1   |
| AR-XGBoost                 | 1.063 | 0.542 | 1.264 | -0.090 | 151.6  |
| EN-ARX-XGBoost             | 1.027 | 0.506 | 1.189 | -0.026 | -323.9 |

*Lower QLIKE and MSE are better. The spikes are February 2021 and January 2024. Utility gains are measured against AR(12). The table shows 8 of 40 models.*

### Example Output
![Forecasts and Cumulative QLIKE Gains over AR(12)](./output/figures/forecasts/forecast_comparison.png)

*Panel (b): almost all the gains come from two months, February 2021 and January 2024.*

![SHAP Summary Plot of MIDAS-EN-RF](./output/figures/shap/midas_en_rf_multi_summary_plot.png)

*MIDAS-EN-RF, the model with the lowest MSE, relies mainly on past volatility.*

### Key Findings
- **No Significant Improvement:** No model beats AR(12) at the 10% level in Diebold-Mariano tests, and the Model Confidence Set retains all 40 models (lowest p-values: 0.560 for QLIKE, 0.417 for MSE).
- **QLIKE Ranking:** EN-ARX-XGBoost achieves the lowest QLIKE (1.027), 17% below AR(12) (1.237).
- **MSE Ranking:** MIDAS-EN-RF achieves the lowest log MSE, 8% below AR(12), and ranks fourth on QLIKE.
- **Influence of Spikes:** February 2021 and January 2024 generate 95% of the QLIKE gain of EN-ARX-XGBoost; without them, a linear model, EN-HARX, ranks first.
- **Hybrid Models:** The machine learning layer lowers QLIKE for 19 of 20 hybrids, but no difference is significant.
- **Mixed Frequencies:** MIDAS versions beat their monthly counterparts in only 6 of 16 pairs of models on QLIKE, and 5 on MSE.
- **Selected Predictors:** No predictor is retained in 26% to 41% of the windows, depending on the method; the others mostly indicate winter (SAD index, solar radiation).
- **Economic Utility:** Four models beat AR(12), all based on past volatility alone and none significantly at the 5% level; AR-XGBoost leads (+152 bp/year, p = 0.057).
- **SHAP Attribution:** Past volatility accounts for 89% of the mean absolute SHAP values of MIDAS-EN-RF.

---

## 🚧 Limitations & Future Work
- **Statistical Power:** With 155 months dominated by two spikes, the tests can miss moderate improvements.
- **Extreme Months:** All models largely underestimate the spikes, and none is suited to extreme risk on its own.
- **Data Revisions:** Uncertainty indices, the Kilian Index, production, rig count, and weather data are current versions, not real-time ones.
- **Scope:** The results concern one market, one horizon, and one window length.
- **Future Work:** Use weather forecasts, model spikes explicitly, shorten the horizon with intraday data, and combine forecasts.

---

## 📚 References
- Breiman (2001), *Random Forests*
- Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*
- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*
- Diebold & Mariano (1995), *Comparing Predictive Accuracy*
- Foroni, Marcellino & Schumacher (2015), *Unrestricted Mixed Data Sampling (MIDAS)*
- Gavriilidis, Känzig, Raghavan & Stock (2026), *The Macroeconomic Effects of Climate Policy Uncertainty* (source of the CPU index)
- Ghysels, Santa-Clara & Valkanov (2004), *The MIDAS Touch: Mixed Data Sampling Regression Models*
- Hansen, Lunde & Nason (2011), *The Model Confidence Set*
- Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions*
- McCracken & Ng (2016), *FRED-MD: A Monthly Database for Macroeconomic Research*
- Tibshirani (1996), *Regression Shrinkage and Selection via the Lasso*
- Zhang (2003), *Time Series Forecasting Using a Hybrid ARIMA and Neural Network Model*
- Zou & Hastie (2005), *Regularization and Variable Selection via the Elastic Net*

---

## 📜 License
This project is released under the MIT License.  
© 2026 Florian Crochet

---

## 👤 Author(s)
**Florian Crochet**  
[GitHub Profile](https://github.com/floriancrochet)

*Master 2 – Econometrics & Statistics, Applied Econometrics Track*

---

## 🤝 Acknowledgments
This work was conducted as part of the Master 2 dissertation at IAE Nantes, supervised by Professor Olivier Darné.
