# Walmart Multi-Store Retail Demand Analysis & 12-Week Forecasting

A panel-aware retail analytics and multi-horizon demand forecasting system built on weekly sales data across **45 Walmart outlets** (`6,435` store-week observations spanning `2010-02-05` to `2012-10-26`), delivering causal statistical answers to core business questions (`1a–1f`), Optuna-tuned global + local forecasting models, SHAP explainability, conformalized `P10 / P50 / P90` inventory safety-stock bounds for the next 12 weeks (`2012-11-02` to `2013-01-18`), and an executive PDF report.

---

## Repository Structure

```text
├── data_raw/
│   └── Walmart.csv                                  # 6,435 rows × 8 columns (45 stores × 143 weeks)
├── data_processed/
│   ├── walmart_clean.csv                            # Parsed dates, STL components, anomaly flags, cluster IDs
│   ├── store_profiles.csv                           # Per-store KPIs, cluster labels, and macro/weather regressions
│   ├── features_panel.csv                           # 93-column leakage-safe engineered panel
│   ├── future_12w_exog.csv                          # Causal 12-week future exogenous frame (540 store-weeks)
│   └── cv_splits.json                               # 3 expanding-window CV folds + 12-week Holdout Test boundaries
├── notebooks/
│   ├── 01_eda_statistical_insights.ipynb            # Panel audit, STL outliers, PCA/K-Means clustering, Q1(a–f) tests
│   ├── 02_feature_engineering_panel_prep.ipynb      # Stationarity, calendar/holiday engine, causal lags & CV splits
│   └── 03_modeling_optimization_evaluation.ipynb    # Baselines, TS, Optuna GBDTs, ensemble, SHAP, forecast & PDF
├── models/
│   ├── baseline_and_stat_metrics.json               # Seasonal Naive & local statistical TS benchmarks
│   ├── ridge_pipeline.joblib                        # Regularized panel linear baseline
│   ├── lightgbm_optuna_p50.joblib                   # Optuna-tuned LightGBM point model
│   ├── lightgbm_quantile_p10.joblib                 # Quantile LightGBM (alpha = 0.10)
│   ├── lightgbm_quantile_p90.joblib                 # Quantile LightGBM (alpha = 0.90)
│   ├── xgboost_optuna_p50.joblib                    # Optuna-tuned XGBoost point model
│   ├── hgb_tuned_p50.joblib                         # Optuna-tuned HistGradientBoosting point model
│   ├── ensemble_weights.json                        # SLSQP out-of-fold constrained ensemble weights
│   └── optuna_trials.csv                            # Full 72-trial Optuna hyperparameter log
└── outputs/
    ├── figures/
    │   ├── 01_eda/                                  # 9 EDA & statistical hypothesis figures
    │   ├── 02_features/                             # 3 stationarity, CV timeline & correlation figures
    │   └── 03_modeling/                             # 7 Optuna, leaderboard, residual, SHAP & forecast figures
    ├── forecasts/
    │   └── walmart_next_12_weeks_forecast.csv       # 540 store-week forecasts (P10, P50, P90 + per-model breakdown)
    └── reports/
        ├── qa_unemployment_per_store.csv            # Within-store HAC OLS & BH-FDR q-values (45 stores)
        ├── qa_temperature_analysis.csv              # Seasonality-controlled weather anomaly correlations
        ├── qa_cpi_per_store.csv                     # Regional CPI regimes & within-store elasticities
        ├── qa_store_performance_ranking.csv         # Store ranking, growth slopes & stability metrics
        ├── model_comparison_leaderboard.csv         # Multi-metric CV & Holdout Test comparison
        ├── bootstrap_significance.csv               # 2,000-resample 95% CIs & paired tests vs. Seasonal Naive
        ├── slice_error_analysis.csv                 # OOF WAPE/bias by cluster, calendar regime, horizon & store
        └── Walmart_Sales_Analysis_and_Forecast_Report.pdf  # 6-page executive & technical PDF report
```

---

## Methodology & Analytical Architecture

Rather than treating 45 heterogeneous stores as a generic univariate time series, this pipeline models the full retail panel structure:

1. **Panel-Aware Statistical Inference (Avoiding Confounding & Simpson's Paradox)**:
   - Evaluates `Unemployment` and `CPI` via **within-store Newey-West HAC OLS regressions** controlling for linear trend, month fixed effects, and holiday surges, with **Benjamini-Hochberg FDR** multiple-testing correction across all 45 outlets.
   - Controls for `Store + WeekOfYear + Year` fixed effects when measuring `Temperature`, separating genuine weather-anomaly effects from cold Nov–Dec holiday timing.
   - Separates recurring calendar peaks from genuine non-seasonal shocks using **STL Decomposition (`period=52, seasonal=101, seasonal_deg=0`)** and segments stores via **PCA + K-Means** (`Archetype 1`: 37 high-holiday-lift stores vs. `Archetype 2`: 8 steady low-lift stores).
2. **Retail Calendar & Causal Feature Engineering**:
   - Deterministic moving-holiday engine reconstructs `Holiday_Flag` with `0 / 6,435` mismatches while surfacing two high-impact patterns missed by `Holiday_Flag`: the **Pre-Christmas peak (Weeks 50–51)** and **moving Easter weekends** (via Gregorian Computus).
   - Adds annual Fourier harmonics ($k = 1, 2, 3$), early-month payday/SNAP indicators (`Is_Early_Month`), strictly shifted causal lags (`1..53`), rolling/EWM momentum ratios, and seasonality-decoupled `Temp_Anom`.
3. **Zero-Lookahead 12-Week Rollout & Holiday-Aware Validation**:
   - Evaluates across **3 expanding-window 12-week CV folds**—explicitly covering **Q4 2011 Holidays (Fold 1)**, **Spring 2012 Moving Easter (Fold 2)**, and **Summer 2012 (Fold 3)**—plus a strict **12-week Holdout Test (`2012-08-10` to `2012-10-26`)**.
   - Retains Q4 2010 and Easter 2010 in Fold 1 training (`dropna(subset=["Lag_Log_4"])`) and projects unobserved future `Temperature`, `Fuel_Price`, `CPI`, and `Unemployment` causally at every horizon $h = 1 \dots 12$.
4. **Optuna HPO, Ensembling, Conformal Safety Bounds & TreeSHAP**:
   - Tunes `XGBoost`, `LightGBM`, and `HistGradientBoosting` with **Optuna TPE** directly on 3-fold recursive CV WAPE, combines diverse models via **SLSQP out-of-fold weights**, calibrates `P10 / P90` quantile bounds on OOF residuals, and inspects global & local drivers via **TreeSHAP**.

---

## Key Statistical Findings (Business Questions 1a–1f)

| Question | Key Analytical Finding | Proof Artifact |
| :--- | :--- | :--- |
| **1(a) Unemployment** | Naive pooled correlation (`r = -0.106`) mixes store scale with regional rates. Within-store HAC OLS reveals a median **-2.06% weekly sales per +1.0 pp Unemployment**, with **16/45 stores significantly hurt** (`FDR < 0.05`)—led by Stores `#42` (`-47.5%`), `#33` (`-37.2%`), and `#14` (`-18.0%`). | [qa_unemployment_per_store.csv](outputs/reports/qa_unemployment_per_store.csv) |
| **1(b) Seasonality** | STL seasonal strength is **0.9918**. Demand peaks in **Pre-Christmas Week 51 (+70.43% vs. regular baseline, despite `Holiday_Flag = 0`)**, **Thanksgiving Week 47 (+42.90%)**, and **Week 50 (+31.56%)**, followed by a **-8.93% January contraction (Weeks 1–3)** and moving-Easter spring spikes. | [fig_05_holiday_event_lifts.png](outputs/figures/01_eda/fig_05_holiday_event_lifts.png) |
| **1(c) Temperature** | Raw pooled correlation (`r = -0.0638`) is confounded by cold Nov–Dec holidays. Controlling for Store and Week-of-Year fixed effects flips the partial correlation positive (**`r = +0.0869`, `p = 2.89e-12`**; `12/45` stores significant at `FDR < 0.05`). | [qa_temperature_analysis.csv](outputs/reports/qa_temperature_analysis.csv) |
| **1(d) CPI** | Outlets split into two regional CPI regimes (**22 Low-CPI `< 150`** vs. **23 High-CPI `> 180`**). Within stores, median detrended elasticity is modestly positive (`+1.37%` to `+2.19%` per `+1%` CPI), significant in **11/45 stores** (`FDR < 0.05`). | [qa_cpi_per_store.csv](outputs/reports/qa_cpi_per_store.csv) |
| **1(e–f) Top vs. Worst Stores** | Top 5: Stores `#20`, `#4`, `#14`, `#13`, `#2`. Bottom 5: `#33`, `#44`, `#5`, `#36`, `#38`. **Store #20** (`$301.40M`, `$2.108M/wk`) outperforms **Store #33** (`$37.16M`, `$259.9K/wk`) by **8.11x** (`95% Boot CI: [7.91x, 8.33x]`, Welch `t = 79.78`, `p = 3.52e-121`, Cohen's `d = 9.44`). | [qa_store_performance_ranking.csv](outputs/reports/qa_store_performance_ranking.csv) |

---

## Model Benchmark & 12-Week Forecast Summary

### Multi-Model Leaderboard (3-Fold Recursive CV & 12-Week Holdout Test)

| Model | CV WAPE (Mean ± Std) | CV Mean RMSSE | Test WAPE | Test RMSSE | Test sMAPE | Test MAE ($) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OOF_Weighted_Ensemble`** | **3.69% ± 0.25%** | **0.708** | **3.14%** | **0.527** | **3.25%** | **$32,248** | **0.9918** |
| `Global_XGBoost_Optuna` | 4.19% ± 0.59% | 0.794 | 3.41% | 0.573 | 3.53% | $35,037 | 0.9909 |
| `Global_HistGB_Optuna` | 4.45% ± 0.76% | 0.833 | 3.48% | 0.575 | 3.59% | $35,759 | 0.9911 |
| `Global_LightGBM_Optuna` | 4.49% ± 1.08% | 0.871 | 3.48% | 0.576 | 3.56% | $35,683 | 0.9911 |
| `SeasonalNaive_YoYDrift` | 4.69% ± 0.75% | 0.878 | 3.64% | 0.622 | 3.81% | $37,343 | 0.9873 |
| `Local_Seasonal_ETS` | 5.08% ± 0.62% | 0.958 | 4.85% | 0.799 | 4.92% | $49,814 | 0.9808 |
| `SeasonalNaive_52w` | 5.75% ± 0.60% | 1.039 | 5.24% | 0.794 | 5.52% | $53,769 | 0.9737 |
| `Local_Harmonic_ARIMAX` | 6.04% ± 0.70% | 1.137 | 5.89% | 0.943 | 6.00% | $60,460 | 0.9721 |
| `Global_Ridge_Panel` | 6.56% ± 0.71% | 1.179 | 7.16% | 1.107 | 7.62% | $73,470 | 0.9620 |

- **Ensemble Composition**: `XGBoost` (`0.3853`), `Local_Seasonal_ETS` (`0.2353`), `SeasonalNaive_YoYDrift` (`0.2166`), `LightGBM` (`0.0604`), `HistGB` (`0.0532`), and `Ridge` (`0.0492`)—outperforming `SeasonalNaive_52w` by **2.10 pp** on Holdout Test (`paired bootstrap p = 0.000`, `95% Boot CI` on Test WAPE: `[2.87%, 3.41%]`, see [bootstrap_significance.csv](outputs/reports/bootstrap_significance.csv)).
- **Safety-Stock Uncertainty**: Conformalized LightGBM `P10 / P90` intervals achieved **90.2% empirical Holdout coverage** (Pinball Loss `P10 = $9,083`, `P90 = $11,604`).
- **Next 12-Week Chain Forecast (`2012-11-02` to `2013-01-18`)**: Total projected P50 revenue of **$633.59M** (`P10 = $569.11M`, `P90 = $720.28M`), capturing the **Thanksgiving peak (`2012-11-23`: `$66.94M` P50)**, **Pre-Christmas Week 51 peak (`2012-12-21`: `$77.71M` P50)**, and **January contraction (`2013-01-18`: `$42.67M` P50)**. Full 540 store-week table: [walmart_next_12_weeks_forecast.csv](outputs/forecasts/walmart_next_12_weeks_forecast.csv) | Full report: [Walmart_Sales_Analysis_and_Forecast_Report.pdf](outputs/reports/Walmart_Sales_Analysis_and_Forecast_Report.pdf).

### Visual Previews

![Holiday Event Lifts](outputs/figures/01_eda/fig_05_holiday_event_lifts.png)

![Model Leaderboard and Error Slices](outputs/figures/03_modeling/fig_02_leaderboard_and_slices.png)

![SHAP Global Drivers](outputs/figures/03_modeling/fig_04_shap_global.png)

![Next 12-Week Chain and Store Forecast](outputs/figures/03_modeling/fig_06_next_12w_forecast.png)
