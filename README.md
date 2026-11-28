# Supply Chain Demand Intelligence Platform

> Leak-free 28-day demand forecasting on real M5 Walmart sales: LightGBM against SARIMAX and a seasonal-naive baseline across 3 walk-forward folds, plus safety stock, reorder point and EOQ for 300 item-store pairs.

---

## Problem

Retailers lose margin two ways: stockouts when demand is under-forecast and excess inventory when it is over-forecast. Most store-level demand is intermittent. In this sample 69% of item-days sell nothing, which makes forecasts hard to evaluate and easy to overstate.

## Approach

**Why common approaches fall short.** Many demand-forecasting projects report a headline MAPE that the model could never achieve in production. Features built from yesterday's sales, or a flag for whether today sold anything, quietly hand the model part of the answer when the real task is to forecast four weeks ahead. Comparisons against statistical baselines are often run on different item sets or different horizons, and MAPE ignores zero-sales days entirely, so one metric can crown a winner that loses on the rest.

**What this project set out to find.** The goal was a forecast evaluated the way it would be used: every feature only uses data available 28 days before the forecast date, every model is scored on the same item-store pairs and days, and results are reported on three metrics rather than one. The question was whether a global LightGBM model genuinely beats per-series SARIMAX under those conditions, and by how much, before turning demand statistics into inventory targets.

## Solution

- **Data** — M5 Forecasting (Kaggle): `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`. Sample of 3 stores (CA_1, TX_1, WI_1) × the same 100 randomly sampled items = 300 item-store pairs, 557,400 rows from 2011-03-25 to 2016-04-24 after feature warm-up.
- **Features (21)** — calendar (day of week, day of month, week of year, month, quarter), event and SNAP flags, sell price and price momentum, sales lags of 28, 35 and 42 days, 7- and 28-day rolling mean and standard deviation ending 28 days back, 28-day zero-sales rate ending 28 days back, and 4 encoded categoricals (category, department, store, state). A unit test changes the last 28 days of sales and asserts no feature moves.
- **Walk-forward backtest** — 3 folds of 28 days ending 2016-04-24. In each fold LightGBM trains on data up to 28 days before the fold, early-stops on those 28 days, and forecasts the fold. SARIMAX(1,1,1)(0,1,1,7) is fit per pair on all history before the fold (300 fits per fold, run in parallel). Seasonal naive repeats the last observed week.
- **Metrics** — MAPE on days with sales, RMSE and MAE on all days, for all three models on the same 25,200 test rows.
- **Inventory** — per pair from historical daily demand: safety stock at a 95% service level with a 7-day lead time, reorder point, and EOQ with a $50 order cost and 25% annual holding cost on average price. Risk tiers split pairs into thirds by zero-sales rate.
- **Tracking and UI** — MLflow logs every model's metrics; Streamlit shows the results and inventory table; Plotly writes interactive HTML charts.

## Outcome

### Forecast accuracy (3 folds × 28 days × 300 pairs = 25,200 rows)

| Model | MAPE (sales days) | RMSE (all days) | MAE (all days) |
|---|---|---|---|
| LightGBM | **56.92%** | 1.773 | 0.981 |
| SARIMAX | 59.21% | **1.700** | **0.932** |
| Seasonal naive | 82.64% | 2.176 | 1.098 |

- LightGBM is 2.29pp better than SARIMAX on MAPE. SARIMAX is better on RMSE and MAE, which also count the zero-sales days.
- The split holds in every fold: LightGBM has lower MAPE in all 3 folds (by 1.2 to 3.9pp) and SARIMAX has lower MAE in all 3.
- Both models clearly beat the seasonal-naive baseline on all three metrics.
- SHAP ranks the 28-day rolling mean first (mean |SHAP| 0.41), followed by the 28-day rolling standard deviation, 7-day rolling mean and day of week.
- The original version of this project reported 58.67% MAPE and a 14.79pp lead over SARIMAX. That result came from a same-day zero-sales feature, short lags that read inside the forecast window, and a SARIMAX baseline scored on only the 20 highest-volume pairs. All three were fixed.

### Inventory (300 pairs)

| Metric | Value |
|---|---|
| Average safety stock | 5.59 units |
| Average reorder point | 11.92 units |
| Average EOQ | 185.25 units |
| High-risk pairs (top third, ≥ 82.5% zero-sales days) | 100 |
| Zero-sales rate overall | 69.21% |

Inventory targets use historical demand statistics, not the forecast.

## Visualizations

### Daily Sales Trend
![Daily Sales](images/eda_daily_sales_trend.png)

### Sales by Category
![Sales by Category](images/eda_sales_by_category.png)

### Sales by Day of Week
![Sales by DOW](images/eda_sales_by_dow.png)

### Price Elasticity
![Price Elasticity](images/eda_price_elasticity.png)

### Event Impact on Sales
![Event Impact](images/eda_event_impact.png)

### Model Comparison
![Model Metrics](images/model_metrics.png)

### Actual vs LightGBM, Final Fold
![Actual vs Predicted](images/model_actual_vs_predicted.png)

### SHAP Feature Importance
![SHAP](images/model_shap_importance.png)

### Safety Stock vs Demand
![Safety Stock](images/inventory_safety_stock.png)

### Inventory Risk by Store
![Risk by Store](images/inventory_risk_by_store.png)

## Architecture

```mermaid
flowchart LR
    R[M5 raw CSVs<br/>sales · calendar · prices] --> S[Sample 3 stores × 100 items<br/>300 pairs]
    S --> F[21 features<br/>all history ≥ 28 days back]
    F --> E[EDA<br/>Plotly charts]
    F --> B[Walk-forward backtest<br/>3 × 28-day folds]
    B --> L[LightGBM<br/>global model]
    B --> X[SARIMAX<br/>300 per-pair fits]
    B --> N[Seasonal naive]
    L --> M[MAPE · RMSE · MAE<br/>same 25,200 rows]
    X --> M
    N --> M
    L --> SH[SHAP]
    S --> I[Safety stock · ROP · EOQ<br/>risk tiers]
    M --> O[(final_results.json)]
    SH --> O
    I --> O
    M --> ML[MLflow]
    O --> D[Streamlit dashboard]
```

## Stack

| Component | Technology |
|---|---|
| Data processing | pandas, NumPy |
| Forecasting | LightGBM, statsmodels SARIMAX, joblib |
| Inventory | SciPy |
| Explainability | SHAP TreeExplainer |
| Tracking | MLflow |
| Visualization | Plotly, Streamlit |
| Testing | pytest (14 tests, including a leakage test) |

## Setup

Download the M5 data from https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and place `sales_train_validation.csv`, `calendar.csv` and `sell_prices.csv` in `data/raw/`.

```bash
python3 -m venv ~/.venvs/supply-chain
source ~/.venvs/supply-chain/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
export MLFLOW_ALLOW_FILE_STORE=true
python main.py
streamlit run dashboard/app.py
```

The full run takes about 4 minutes on a 10-core laptop.

## References

Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364.

Hyndman, R.J. & Koehler, A.B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688.

Lundberg, S. & Lee, S.I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*.
