import pandas as pd
import numpy as np
import mlflow
import shap
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
from joblib import Parallel, delayed
import lightgbm as lgb

OUTPUTS = Path("data/outputs")
IMAGES = Path("images")
OUTPUTS.mkdir(parents=True, exist_ok=True)
IMAGES.mkdir(exist_ok=True)

FEATURE_COLS = [
    "sell_price", "has_event", "snap", "dayofweek", "dayofmonth",
    "weekofyear", "month", "quarter", "lag_28", "lag_35", "lag_42",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7", "rolling_std_28",
    "price_momentum", "zero_rate_28",
]
CAT_COLS = ["cat_id", "dept_id", "store_id", "state_id"]
FORECAST_HORIZON = 28
N_FOLDS = 3
MODELS = ["lightgbm", "sarimax", "seasonal_naive"]


def mape(y_true, y_pred):
    mask = y_true > 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def score(y_true, y_pred):
    return {
        "mape": round(float(mape(y_true, y_pred)), 4),
        "rmse": round(float(rmse(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


def save(fig, name):
    fig.write_html(str(OUTPUTS / f"{name}.html"))
    try:
        fig.write_image(str(IMAGES / f"{name}.png"), width=1200, height=600)
    except Exception:
        pass


def encode_categoricals(df):
    df = df.copy()
    encoders = {}
    for col in CAT_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def train_lgbm(X_train, y_train, X_val, y_val):
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=127,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)],
    )
    return model


def sarimax_forecast(train):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings
    warnings.filterwarnings("ignore")
    fit = SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 7),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return np.maximum(0, np.asarray(fit.forecast(steps=FORECAST_HORIZON)))


def seasonal_naive(train):
    return np.tile(np.asarray(train)[-7:], FORECAST_HORIZON // 7)


def backtest_fold(df, feature_cols, origin):
    es_start = origin - pd.Timedelta(days=FORECAST_HORIZON)
    train_df = df[df["date"] <= es_start]
    es_df = df[(df["date"] > es_start) & (df["date"] <= origin)]
    test_df = df[(df["date"] > origin) & (df["date"] <= origin + pd.Timedelta(days=FORECAST_HORIZON))]
    test_df = test_df.sort_values(["store_id", "item_id", "date"]).copy()

    model = train_lgbm(train_df[feature_cols].values, train_df["sales"].values,
                       es_df[feature_cols].values, es_df["sales"].values)
    test_df["lightgbm"] = np.maximum(0, model.predict(test_df[feature_cols].values))

    history = [g.loc[g["date"] <= origin, "sales"].values
               for _, g in df.groupby(["store_id", "item_id"])]
    assert len(test_df) == len(history) * FORECAST_HORIZON
    test_df["sarimax"] = np.concatenate(Parallel(n_jobs=-1)(delayed(sarimax_forecast)(h) for h in history))
    test_df["seasonal_naive"] = np.concatenate([seasonal_naive(h) for h in history])
    return model, test_df, len(train_df)


def walk_forward_backtest(df):
    print("\n=== Walk-Forward Backtest ===")

    df, encoders = encode_categoricals(df)
    feature_cols = FEATURE_COLS + [c + "_enc" for c in CAT_COLS if c in df.columns]
    feature_cols = [c for c in feature_cols if c in df.columns]
    df = df.dropna(subset=feature_cols + ["sales"]).sort_values(["store_id", "item_id", "date"])

    end = df["date"].max()
    origins = [end - pd.Timedelta(days=FORECAST_HORIZON * k) for k in range(N_FOLDS, 0, -1)]

    folds, tests = [], []
    for origin in origins:
        model, test_df, n_train = backtest_fold(df, feature_cols, origin)
        fold = {"origin": str(origin.date()), "n_train": n_train, "n_test": len(test_df),
                **{m: score(test_df["sales"].values, test_df[m].values) for m in MODELS}}
        print(f"Fold {fold['origin']}: " + " | ".join(f"{m} MAPE {fold[m]['mape']:.2f}%" for m in MODELS))
        folds.append(fold)
        tests.append(test_df)

    all_tests = pd.concat(tests)
    overall = {m: score(all_tests["sales"].values, all_tests[m].values) for m in MODELS}
    for m in MODELS:
        print(f"{m}: MAPE {overall[m]['mape']:.2f}% | RMSE {overall[m]['rmse']:.4f} | MAE {overall[m]['mae']:.4f}")

    return model, feature_cols, test_df, test_df["lightgbm"].values, {
        "overall": overall, "folds": folds, "n_test_rows": len(all_tests),
        "n_pairs": int(all_tests.groupby(["store_id", "item_id"]).ngroups),
        "best_iteration": model.best_iteration_,
    }


def compute_shap(model, X, feature_cols, n_samples=500):
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X[:n_samples])
    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance = dict(sorted(
        zip(feature_cols, [round(float(v), 4) for v in mean_abs]),
        key=lambda x: x[1], reverse=True
    ))
    return importance


def plot_results(val_df, preds, shap_importance, overall):
    val_df = val_df.copy()
    val_df["predicted"] = preds

    store_actual = val_df.groupby("date")["sales"].sum().reset_index()
    store_pred = val_df.groupby("date")["predicted"].sum().reset_index()
    merged = store_actual.merge(store_pred, on="date")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=merged["date"], y=merged["sales"],
                             name="Actual", line=dict(color="#2ecc71", width=2)))
    fig.add_trace(go.Scatter(x=merged["date"], y=merged["predicted"],
                             name="Predicted", line=dict(color="#e74c3c", width=2, dash="dash")))
    fig.update_layout(title="Walk-Forward Backtest: Actual vs LightGBM, Final 28-Day Fold",
                      xaxis_title="Date", yaxis_title="Total Units Sold")
    save(fig, "model_actual_vs_predicted")

    shap_df = pd.DataFrame(list(shap_importance.items())[:15],
                            columns=["Feature", "SHAP"])
    fig = px.bar(shap_df, x="SHAP", y="Feature", orientation="h",
                 title="Top 15 SHAP Feature Importances (LightGBM Demand Forecast)",
                 labels={"SHAP": "Mean |SHAP Value|", "Feature": "Feature"},
                 color="SHAP", color_continuous_scale="Blues")
    save(fig, "model_shap_importance")

    metrics_df = pd.DataFrame([
        {"Model": m, "Metric": k.upper(), "Value": v}
        for m in MODELS for k, v in overall[m].items()
    ])
    fig = px.bar(metrics_df, x="Metric", y="Value", color="Model", barmode="group",
                 facet_col="Metric", title="Walk-Forward Metrics by Model (3 Folds x 28 Days)",
                 text="Value")
    fig.update_xaxes(matches=None)
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    save(fig, "model_metrics")


def run_models(df):
    mlflow.set_experiment("supply_chain_demand_forecast")

    with mlflow.start_run(run_name="lgbm_walk_forward"):
        model, feature_cols, val_df, preds, bt = walk_forward_backtest(df)
        overall = bt["overall"]
        metrics = {**overall["lightgbm"], "n_folds": N_FOLDS, "n_test_rows": bt["n_test_rows"],
                   "n_pairs": bt["n_pairs"], "best_iteration": bt["best_iteration"]}
        sarimax_mape = overall["sarimax"]["mape"]

        shap_importance = compute_shap(model, val_df[feature_cols].values, feature_cols)

        for m in MODELS:
            for k, v in overall[m].items():
                mlflow.log_metric(f"{m}_{k}", v)
        mlflow.log_param("n_estimators", model.n_estimators)
        mlflow.log_param("n_folds", N_FOLDS)

        mape_improvement = round(sarimax_mape - metrics["mape"], 2)

        plot_results(val_df, preds, shap_importance, overall)

        print(f"\nSARIMAX MAPE: {sarimax_mape:.2f}%")
        print(f"LightGBM MAPE: {metrics['mape']:.2f}%")
        print(f"MAPE improvement over SARIMAX: {mape_improvement:.2f}pp")

    return {
        "model": model,
        "metrics": metrics,
        "sarimax_mape": sarimax_mape,
        "mape_improvement": mape_improvement,
        "baselines": overall,
        "folds": bt["folds"],
        "shap_importance": shap_importance,
        "feature_cols": feature_cols,
    }
