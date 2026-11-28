import pytest
import numpy as np
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.forecast import mape, rmse, seasonal_naive, walk_forward_backtest, FEATURE_COLS
from pipeline.ingest import add_features
from models.inventory import compute_safety_stock, compute_reorder_point, compute_eoq


class TestMetrics:
    def test_mape_perfect(self):
        y = np.array([10.0, 20.0, 30.0])
        assert mape(y, y) == 0.0

    def test_mape_zeros_excluded(self):
        y_true = np.array([0.0, 10.0, 20.0])
        y_pred = np.array([5.0, 10.0, 20.0])
        result = mape(y_true, y_pred)
        assert result == 0.0

    def test_mape_positive(self):
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([12.0, 18.0])
        result = mape(y_true, y_pred)
        assert result > 0

    def test_rmse_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == 0.0

    def test_rmse_positive(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        assert rmse(y_true, y_pred) > 0


class TestInventory:
    def setup_method(self):
        np.random.seed(42)
        self.demand = pd.Series(np.random.poisson(5, 365))

    def test_safety_stock_positive(self):
        ss = compute_safety_stock(self.demand)
        assert ss >= 0

    def test_safety_stock_higher_service_level(self):
        ss_95 = compute_safety_stock(self.demand, service_level=0.95)
        ss_99 = compute_safety_stock(self.demand, service_level=0.99)
        assert ss_99 >= ss_95

    def test_reorder_point_exceeds_safety_stock(self):
        ss = compute_safety_stock(self.demand)
        rop = compute_reorder_point(self.demand)
        assert rop >= ss

    def test_eoq_positive(self):
        eoq = compute_eoq(annual_demand=1000)
        assert eoq > 0

    def test_eoq_zero_demand(self):
        eoq = compute_eoq(annual_demand=0)
        assert eoq == 0



def make_frame(n_pairs=2, n_days=260, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pairs):
        dates = pd.date_range("2015-01-01", periods=n_days)
        rows.append(pd.DataFrame({
            "store_id": "CA_1", "item_id": f"ITEM_{p}", "dept_id": "FOODS_1", "cat_id": "FOODS",
            "state_id": "CA", "date": dates, "sales": rng.poisson(2 + dates.dayofweek.values % 3),
            "sell_price": 3.0, "event_name_1": None, "snap_CA": 0, "snap_TX": 0, "snap_WI": 0,
            "month": dates.month,
        }))
    return pd.concat(rows).sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)


class TestNoLeakage:
    def test_features_ignore_last_28_days(self):
        raw = make_frame(n_pairs=1)
        base = add_features(raw)
        t = base["date"].iloc[100]
        changed = raw.copy()
        window = (changed["date"] > t - pd.Timedelta(days=28)) & (changed["date"] <= t)
        changed.loc[window, "sales"] += 50
        after = add_features(changed)
        cols = [c for c in FEATURE_COLS if c in base.columns]
        pd.testing.assert_series_equal(
            base.loc[base["date"] == t, cols].iloc[0], after.loc[after["date"] == t, cols].iloc[0])

    def test_no_same_day_sales_feature(self):
        assert "zero_sales_flag" not in FEATURE_COLS


class TestBacktest:
    def test_seasonal_naive_repeats_last_week(self):
        history = np.arange(14)
        assert list(seasonal_naive(history)) == list(range(7, 14)) * 4

    def test_models_scored_on_same_rows(self):
        df = add_features(make_frame())
        _, _, last_fold, _, bt = walk_forward_backtest(df)
        assert bt["n_test_rows"] == 2 * 28 * 3
        assert bt["n_pairs"] == 2
        assert set(bt["overall"]) == {"lightgbm", "sarimax", "seasonal_naive"}
        assert last_fold[["lightgbm", "sarimax", "seasonal_naive"]].notna().all().all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
