"""防重複抽樣與 AFML 驗證工具單元測試（tests/test_validation.py）。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from core.config import format_tw_price, roc_to_iso, round_tw_tick
from core.validation import (
    block_bootstrap_ci,
    compute_annualized_sharpe,
    compute_cpcv_pbo,
    deflated_sharpe_ratio,
    make_purged_walk_forward_folds,
    probabilistic_sharpe_ratio,
    purge_overlapping_signals,
    sanitize_corporate_action_splits,
)


class TestValidationAndConfig(unittest.TestCase):
    def test_purge_overlapping_signals(self) -> None:
        events = [
            {"bar_idx": 10, "ticker": "2330.TW", "net_ret": 0.05},
            {"bar_idx": 11, "ticker": "2330.TW", "net_ret": 0.04},  # 重疊，應剔除
            {"bar_idx": 15, "ticker": "2330.TW", "net_ret": 0.03},  # 重疊，應剔除
            {"bar_idx": 21, "ticker": "2330.TW", "net_ret": -0.02},  # 超過 cooldown=10，保留
            {"bar_idx": 11, "ticker": "2317.TW", "net_ret": 0.02},  # 不同標的，保留
        ]
        dedup = purge_overlapping_signals(events, cooldown_bars=10)
        self.assertEqual(len(dedup), 3)
        self.assertEqual([(e["ticker"], e["bar_idx"]) for e in dedup], [("2330.TW", 10), ("2317.TW", 11), ("2330.TW", 21)])

    def test_deflated_sharpe_penalizes_more_trials(self) -> None:
        rng = np.random.default_rng(42)
        rets = rng.normal(0.0020, 0.01, size=500)
        dsr_1 = deflated_sharpe_ratio(rets, n_trials=1)
        dsr_50 = deflated_sharpe_ratio(rets, n_trials=50)
        self.assertGreater(dsr_1["dsr_probability"], dsr_50["dsr_probability"])
        self.assertGreater(probabilistic_sharpe_ratio(rets, 0.0), 0.5)
        self.assertGreater(compute_annualized_sharpe(rets), 0.0)

    def test_cpcv_pbo_separates_true_alpha_from_noise(self) -> None:
        rng = np.random.default_rng(42)
        idx = pd.date_range("2020-01-01", periods=600, freq="B")
        variants = {
            "true_alpha": pd.Series(rng.normal(0.0018, 0.008, size=600), index=idx),
            "noise_a": pd.Series(rng.normal(-0.0003, 0.012, size=600), index=idx),
            "noise_b": pd.Series(rng.normal(-0.0002, 0.012, size=600), index=idx),
            "noise_c": pd.Series(rng.normal(0.0000, 0.012, size=600), index=idx),
        }
        cpcv = compute_cpcv_pbo(variants, n_blocks=6, embargo_bars=10)
        self.assertEqual(cpcv["n_splits"], 20)
        self.assertLess(cpcv["pbo"], 0.25)

    def test_sanitize_corporate_action_splits(self) -> None:
        idx = pd.date_range("2025-01-01", periods=6, freq="B")
        # 模擬第 3 天停牌後第 4 天 1 拆 2 未調整斷層（100 -> 50）
        panels = {
            "Close": pd.DataFrame({"TEST.TW": [100.0, 102.0, 102.0, 51.0, 52.0, 53.0]}, index=idx),
            "Open": pd.DataFrame({"TEST.TW": [99.0, 101.0, np.nan, 51.0, 51.5, 52.5]}, index=idx),
            "Volume": pd.DataFrame({"TEST.TW": [1000.0, 1000.0, 0.0, 2000.0, 2000.0, 2000.0]}, index=idx),
        }
        clean, fixes = sanitize_corporate_action_splits(panels)
        self.assertEqual(len(fixes), 1)
        self.assertAlmostEqual(float(clean["Close"]["TEST.TW"].iloc[2]), 51.0, places=3)

    def test_bootstrap_and_walkforward_folds(self) -> None:
        rng = np.random.default_rng(1)
        rets = rng.normal(0.0005, 0.01, size=400)
        ci = block_bootstrap_ci(rets, block_size=10, n_boot=100)
        self.assertLess(ci["cagr_ci95"][0], ci["cagr_ci95"][1])

        folds = make_purged_walk_forward_folds(n_rows=1200, start_idx=100, n_folds=4, min_train_bars=400, embargo_bars=10)
        self.assertEqual(len(folds), 4)
        for f in folds:
            self.assertEqual(f.test_start - f.train_end, 10)

    def test_tw_tick_and_roc_date(self) -> None:
        self.assertEqual(round_tw_tick(1052.0), 1050.0)
        self.assertEqual(round_tw_tick(9.876), 9.88)
        self.assertEqual(format_tw_price(1050.0), "1050")
        self.assertEqual(roc_to_iso("1160104"), "2027-01-04")
        self.assertEqual(roc_to_iso("bad"), "")

    def test_http_runtime_cache_hits_memory(self) -> None:
        from unittest import mock
        from core import http as chttp

        chttp._MEM_CACHE.clear()
        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = {"ok": True}
        fake_resp.raise_for_status.return_value = None
        with mock.patch.object(chttp.HTTP_SESSION, "get", return_value=fake_resp) as m_get:
            r1 = chttp.fetch_json("https://example.invalid/test_cache_unit", retries=1, ttl_sec=60)
            r2 = chttp.fetch_json("https://example.invalid/test_cache_unit", retries=1, ttl_sec=60)
        self.assertEqual(r1, {"ok": True})
        self.assertEqual(r2, {"ok": True})
        self.assertEqual(m_get.call_count, 1)  # 第二次直接命中快取，不重發 HTTP
        chttp._MEM_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
