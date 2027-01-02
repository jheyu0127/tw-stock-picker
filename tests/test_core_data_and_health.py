"""core/data.py、core/health.py 與重試／快取／降級機制單元測試。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import requests

import core.data as cdata
from core.health import (
    DataHealthTracker,
    append_workflow_step_warning,
    load_workflow_step_warnings,
    render_health_banner_html,
)


class _DummyResponse:
    def __init__(self, status_code: int = 200, payload: object = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.encoding: str | None = "utf-8"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> object:
        return self._payload


class TestCoreDataAndHealth(unittest.TestCase):
    def setUp(self) -> None:
        cdata.clear_cache()

    def test_fetch_json_retries_then_caches(self) -> None:
        calls = {"n": 0}

        def fake_get(url: str, headers: dict, timeout: float) -> _DummyResponse:
            calls["n"] += 1
            if calls["n"] == 1:
                raise requests.ConnectionError("transient reset")
            return _DummyResponse(200, payload={"ok": True, "url": url})

        dummy_sess = mock.MagicMock()
        dummy_sess.get.side_effect = fake_get
        with mock.patch.object(cdata, "_get_http_session", return_value=dummy_sess), mock.patch("time.sleep"):
            first = cdata.fetch_json("https://example.test/api", retries=3, delay=0.1, cache_ttl=60.0)
            second = cdata.fetch_json("https://example.test/api", retries=3, delay=0.1, cache_ttl=60.0)

        self.assertEqual(first["ok"], True)
        self.assertEqual(second, first)
        # 第一次重試後成功共呼叫 2 次，第二次直接命中快取不再發請求
        self.assertEqual(calls["n"], 2)

    def test_fetch_finmind_rate_limit_402_records_health_issue(self) -> None:
        tracker = DataHealthTracker()
        dummy_sess = mock.MagicMock()
        dummy_sess.get.return_value = _DummyResponse(402, payload={"msg": "quota exceeded"})

        with mock.patch.object(cdata, "_get_http_session", return_value=dummy_sess):
            rows = cdata.fetch_finmind_dataset(
                "TaiwanStockPrice",
                "0050",
                "2026-12-01",
                retries=2,
                use_cache=False,
                tracker=tracker,
            )

        self.assertEqual(rows, [])
        self.assertTrue(tracker.has_issues())
        summary = tracker.summary_dict()
        self.assertEqual(summary["status"], "degraded")
        self.assertEqual(summary["warning_count"], 1)
        self.assertIn("HTTP 402", summary["issues"][0]["message"])

    def test_fetch_yahoo_chart_direct_restores_adj_ohlc_ratio(self) -> None:
        # 模擬 1 拆 2 還原比例（raw close 200 -> adjclose 100，Open/High/Low 應同步除以 2）
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {"exchangeTimezoneName": "Asia/Taipei"},
                        "timestamp": [1735862400, 1735948800],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [198.0, 100.0],
                                    "high": [204.0, 104.0],
                                    "low": [196.0, 99.0],
                                    "close": [200.0, 102.0],
                                    "volume": [10000, 20000],
                                }
                            ],
                            "adjclose": [{"adjclose": [100.0, 102.0]}],
                        },
                    }
                ]
            }
        }
        dummy_sess = mock.MagicMock()
        dummy_sess.get.return_value = _DummyResponse(200, payload=payload)

        with mock.patch.object(cdata, "_get_http_session", return_value=dummy_sess):
            df = cdata.fetch_yahoo_chart_direct("2330.TW", period="1mo", retries=1, use_cache=False)

        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(float(df["Open"].iloc[0]), 99.0, places=4)
        self.assertAlmostEqual(float(df["High"].iloc[0]), 102.0, places=4)
        self.assertAlmostEqual(float(df["Close"].iloc[0]), 100.0, places=4)
        self.assertAlmostEqual(float(df["Close"].iloc[1]), 102.0, places=4)

    def test_sync_ohlcv_with_finmind_appends_newer_trading_day(self) -> None:
        base_df = pd.DataFrame(
            {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Volume": [5000.0]},
            index=pd.to_datetime(["2027-01-04"]),
        )
        fm_rows = [
            {"date": "2027-01-04", "open": 100.0, "max": 101.0, "min": 99.0, "close": 100.5, "Trading_Volume": 5000},
            {"date": "2027-01-05", "open": 101.0, "max": 103.0, "min": 100.5, "close": 102.5, "Trading_Volume": 6500},
        ]
        with mock.patch.object(cdata, "fetch_finmind_dataset", return_value=fm_rows):
            merged, src = cdata.sync_ohlcv_with_finmind(base_df, "0050")

        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(float(merged["Close"].iloc[-1]), 102.5)
        self.assertIn("FinMind補齊至 2027-01-05", src)

    def test_health_tracker_dedup_workflow_warnings_and_html_banner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            append_workflow_step_warning(
                root,
                "etf_tracker.py",
                "盤前 ETF 追蹤失敗",
                severity="error",
                impact="早報缺少長線 ETF 總覽",
            )
            tracker = DataHealthTracker()
            loaded = load_workflow_step_warnings(root, tracker=tracker)
            # 重複記錄同一訊息應自動去重
            tracker.record("etf_tracker.py", "盤前 ETF 追蹤失敗", severity="error", impact="早報缺少長線 ETF 總覽")
            tracker.record("TDCC 集保大戶", "連線逾時", severity="warning", impact="大戶欄位顯示 —")

            self.assertEqual(len(loaded), 1)
            summary = tracker.summary_dict()
            self.assertEqual(summary["status"], "error")
            self.assertEqual(summary["error_count"], 1)
            self.assertEqual(summary["warning_count"], 1)

            banner = render_health_banner_html(tracker.issues())
            self.assertIn("etf_tracker.py", banner)
            self.assertIn("TDCC 集保大戶", banner)
            self.assertIn("共 2 項", banner)
            self.assertEqual(render_health_banner_html([]), "")


if __name__ == "__main__":
    unittest.main()
