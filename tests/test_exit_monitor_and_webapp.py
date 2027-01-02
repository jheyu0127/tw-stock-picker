"""盤後出場監控（v4.0 放寬停損利）與 Web App 資料轉換單元測試（tests/test_exit_monitor_and_webapp.py）。"""
from __future__ import annotations

import datetime
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_webapp_data as bwd
import short_term_exit_monitor as stem


class TestExitMonitorAndWebapp(unittest.TestCase):
    def test_widened_sl_and_trailing_stop_v40(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h_csv = Path(tmp) / "short_term_holdings.csv"
            h_csv.write_text(
                "代號,市場,名稱,股數,買進均價,進場日,停利點,收盤硬停損,時間停損日,備註\n"
                "2330,上市,台積電,10,1000,2027-01-04,,,,-8%不應洗出\n"
                "2317,上市,鴻海,100,200,2027-01-04,,,,-10.5%應停損\n"
                "2454,上市,聯發科,10,1000,2027-01-04,,,,漲15%後回撤7%觸發移動停利\n"
                "2382,上市,廣達,100,300,2027-01-04,,,,達+18%參考停利不強制截斷\n",
                encoding="utf-8-sig",
            )
            official = {
                "2330": (920.0, "上市", "2027-01-08"),   # -8%: 舊版 -7% 會停損，新版 -10% 續抱
                "2317": (179.0, "上市", "2027-01-08"),   # -10.5%: 觸發 -10% 硬停損
                "2454": (1065.0, "上市", "2027-01-08"),  # 曾達 1150 (+15% >= 12%), 回撤 7.4% >= 6% → 移動停利
                "2382": (354.0, "上市", "2027-01-08"),   # +18% >= +16%: 提示參考停利但不強制出場
            }
            peaks = {"2330": 1000.0, "2317": 200.0, "2454": 1150.0, "2382": 354.0}
            with mock.patch.object(stem, "load_latest_radar_top4", return_value=(set(), True)):
                recs, has_urgent = stem.monitor_active_holdings(
                    h_csv, official, datetime.date(2027, 1, 8), peak_highs_override=peaks
                )
            by_code = {r["代號"]: r for r in recs}
            self.assertTrue(has_urgent)
            self.assertEqual(by_code["2330"]["狀態"], "✅ 續抱觀察")
            self.assertFalse(by_code["2330"]["urgent"])
            self.assertIn("破收盤硬停損", by_code["2317"]["狀態"])
            self.assertTrue(by_code["2317"]["urgent"])
            self.assertIn("移動停利", by_code["2454"]["狀態"])
            self.assertTrue(by_code["2454"]["urgent"])
            self.assertIn("參考停利", by_code["2382"]["狀態"])
            self.assertFalse(by_code["2382"]["urgent"])

    def test_build_webapp_data_unique_ids_and_sl_column_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 同日兩筆同代號持股不應 ID 碰撞
            (root / "short_term_holdings.csv").write_text(
                "代號,市場,名稱,股數,買進均價,進場日,停利點,收盤硬停損,時間停損日,備註\n"
                "2330,上市,台積電,10,1000,2027-01-04,1160,900,2027-01-15,第一批\n"
                "2330,上市,台積電,5,1010,2027-01-04,1170,910,2027-01-15,第二批\n",
                encoding="utf-8-sig",
            )
            hs = root / "history_short"
            hs.mkdir()
            # 同時相容舊版 (-7%) 與新版 (-10%) 停損欄位名稱
            (hs / "short_picks_2026-12-31.csv").write_text(
                "訊號類型,代號,市場,名稱,前日收盤,可買進區間,停利點,收盤硬停損(-7%)\n"
                "M,2330,上市,台積電,1000,995～1005,1080,930\n",
                encoding="utf-8-sig",
            )
            (hs / "short_picks_2027-01-04.csv").write_text(
                "訊號類型,代號,市場,名稱,前日收盤,可買進區間,停利點,收盤硬停損(-10%)\n"
                "M2,2317,上市,鴻海,200,198～202,232,180\n",
                encoding="utf-8-sig",
            )
            payload = bwd.build_payload(root)
            ids = [r["id"] for r in payload["records"]]
            self.assertEqual(len(ids), len(set(ids)))  # 所有 ID 唯一
            hold_2330 = [r for r in payload["records"] if r["code"] == "2330" and r["action"] == "buy"]
            self.assertEqual(len(hold_2330), 2)
            watch_2317 = [r for r in payload["records"] if r["code"] == "2317" and r["action"] == "watch"][0]
            self.assertIn("停損 180", watch_2317["meta"])

    def test_v45_long_term_and_v40_short_term_constants_aligned(self) -> None:
        import free_tw_all_picker as lt
        import short_term_scanner as st

        self.assertEqual(lt.SKIP_RECENT_DAYS, 5)
        self.assertEqual(lt.RANK_BUFFER_HOLD_N, 10)
        self.assertAlmostEqual(lt.SWITCH_HYST_PCT, 0.015)

        self.assertAlmostEqual(st.CLOSE_SL_PCT, stem.DEFAULT_SL_PCT)
        self.assertAlmostEqual(st.TP_REF_PCT, stem.DEFAULT_TP_PCT)
        self.assertAlmostEqual(st.TRAIL_ARM_PCT, stem.TRAIL_ARM_PCT)
        self.assertAlmostEqual(st.TRAIL_DROP_PCT, stem.TRAIL_DROP_PCT)
        self.assertEqual(st.HOLD_TRADING_DAYS, stem.MAX_HOLD_DAYS)
        self.assertEqual(st.CLOSE_SL_PCT, 0.10)
        self.assertEqual(st.TP_REF_PCT, 0.16)
        self.assertEqual(st.HOLD_TRADING_DAYS, 10)

    def test_exit_monitor_rollover_bear_guard_and_history_tracking(self) -> None:
        import pandas as pd

        from core.health import DataIssue

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_csv = root / "short_term_holdings.csv"
            # 進場日 2027-01-04，至 2027-01-15 共 10 個交易日（1/4~1/8 五日 + 1/11~1/15 五日）
            h_csv.write_text(
                "代號,市場,名稱,股數,買進均價,進場日,停利點,收盤硬停損,時間停損日,備註\n"
                "2330,上市,台積電,10,1000,2027-01-04,,,,滿10日在Top10應展期\n"
                "2317,上市,鴻海,100,200,2027-01-04,,,,滿10日跌出Top10應時間停損\n",
                encoding="utf-8-sig",
            )
            official = {
                "2330": (1030.0, "上市", "2027-01-15"),
                "2317": (205.0, "上市", "2027-01-15"),
            }
            peaks = {"2330": 1040.0, "2317": 208.0}

            # 1) 2330 在 Top-10 續榜且大盤開放 -> 展期；2317 跌出 -> 時間停損
            with mock.patch.object(stem, "load_latest_radar_top4", return_value=({"2330"}, True)):
                recs, has_urgent = stem.monitor_active_holdings(
                    h_csv, official, datetime.date(2027, 1, 15), peak_highs_override=peaks
                )
            by_code = {r["代號"]: r for r in recs}
            self.assertTrue(has_urgent)
            self.assertIn("續榜展期", by_code["2330"]["狀態"])
            self.assertFalse(by_code["2330"]["urgent"])
            self.assertIn("時間停損", by_code["2317"]["狀態"])
            self.assertTrue(by_code["2317"]["urgent"])

            # 2) 0050 破季線 -1.5% 防禦觸發 -> 強制防禦出場
            with mock.patch.object(stem, "load_latest_radar_top4", return_value=({"2330"}, True)):
                recs_bear, bear_urgent = stem.monitor_active_holdings(
                    h_csv,
                    official,
                    datetime.date(2027, 1, 8),
                    peak_highs_override=peaks,
                    bear_guard_override=(True, "0050 跌破季線 -1.5%"),
                )
            self.assertTrue(bear_urgent)
            self.assertTrue(all("防禦出場" in r["狀態"] and r["urgent"] for r in recs_bear))

            # 3) HTML 報表應正確嵌入資料健康度警示
            html_out = stem.render_exit_report_html(
                recs_bear,
                {"snapshots": 1, "evaluated_trades": 0, "win_rate_pct": 0.0, "avg_net_return_pct": 0.0},
                "2027-01-08",
                "2027-01-08 14:35",
                bear_urgent,
                health_issues=[DataIssue(source="TPEx 官方收盤價", severity="warning", message="連線失敗")],
            )
            self.assertIn("TPEx 官方收盤價", html_out)

            # 4) 決定性歷史訊號追蹤（含 -10% T+1 開盤硬停損）
            hs_dir = root / "history_short"
            hs_dir.mkdir()
            (hs_dir / "short_picks_2027-01-04.csv").write_text(
                "訊號類型,代號,市場,名稱,前日收盤,建議零股股數\n"
                "M2,2330,上市,台積電,100.0,100\n",
                encoding="utf-8-sig",
            )
            px_idx = pd.to_datetime(["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07"])
            df_px = pd.DataFrame(
                {
                    "Open": [100.0, 99.0, 88.0, 87.0],
                    "High": [101.0, 100.0, 89.0, 88.0],
                    "Low": [99.0, 88.0, 87.0, 86.0],
                    "Close": [99.5, 89.0, 87.5, 86.5],
                    "Volume": [1000.0, 1000.0, 1000.0, 1000.0],
                },
                index=px_idx,
            )
            perf = stem.track_short_history_performance(hs_dir, ohlcv_override={"2330.TW": df_px}, write_outputs=False)
            self.assertEqual(perf["evaluated_trades"], 1)
            self.assertIn("硬停損", perf["trades"][0]["狀態"])
            self.assertEqual(perf["trades"][0]["出場/追蹤日"], "2027-01-06")
            self.assertLess(perf["trades"][0]["淨報酬(%)"], -10.0)


if __name__ == "__main__":
    unittest.main()
