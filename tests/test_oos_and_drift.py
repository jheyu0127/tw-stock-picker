"""2027+ 樣本外參數鎖定指紋、月度實盤 vs 回測偏差報告與 2028 日曆預警單元測試。"""
from __future__ import annotations

import datetime
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tw_calendar as twcal
from core.drift import build_live_vs_backtest_report, render_drift_html, render_drift_markdown
from core.oos_protocol import audit_live_strategy_freeze
from live_vs_backtest_report import generate_monthly_drift_report


class TestOosAndDriftReport(unittest.TestCase):
    def test_frozen_strategy_fingerprints_intact(self) -> None:
        audit = audit_live_strategy_freeze()
        self.assertTrue(audit["all_frozen_intact"], msg=str(audit))
        self.assertTrue(audit["long_term"]["intact"])
        self.assertTrue(audit["short_term"]["intact"])
        self.assertEqual(len(audit["long_term"]["live_fingerprint"]), 16)
        self.assertEqual(len(audit["short_term"]["live_fingerprint"]), 16)

    def test_monthly_drift_report_insufficient_and_alert_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "history").mkdir()
            (root / "history_short").mkdir()
            (root / "history" / "picks_2027-01-05.csv").write_text("代號,名稱\n0050,元大台灣50\n", encoding="utf-8-sig")
            (root / "history_short" / "short_picks_2027-01-05.csv").write_text("代號,名稱\n2330,台積電\n", encoding="utf-8-sig")
            # 1) 樣本數不足 (< 15 筆) -> INSUFFICIENT_SAMPLE
            (root / "short_term_trades_log.csv").write_text(
                "進場日,出場日,持有交易日,代號,市場,名稱,股數,買進均價,賣出均價,已實現淨損益(元),淨報酬率(%),備註\n"
                "2027-01-05,2027-01-12,5,2330,上市,台積電,10,1000,1050,450,4.5,測試\n",
                encoding="utf-8-sig",
            )
            rep_small, paths = generate_monthly_drift_report(root, output_dir=root / "reports", report_month="2027-01")
            self.assertEqual(rep_small["overall_status"], "INSUFFICIENT_SAMPLE")
            self.assertEqual(rep_small["short_term"]["realized_trades_oos_2027_plus"]["count"], 1)
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["md"].exists())
            self.assertTrue(paths["html"].exists())
            parsed = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(parsed["report_month"], "2027-01")

            # 2) 模擬 16 筆連續虧損 OOS 交易 -> 應觸發 ALERT
            rows = [
                "進場日,出場日,持有交易日,代號,市場,名稱,股數,買進均價,賣出均價,已實現淨損益(元),淨報酬率(%),備註"
            ]
            for i in range(16):
                rows.append(f"2027-01-{i+5:02d},2027-01-{i+6:02d},2,2330,上市,台積電,10,1000,960,-400,-4.0,虧損{i}")
            (root / "short_term_trades_log.csv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

            rep_alert = build_live_vs_backtest_report(root, report_month="2027-02")
            self.assertEqual(rep_alert["short_term"]["status"], "ALERT")
            self.assertEqual(rep_alert["overall_status"], "ALERT")
            md = render_drift_markdown(rep_alert)
            html_doc = render_drift_html(rep_alert)
            self.assertIn("顯著偏差", md)
            self.assertIn("2027-02", html_doc)

    def test_2028_calendar_december_prewarning(self) -> None:
        twcal._resolve_year.cache_clear()
        with mock.patch.dict(os.environ, {"TW_CALENDAR_OFFLINE": "1", "TW_CALENDAR_STRICT": "0"}):
            # 2027 年 12 月執行 --check 時，應偵測到 2028 尚未建檔並回傳預警 exit code 1
            exit_code = twcal._cli_check(datetime.date(2027, 12, 5))
            self.assertEqual(exit_code, 1)
        twcal._resolve_year.cache_clear()


if __name__ == "__main__":
    unittest.main()
