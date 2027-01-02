"""短線波段雷達 v4.0 市場閘門、W2/M2 訊號、籌碼雙防雷與資金正規化快照測試。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from core.health import DataIssue
from core.short_term_report import render_short_term_html_report
from core.short_term_signals import (
    apply_secondary_filters_and_select,
    compute_night_buy_shift,
    evaluate_overnight_risk,
    evaluate_short_term_market_gate,
    evaluate_single_stock_signal,
)


def _make_ohlcv(closes: list[float], daily_vol: float = 3_000_000.0, start: str = "2026-06-01") -> pd.DataFrame:
    idx = pd.bdate_range(start=start, periods=len(closes))
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": arr * 0.996,
            "High": arr * 1.012,
            "Low": arr * 0.988,
            "Close": arr,
            "Volume": np.full(len(closes), daily_vol, dtype=float),
        },
        index=idx,
    )


class TestShortTermScannerSnapshot(unittest.TestCase):
    def test_market_gate_modes_active_defense_highvol_and_overnight_shock(self) -> None:
        # 1. 平穩上漲 -> ACTIVE 滿倉
        bull_df = _make_ohlcv(list(np.linspace(180.0, 210.0, 90)))
        calm_overnight = evaluate_overnight_risk(
            {"contract": "202701", "day": {"date": "2027-01-04", "close": 23000, "chg": 50, "pct": 0.2}, "night": {"date": "2027-01-04", "close": 23020, "chg": 20, "pct": 0.1}},
            {"date": "2027-01-04", "close": 5200, "ret1_pct": 0.5, "bias60_pct": 3.0},
            {"date": "2027-01-04", "close": 200, "ret1_pct": 0.4, "bias60_pct": 2.0},
            {"date": "2027-01-04", "close": 14.5, "ret1_pct": -1.0, "bias60_pct": -5.0},
        )
        gate_active = evaluate_short_term_market_gate(bull_df, calm_overnight)
        self.assertEqual(gate_active["market_mode"], "ACTIVE")
        self.assertFalse(gate_active["watch_only"])
        self.assertEqual(gate_active["active_budget"], 25000)

        # 2. 隔夜台指夜盤急殺 -2.0% -> OVERNIGHT_SHOCK 強制轉 0 股觀察防接刀
        shock_overnight = evaluate_overnight_risk(
            {"contract": "202701", "day": None, "night": {"date": "2027-01-04", "close": 22500, "chg": -460, "pct": -2.0}},
            None,
            None,
            None,
        )
        self.assertTrue(shock_overnight["overnight_shock"])
        gate_shock = evaluate_short_term_market_gate(bull_df, shock_overnight)
        self.assertEqual(gate_shock["market_mode"], "OVERNIGHT_SHOCK")
        self.assertTrue(gate_shock["watch_only"])
        self.assertEqual(gate_shock["active_budget"], 0)

        # 3. 守季線但跌破月線 -> DEFENSE_HALF 防禦半倉（12,500）
        half_closes = list(np.linspace(180.0, 215.0, 82)) + [214.0, 212.5, 211.0, 209.5, 208.5, 207.8, 207.2, 206.8]
        gate_half = evaluate_short_term_market_gate(_make_ohlcv(half_closes), calm_overnight)
        self.assertEqual(gate_half["market_mode"], "DEFENSE_HALF")
        self.assertFalse(gate_half["watch_only"])
        self.assertEqual(gate_half["active_budget"], 12500)

        # 4. 近 10 日高波動 >= 25% -> HIGH_VOL_GUARD
        hv_tail = [205.0, 214.0, 203.0, 215.0, 204.0, 216.0, 205.0, 217.0, 206.0, 218.0]
        hv_closes = list(np.linspace(180.0, 205.0, 80)) + hv_tail
        gate_hv = evaluate_short_term_market_gate(_make_ohlcv(hv_closes), calm_overnight)
        self.assertEqual(gate_hv["market_mode"], "HIGH_VOL_GUARD")
        self.assertTrue(gate_hv["watch_only"])

    def test_night_buy_shift_bounds(self) -> None:
        shift_dn, lbl_dn = compute_night_buy_shift({"tx": {"night": {"pct": -4.0}}})
        self.assertAlmostEqual(shift_dn, -0.012)
        self.assertIn("夜盤校正", lbl_dn)

        shift_up, _ = compute_night_buy_shift({"tx": {"night": {"pct": 4.0}}})
        self.assertAlmostEqual(shift_up, 0.008)

        shift_flat, lbl_flat = compute_night_buy_shift({"tx": {"night": {"pct": 0.1}}})
        self.assertEqual(shift_flat, 0.0)
        self.assertEqual(lbl_flat, "夜盤持平")

    def test_w2_m2_and_foreign_dump_signal_classification(self) -> None:
        # 構造 130 日強勢上漲（Skip-5 動能 > 10%）後近 5 日淺回檔但仍守在月線之上 -> 應命中 W2
        up_125 = list(np.linspace(100.0, 140.0, 125))
        w2_closes = up_125 + [139.5, 139.0, 138.6, 138.3, 138.0]
        base_row = {
            "Code": "2330",
            "Market": "上市",
            "Name": "測試龍頭W2",
            "MarketCapBillion": 1000.0,
            "RevYoY": 25.0,
            "RevSustained": 24.0,
            "TrustNet5D": 1_000_000.0,
            "ForeignNet5D": 2_000_000.0,
            "TrustBuyDays5D": 4,
            "IsNotice": False,
        }
        sig_w2, reason_w2 = evaluate_single_stock_signal(
            base_row,
            _make_ohlcv(w2_closes),
            mom60_0050=0.02,
            night_shift=0.0,
            night_shift_label="夜盤持平",
            active_budget=25000,
            watch_only=False,
        )
        self.assertEqual(reason_w2, "")
        assert sig_w2 is not None
        self.assertEqual(sig_w2["_strat_code"], "W2")
        self.assertIn("W2", sig_w2["訊號類型"])
        self.assertGreater(sig_w2["建議零股股數"], 0)

        # 構造 130 日連續平滑走強（近 5 日續漲 +2.5%，非回檔）-> 應命中 M2
        m2_closes = list(np.linspace(100.0, 126.0, 125)) + [126.6, 127.2, 127.8, 128.5, 129.2]
        sig_m2, _ = evaluate_single_stock_signal(
            {**base_row, "Code": "2454", "Name": "測試領頭M2"},
            _make_ohlcv(m2_closes),
            mom60_0050=0.02,
            night_shift=0.0,
            night_shift_label="夜盤持平",
            active_budget=25000,
            watch_only=False,
        )
        assert sig_m2 is not None
        self.assertEqual(sig_m2["_strat_code"], "M2")

        # 外資 5 日重賣佔 5 日量 > 5% 且法人合計偏空 -> 應觸發 foreign_dump 防雷剔除
        dump_row = {**base_row, "Code": "9999", "TrustNet5D": 0.0, "ForeignNet5D": -1_500_000.0}
        sig_dump, reason_dump = evaluate_single_stock_signal(
            dump_row,
            _make_ohlcv(m2_closes, daily_vol=3_000_000.0),  # 5日量 15,000 張, 外資 -1,500 張 = -10%
            mom60_0050=0.02,
            night_shift=0.0,
            night_shift_label="夜盤持平",
            active_budget=25000,
            watch_only=False,
        )
        self.assertIsNone(sig_dump)
        self.assertEqual(reason_dump, "foreign_dump")

    def test_secondary_filters_rollover_budget_cap_and_html_banner(self) -> None:
        rng = np.random.default_rng(7)
        idx = pd.bdate_range("2026-09-01", periods=60)
        r_a = pd.Series(rng.normal(0.002, 0.01, 60), index=idx)
        r_b = pd.Series(rng.normal(0.002, 0.01, 60), index=idx)
        r_c = pd.Series(rng.normal(0.002, 0.01, 60), index=idx)
        r_d = pd.Series(rng.normal(0.002, 0.01, 60), index=idx)
        r_corr = r_a * 0.99 + 0.0001  # 與 A 高度相關 (>0.70)

        def _cand(code: str, score: float, px: float = 100.0, notice: str = "正常") -> dict:
            return {
                "訊號類型": "🔥 M2｜風險調整品質動能",
                "代號": code,
                "市場": "上市",
                "名稱": f"股{code}",
                "總市值(億)": 500.0,
                "前日收盤": px,
                "當日漲跌(%)": 1.2,
                "可買進區間": "99.0～101.0",
                "買價基準": "夜盤持平",
                "跳空放棄價": "103.0",
                "停利點": "116.0",
                "停利幅度(%)": 16.0,
                "收盤硬停損(-10%)": "90.0",
                "投信5日(張)": 200,
                "外資5日(張)": 500,
                "法人5日佔比(%)": 5.0,
                "投信連買天數": 3,
                "注意股": notice,
                "觸發原因": "測試訊號",
                "建議零股股數": 250,
                "預估投入(元)": 25000,
                "最大風險(元)": 2700,
                "倉位層級": "標準 1.0x",
                "_strat_code": "M2",
                "_anchor_px": px,
                "_bmult": 1.0,
                "_score": score,
            }

        cands = [
            _cand("A001", 150.0),
            _cand("DAYT", 149.0),     # 當沖 52% >= 45% -> 應剔除
            _cand("LEND", 148.0),     # 借券 3.5% >= 3.0% -> 應剔除
            _cand("CORR", 147.0),     # 與 A001 高相關 -> 應剔除
            _cand("B002", 146.0),
            _cand("C003", 145.0),
            _cand("D004", 144.0, notice="⚠️注意股"),  # 注意股強制 0.5x
        ]
        returns_map = {"A001": r_a, "DAYT": r_b, "LEND": r_c, "CORR": r_corr, "B002": r_b, "C003": r_c, "D004": r_d}
        # 給 A/B/C 各 1.5x Kronos 加權（合計超過 4.0，驗證資金總額上限正規化 <= 100,000）
        kronos_map = {
            c: {"bonus": 5.0, "pred_ret_7d": 3.5, "pred_max_up_7d": 6.0, "badge": "🚀 AI看漲", "color": "#dc2626", "budget_mult": 1.5, "tier_label": "加碼 1.5x"}
            for c in ("A001", "B002", "C003", "D004")
        }
        st_chips_map = {
            "DAYT": {"MarginChg10DPct": 0.0, "DayTradePct": 52.0, "LendFee5DPct": 0.5},
            "LEND": {"MarginChg10DPct": 0.0, "DayTradePct": 20.0, "LendFee5DPct": 3.5},
            "A001": {"MarginChg10DPct": 5.0, "DayTradePct": 25.0, "LendFee5DPct": 0.4},
            "B002": {"MarginChg10DPct": 35.0, "DayTradePct": 22.0, "LendFee5DPct": 0.3},  # 融資過熱 -6 分
            "C003": {"MarginChg10DPct": 2.0, "DayTradePct": 18.0, "LendFee5DPct": 0.2},
            "D004": {"MarginChg10DPct": 1.0, "DayTradePct": 15.0, "LendFee5DPct": 0.2},
        }
        sel = apply_secondary_filters_and_select(
            cands,
            returns_map,
            kronos_map=kronos_map,
            st_chips_map=st_chips_map,
            tdcc_map={"A001": {"big400_pct": 72.5, "big1000_pct": 61.0}},
            exdiv_map={"C003": "📅 2027-01-08 除息(5.00元)"},  # 殖利率 5% >= 3% -> 扣分並加警語
            active_budget=25000,
            watch_only=False,
            defense_half_mode=False,
            deadline_str="2027-01-18",
            max_picks=4,
            rollover_rank_n=10,
            max_short_corr=0.70,
            close_sl_pct=0.10,
            news_fetcher=lambda code, name: [{"date": "2027-01-04", "title": f"{code} {name} 業績創高"}],
        )

        picked_codes = [p["代號"] for p in sel["final_picks"]]
        self.assertEqual(set(picked_codes), {"A001", "B002", "C003", "D004"})
        self.assertEqual(sel["skipped_daytrade"], 1)
        self.assertEqual(sel["skipped_lendfee"], 1)
        self.assertEqual(sel["skipped_corr"], 1)
        self.assertNotIn("DAYT", sel["rollover_top10_codes"])
        self.assertNotIn("LEND", sel["rollover_top10_codes"])

        # 資金總額上限正規化：4 檔合計不得超過 25,000 * 4 = 100,000
        total_est = sum(int(p["預估投入(元)"]) for p in sel["final_picks"])
        self.assertLessEqual(total_est, 100_000)

        by_code = {p["代號"]: p for p in sel["final_picks"]}
        self.assertEqual(by_code["D004"]["倉位層級"], "注意股限半倉 0.5x")
        self.assertEqual(by_code["B002"]["融資警示"], "🔥融資過熱")
        self.assertIn("殖利率5.0%", by_code["C003"]["7日除權息預告"])

        # 驗證 HTML 報表內嵌資料健康度警示橫幅
        with tempfile.TemporaryDirectory() as tmp:
            html_doc, _ = render_short_term_html_report(
                final_picks=sel["final_picks"],
                overnight={"tx": {"contract": "202701", "day": None, "night": None}, "sox": None, "tsm": None, "vix": None},
                gate={
                    "latest_0050_date": "2027-01-04",
                    "watch_only": False,
                    "gate_color": "#dc2626",
                    "gate_title": "🟢 滿倉",
                    "gate_note": "測試",
                },
                source_0050="Test",
                latest_twse_date="2027-01-04",
                kronos_status="Test",
                night_shift_label="夜盤持平",
                skipped_foreign_dump=1,
                skipped_daytrade=1,
                skipped_lendfee=1,
                skipped_corr=1,
                today_date_str="2027-01-05",
                run_ts="2027-01-05 07:45",
                out_path=Path(tmp),
                health_issues=[DataIssue(source="etf_tracker.py", severity="error", message="盤前子步驟失敗")],
            )
            self.assertIn("etf_tracker.py", html_doc)
            self.assertIn("A001", html_doc)


if __name__ == "__main__":
    unittest.main()
