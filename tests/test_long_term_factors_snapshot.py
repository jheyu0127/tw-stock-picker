"""長線雙引擎 v4.5 核心因子、遲滯擇時、續抱緩衝與投組配置之決定性快照測試。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from core.health import DataIssue
from core.long_term_factors import (
    build_portfolio_table,
    build_rebalance_action_plan,
    compute_satellite_metrics,
    evaluate_regime_from_data,
    score_and_rank_satellites,
    select_satellites_with_buffer,
    step_hysteresis_scale,
)
from core.long_term_report import render_long_term_html_report


def _make_ohlcv(closes: list[float], daily_vol: float = 2_000_000.0, start: str = "2026-06-01") -> pd.DataFrame:
    idx = pd.bdate_range(start=start, periods=len(closes))
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": arr * 0.995,
            "High": arr * 1.015,
            "Low": arr * 0.985,
            "Close": arr,
            "Volume": np.full(len(closes), daily_vol, dtype=float),
        },
        index=idx,
    )


class TestLongTermFactorsSnapshot(unittest.TestCase):
    def test_hysteresis_deadband_prevents_whipsaw(self) -> None:
        # 滿倉（1.0）下，0050 微幅跌破 MA60 僅 -1.0%（仍在 -1.5% 遲滯帶內）應維持 1.0
        self.assertEqual(step_hysteresis_scale(99.0, 100.0, 100.0, 95.0, prev_s=1.0, switch_hyst_pct=0.015), 1.0)
        # 跌破 MA60 -2.0% 但仍高於 MA120 -> 降至 0.5
        self.assertEqual(step_hysteresis_scale(98.0, 100.0, 100.0, 95.0, prev_s=1.0, switch_hyst_pct=0.015), 0.5)
        # 半倉（0.5）下，微幅站上 MA60 僅 +1.0%（未達 +1.5% 升倉門檻）應維持 0.5
        self.assertEqual(step_hysteresis_scale(101.0, 99.0, 100.0, 95.0, prev_s=0.5, switch_hyst_pct=0.015), 0.5)
        # 有效站上 MA60 +2.0% -> 升回 1.0
        self.assertEqual(step_hysteresis_scale(102.0, 99.0, 100.0, 95.0, prev_s=0.5, switch_hyst_pct=0.015), 1.0)
        # 雙破 MA120 與 MA20 逾 -1.5% -> 降至 0.0 空手
        self.assertEqual(step_hysteresis_scale(90.0, 95.0, 100.0, 95.0, prev_s=0.5, switch_hyst_pct=0.015), 0.0)
        # 空手（0.0）下，站回 MA20 +2.0% 但仍在 MA60 下方 -> 回到 0.5
        self.assertEqual(step_hysteresis_scale(97.0, 95.0, 105.0, 100.0, prev_s=0.0, switch_hyst_pct=0.015), 0.5)

    def test_evaluate_regime_bull_and_bear_snapshots(self) -> None:
        bull_closes = list(np.linspace(150.0, 210.0, 150))
        bear_closes = list(np.linspace(220.0, 140.0, 150))
        market_info = {"latest_twse_date": "2026-12-25", "adv_count": 700, "dec_count": 300, "adv_ratio": 0.70}

        bull_regime = evaluate_regime_from_data(_make_ohlcv(bull_closes), "TestSource", market_info, {})
        bear_regime = evaluate_regime_from_data(_make_ohlcv(bear_closes), "TestSource", market_info, {})

        self.assertEqual(bull_regime["pos_scale"], 1.0)
        self.assertEqual(bull_regime["target_sat_n"], 4)
        self.assertIn("滿倉多頭", bull_regime["switch_title"])

        self.assertEqual(bear_regime["pos_scale"], 0.0)
        self.assertEqual(bear_regime["target_sat_n"], 0)
        self.assertIn("空手避險", bear_regime["switch_title"])

    def test_skip5_momentum_r2_ranking_buffer_and_correlation_snapshot(self) -> None:
        # 建立 5 檔固定假價格序列（140 交易日）
        n = 140
        t = np.arange(n, dtype=float)
        # 1001: 穩定線性多頭（高 Skip-5 動能、高 R²、高營收）
        c_1001 = 100.0 * np.exp(0.0022 * t)
        # 1002: 與 1001 幾乎完全正相關（相關係數 > 0.99），應被相關性上限 0.75 剔除
        c_1002 = 120.0 * np.exp(0.0021 * t) + 0.02 * np.sin(t)
        # 1003: 不同波動節奏的穩健上漲股（低相關），且屬於上期舊持股（測試 Rank Buffer 續抱）
        c_1003 = 80.0 * np.exp(0.0014 * t + 0.025 * np.sin(t / 3.0))
        # 1004: 另一檔獨立節奏上漲股（高營收）
        c_1004 = 90.0 * np.exp(0.0018 * t + 0.03 * np.cos(t / 2.0))
        # 1005: 處置股，應被第二階段過濾剔除
        c_1005 = 110.0 * np.exp(0.0025 * t)

        ohlcv_map = {
            "1001.TW": _make_ohlcv(list(c_1001)),
            "1002.TW": _make_ohlcv(list(c_1002)),
            "1003.TW": _make_ohlcv(list(c_1003)),
            "1004.TW": _make_ohlcv(list(c_1004)),
            "1005.TW": _make_ohlcv(list(c_1005)),
        }
        # 驗證單檔 Skip-5 指標
        m_1001, _ = compute_satellite_metrics("1001", ohlcv_map["1001.TW"], 2e8, skip_recent_days=5)
        assert m_1001 is not None
        self.assertGreater(m_1001["TrendR2_60"], 0.98)
        self.assertGreater(m_1001["Mom60"], 0.12)
        self.assertTrue(m_1001["AboveMA20"] and m_1001["AboveMA60"])

        shortlist = pd.DataFrame(
            [
                {"Code": "1001", "Name": "穩健一", "Market": "上市", "Suffix": ".TW", "Close": float(c_1001[-1]), "TradeValue": 3e8, "MarketCapBillion": 500.0, "RevYoY": 40.0, "CumYoY": 35.0, "RevSustained": 38.0, "TrustNet": 500000.0, "TrustNet5D": 1500000.0, "ForeignNet5D": 2000000.0, "TrustBuyDays5D": 4, "IsNotice": False, "IsPunish": False},
                {"Code": "1002", "Name": "高相關二", "Market": "上市", "Suffix": ".TW", "Close": float(c_1002[-1]), "TradeValue": 3e8, "MarketCapBillion": 480.0, "RevYoY": 39.0, "CumYoY": 34.0, "RevSustained": 37.0, "TrustNet": 400000.0, "TrustNet5D": 1200000.0, "ForeignNet5D": 1000000.0, "TrustBuyDays5D": 3, "IsNotice": False, "IsPunish": False},
                {"Code": "1003", "Name": "緩衝舊股三", "Market": "上市", "Suffix": ".TW", "Close": float(c_1003[-1]), "TradeValue": 3e8, "MarketCapBillion": 420.0, "RevYoY": 15.0, "CumYoY": 12.0, "RevSustained": 13.8, "TrustNet": 100000.0, "TrustNet5D": 500000.0, "ForeignNet5D": 300000.0, "TrustBuyDays5D": 2, "IsNotice": False, "IsPunish": False},
                {"Code": "1004", "Name": "獨立成長四", "Market": "上櫃", "Suffix": ".TWO", "Close": float(c_1004[-1]), "TradeValue": 3e8, "MarketCapBillion": 400.0, "RevYoY": 60.0, "CumYoY": 55.0, "RevSustained": 58.0, "TrustNet": 200000.0, "TrustNet5D": 800000.0, "ForeignNet5D": 500000.0, "TrustBuyDays5D": 3, "IsNotice": True, "IsPunish": False},
                {"Code": "1005", "Name": "處置股五", "Market": "上市", "Suffix": ".TW", "Close": float(c_1005[-1]), "TradeValue": 3e8, "MarketCapBillion": 450.0, "RevYoY": 80.0, "CumYoY": 70.0, "RevSustained": 76.0, "TrustNet": 0.0, "TrustNet5D": 0.0, "ForeignNet5D": 0.0, "TrustBuyDays5D": 0, "IsNotice": False, "IsPunish": True},
            ]
        )
        # 補上 1004.TWO 的鍵名對齊
        ohlcv_map["1004.TWO"] = ohlcv_map.pop("1004.TW")
        ticker_map = {str(r["Code"]): f"{r['Code']}{r['Suffix']}" for _, r in shortlist.iterrows()}

        ranked, returns_map, excluded_punish = score_and_rank_satellites(
            shortlist,
            ohlcv_map,
            ticker_map,
            chip_days_count=5,
            skip_recent_days=5,
        )
        self.assertEqual(excluded_punish, 1)
        self.assertNotIn("1005", set(ranked["Code"]))

        # 加上模擬 FinMind 體檢欄位（全數獲利正數）
        ranked["EPSLatest"] = 3.5
        ranked["OpMarginPct"] = 18.0
        ranked["CFO_TTM_B"] = 12.0
        ranked["MarginChg10DPct"] = 5.0
        ranked["MarginUsagePct"] = 15.0

        sat_picks, sel_stats = select_satellites_with_buffer(
            ranked,
            returns_map,
            watch_target_n=2,
            watch_only=False,
            prev_sat_codes={"1003"},
            rank_buffer_hold_n=10,
            max_pair_corr=0.75,
        )
        # 1003 應以 Top-10 續抱緩衝優先入選，且第二名在相關性去重後為高分獨立股
        picked_codes = list(sat_picks["Code"])
        self.assertEqual(len(picked_codes), 2)
        self.assertEqual(picked_codes[0], "1003")
        self.assertEqual(sat_picks.loc[0, "HoldStatus"], "續抱(前10緩衝)")
        self.assertEqual(sel_stats["kept_by_buffer"], 1)

        # 驗證投組表、再平衡計畫（含 20% 災難底線）與 HTML 警示渲染
        bull_closes = list(np.linspace(150.0, 210.0, 150))
        market_info = {
            "all_stocks": shortlist,
            "twse_raw_quotes": pd.DataFrame(),
            "latest_twse_date": "2026-12-25",
            "chip_days_count": 5,
            "tpex_status": "正常",
            "adv_count": 700,
            "dec_count": 300,
            "adv_ratio": 0.70,
        }
        regime = evaluate_regime_from_data(_make_ohlcv(bull_closes), "Test", market_info, {})
        display_df, stats = build_portfolio_table(regime, sat_picks)
        self.assertIn("0050", set(display_df["代號"]))
        self.assertIn("TWD", set(display_df["代號"]))
        self.assertGreater(stats["total_invested"], 50000)

        # 模擬一筆已跌破 20% 災難底線的持股
        real_holdings = pd.DataFrame(
            [
                {"代號": "1003", "市場": "上市", "名稱": "緩衝舊股三", "類型": "衛星", "股數": 50, "買進均價": float(c_1003[-1]) * 1.40},
            ]
        )
        rebal = build_rebalance_action_plan(real_holdings, display_df, market_info, regime)
        by_code = {r["代號"]: r for r in rebal["rows"]}
        self.assertIn("破底清倉", by_code["1003"]["建議操作"])

        html_doc = render_long_term_html_report(
            display_df,
            regime,
            market_info,
            "測試備註",
            stats,
            rebalance_plan=rebal,
            health_issues=[DataIssue(source="TDCC 集保大戶", severity="warning", message="連線失敗", impact="大戶欄位缺漏")],
        )
        self.assertIn("v4.5", html_doc)
        self.assertIn("TDCC 集保大戶", html_doc)
        self.assertIn("破底清倉", html_doc)


if __name__ == "__main__":
    unittest.main()
