"""2026–2027 台灣證交所交易日曆單元測試（tests/test_tw_calendar.py）。"""
from __future__ import annotations

import datetime
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tw_calendar as twcal


class TestTwCalendar(unittest.TestCase):
    def test_expected_annual_trading_days_2026_and_2027(self) -> None:
        self.assertEqual(twcal.trading_days_in_year(2026), 243)
        self.assertEqual(twcal.trading_days_in_year(2027), 242)

    def test_2027_key_holidays_and_open_days(self) -> None:
        # 2027 元旦休市，1/4 開紅盤
        self.assertFalse(twcal.is_tw_trading_day(datetime.date(2027, 1, 1)))
        self.assertTrue(twcal.is_tw_trading_day(datetime.date(2027, 1, 4)))
        # 2027 春節封關 2/1，2/2~2/10 休市（含交割日與連假），2/11 開紅盤
        self.assertTrue(twcal.is_tw_trading_day(datetime.date(2027, 2, 1)))
        for day in range(2, 11):
            self.assertFalse(twcal.is_tw_trading_day(datetime.date(2027, 2, day)))
        self.assertTrue(twcal.is_tw_trading_day(datetime.date(2027, 2, 11)))
        # 2027 最後一個交易日 12/30，12/31 為 117 年元旦補假休市
        self.assertTrue(twcal.is_tw_trading_day(datetime.date(2027, 12, 30)))
        self.assertFalse(twcal.is_tw_trading_day(datetime.date(2027, 12, 31)))

    def test_add_and_count_trading_days_across_lunar_new_year_2027(self) -> None:
        # 從 2027-02-01 往後推 1 個交易日必為 2027-02-11
        self.assertEqual(twcal.add_tw_trading_days(datetime.date(2027, 2, 1), 1), "2027-02-11")
        # 往回推 1 個交易日必回 2027-02-01
        self.assertEqual(twcal.add_tw_trading_days(datetime.date(2027, 2, 11), -1), "2027-02-01")
        # 2027-02-01 到 2027-02-11（含首尾）共 2 個交易日
        self.assertEqual(
            twcal.count_tw_trading_days(datetime.date(2027, 2, 1), datetime.date(2027, 2, 11)),
            2,
        )

    def test_list_and_export_2027(self) -> None:
        days = twcal.list_trading_days(2027)
        self.assertEqual(len(days), 242)
        self.assertEqual(days[0], datetime.date(2027, 1, 4))
        self.assertEqual(days[-1], datetime.date(2027, 12, 30))

        with tempfile.TemporaryDirectory() as tmp:
            csv_p, json_p = twcal.export_trading_days_files(2027, Path(tmp))
            self.assertTrue(csv_p.exists())
            self.assertTrue(json_p.exists())
            lines = csv_p.read_text(encoding="utf-8-sig").splitlines()
            self.assertEqual(len(lines), 243)  # header + 242 trading days

    def test_strict_mode_raises_for_unknown_year(self) -> None:
        twcal._resolve_year.cache_clear()
        with mock.patch.dict(os.environ, {"TW_CALENDAR_OFFLINE": "1", "TW_CALENDAR_STRICT": "1"}):
            with self.assertRaises(twcal.CalendarOutOfRangeError):
                twcal.holidays_for_year(2099)
        twcal._resolve_year.cache_clear()


if __name__ == "__main__":
    unittest.main()
