"""臺灣證券交易所（TWSE）官方開休市日期表與交易日計算工具。

用途：
  確保短線「滿 7 個交易日時間停損日」與「已持有交易日數」完全排除週末與台灣證交所休市日。

資料來源與涵蓋範圍（三層防護）：
  1. 內建靜態表：2026（115 年，243 交易日）、2027（116 年，242 交易日），
     已於 2027-01-02 逐筆比對 TWSE 官方 API
     https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?response=json&date=YYYY0101
  2. 超出靜態表的年份：自動向 TWSE 官方 API 下載當年度休市表，並寫入 tw_holidays_cache.json 快取。
  3. 官方尚未公告或連線失敗：
       - 預設：發出警告並退化為「僅排除週末」模式（交易日計算可能偏差）。
       - 設定環境變數 TW_CALENDAR_STRICT=1（GitHub Actions 預設開啟）：直接拋出
         CalendarOutOfRangeError，讓排程失敗並觸發告警信，絕不默默算錯停損日。

CLI：
  python tw_calendar.py --check            # exit 0 全部涵蓋｜1 十二月時明年尚未公告｜2 今年未涵蓋
  python tw_calendar.py --fetch 2028       # 從 TWSE 下載指定年份，輸出可貼入靜態表的程式碼
  python tw_calendar.py --is-trading-day 2027-01-04   # 輸出 true / false
"""

from __future__ import annotations

import argparse
import datetime
import functools
import json
import os
import sys
import warnings
from pathlib import Path

TWSE_HOLIDAY_API = "https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?response=json&date={year}0101"
CACHE_FILE = Path(__file__).resolve().parent / "tw_holidays_cache.json"

# 臺灣證券交易所（TWSE）全年「非週末」休市日期（YYYY-MM-DD）
_STATIC_HOLIDAYS: dict[int, frozenset[str]] = {
    # 2026 年（民國 115 年，官方全年 243 交易日）
    2026: frozenset({
        "2026-01-01",  # 開國紀念日
        "2026-02-12", "2026-02-13",  # 春節前僅辦理結算交割（無市場交易）
        "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",  # 農曆春節連假
        "2026-02-27",  # 和平紀念日補假
        "2026-04-03", "2026-04-06",  # 兒童節及清明節連假
        "2026-05-01",  # 勞動節
        "2026-06-19",  # 端午節
        "2026-09-25",  # 中秋節
        "2026-09-28",  # 教師節
        "2026-10-09",  # 國慶日補假
        "2026-10-26",  # 台灣光復節補假
        "2026-12-25",  # 行憲紀念日
    }),
    # 2027 年（民國 116 年，官方全年 242 交易日）
    # 開始交易：01-04（國曆新年）、02-11（春節後開紅盤）；封關日：02-01
    2027: frozenset({
        "2027-01-01",  # 開國紀念日（週五）
        "2027-02-02", "2027-02-03",  # 春節前僅辦理結算交割（無市場交易）
        "2027-02-04", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",  # 農曆除夕及春節（含 2/9、2/10 補假）
        "2027-03-01",  # 和平紀念日補假（2/28 逢週日）
        "2027-04-05",  # 民族掃墓節
        "2027-04-06",  # 兒童節補假（4/4 逢週日）
        "2027-04-30",  # 勞動節補假（5/1 逢週六）
        "2027-06-09",  # 端午節
        "2027-09-15",  # 中秋節
        "2027-09-28",  # 孔子誕辰紀念日／教師節
        "2027-10-11",  # 國慶日補假（10/10 逢週日）
        "2027-10-25",  # 臺灣光復暨金門古寧頭大捷紀念日
        "2027-12-24",  # 行憲紀念日補假（12/25 逢週六）
        "2027-12-31",  # 117 年開國紀念日補假（2028/1/1 逢週六）
    }),
}

# 官方公告全年交易日數（供單元測試與 --check 交叉驗證靜態表正確性）
EXPECTED_TRADING_DAYS: dict[int, int] = {2026: 243, 2027: 242}

# 向下相容：舊程式碼若直接引用此集合仍可運作
TW_MARKET_HOLIDAYS: set[str] = set().union(*_STATIC_HOLIDAYS.values())

STATIC_YEARS: frozenset[int] = frozenset(_STATIC_HOLIDAYS)


class CalendarOutOfRangeError(RuntimeError):
    """指定年份不在已知休市表內，且無法自 TWSE 官方取得（嚴格模式下拋出）"""


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def parse_twse_holiday_payload(payload: dict, year: int) -> frozenset[str] | None:
    """解析 TWSE holidaySchedule JSON，回傳該年「非週末」休市日；資料不符或尚未公告時回傳 None。

    規則：名稱含「開始交易」或「最後交易」者為正常交易日，其餘（含「僅辦理結算交割」）皆為休市日。
    TWSE 參數錯誤時會回傳「今年」資料，因此必須核對 queryYear 與日期年份。
    """
    if not isinstance(payload, dict) or payload.get("stat") != "ok":
        return None
    try:
        if int(payload.get("queryYear", 0)) != year:
            return None
    except (TypeError, ValueError):
        return None
    rows = payload.get("data") or []
    if not rows:
        return None

    holidays: set[str] = set()
    for row in rows:
        if not row or len(row) < 2:
            continue
        date_str, name = str(row[0]).strip(), str(row[1])
        try:
            dt = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        if dt.year != year:
            continue
        if "開始交易" in name or "最後交易" in name:
            continue
        if dt.weekday() < 5:
            holidays.add(date_str)
    return frozenset(holidays)


def fetch_twse_holidays(year: int, timeout: float = 10.0) -> frozenset[str] | None:
    """從 TWSE 官方 API 下載指定年份休市表；失敗或尚未公告時回傳 None"""
    try:
        import requests

        resp = requests.get(
            TWSE_HOLIDAY_API.format(year=year),
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (tw-stock-picker calendar)"},
        )
        resp.raise_for_status()
        return parse_twse_holiday_payload(resp.json(), year)
    except Exception as e:  # noqa: BLE001 - 網路或解析錯誤一律降級
        print(f"提示：無法自 TWSE 取得 {year} 年休市表（{e}）", file=sys.stderr)
        return None


def _load_cache() -> dict[str, list[str]]:
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"提示：休市表快取讀取失敗（{exc}），將改以官方 API 重新抓取", file=sys.stderr)
        return {}


def _save_cache(year: int, holidays: frozenset[str]) -> None:
    try:
        data = _load_cache()
        data[str(year)] = sorted(holidays)
        CACHE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"提示：休市表快取寫入失敗（{exc}）", file=sys.stderr)


@functools.cache
def _resolve_year(year: int) -> tuple[frozenset[str], bool]:
    """回傳 (休市日集合, 是否為可信官方資料)"""
    if year in _STATIC_HOLIDAYS:
        return _STATIC_HOLIDAYS[year], True

    cached = _load_cache().get(str(year))
    if cached:
        return frozenset(cached), True

    if not _env_flag("TW_CALENDAR_OFFLINE"):
        fetched = fetch_twse_holidays(year)
        if fetched:
            _save_cache(year, fetched)
            return fetched, True

    return frozenset(), False


def is_year_covered(year: int) -> bool:
    """該年度是否已有官方休市表（靜態表、快取或即時下載成功）"""
    return _resolve_year(year)[1]


def holidays_for_year(year: int) -> frozenset[str]:
    """取得指定年份非週末休市日；未涵蓋時依嚴格模式拋錯或警告後退化為僅排除週末"""
    holidays, trusted = _resolve_year(year)
    if not trusted:
        msg = (
            f"tw_calendar：{year} 年休市表尚未建檔且無法自 TWSE 取得，"
            "交易日將僅排除週末（停損日與持有天數可能偏差）。"
            f"請執行 `python tw_calendar.py --fetch {year}` 更新靜態表。"
        )
        if _env_flag("TW_CALENDAR_STRICT"):
            raise CalendarOutOfRangeError(msg)
        _warn_once(year, msg)
    return holidays


@functools.cache
def _warn_once(year: int, msg: str) -> None:
    warnings.warn(msg, RuntimeWarning, stacklevel=3)
    print(f"⚠️ {msg}", file=sys.stderr)


def is_tw_trading_day(dt: datetime.date) -> bool:
    """判斷指定日期是否為台股正常開市交易日"""
    if isinstance(dt, datetime.datetime):
        dt = dt.date()
    if dt.weekday() >= 5:
        return False
    return dt.strftime("%Y-%m-%d") not in holidays_for_year(dt.year)


def add_tw_trading_days(start_date: datetime.date, n_days: int) -> str:
    """從起始日往後（或往前，當 n_days < 0）推算 n 個台股真實交易日（自動略過週末與國定休市日）"""
    if isinstance(start_date, datetime.datetime):
        start_date = start_date.date()
    cur = start_date
    if n_days == 0:
        return cur.strftime("%Y-%m-%d")
    step = 1 if n_days > 0 else -1
    target = abs(int(n_days))
    moved = 0
    while moved < target:
        cur += datetime.timedelta(days=step)
        if is_tw_trading_day(cur):
            moved += 1
    return cur.strftime("%Y-%m-%d")


def count_tw_trading_days(entry_date: datetime.date, current_date: datetime.date) -> int:
    """計算從進場日（含當日）至指定日期（含當日）累計經歷幾個台股交易日"""
    if isinstance(entry_date, datetime.datetime):
        entry_date = entry_date.date()
    if isinstance(current_date, datetime.datetime):
        current_date = current_date.date()
    if current_date < entry_date:
        return 0
    cur = entry_date
    count = 0
    while cur <= current_date:
        if is_tw_trading_day(cur):
            count += 1
        cur += datetime.timedelta(days=1)
    return count


def list_trading_days(year: int) -> list[datetime.date]:
    """列出指定西元年全年度所有台股開市交易日（依日期遞增）"""
    start = datetime.date(year, 1, 1)
    end = datetime.date(year, 12, 31)
    days: list[datetime.date] = []
    cur = start
    while cur <= end:
        if is_tw_trading_day(cur):
            days.append(cur)
        cur += datetime.timedelta(days=1)
    return days


def export_trading_days_files(year: int, out_dir: Path | None = None) -> tuple[Path, Path]:
    """輸出指定年份完整交易日曆 CSV 與 JSON（含交易日序號、星期、月內序、是否月換股日/月初/月底）"""
    import csv

    target_dir = out_dir or Path(__file__).resolve().parent
    days = list_trading_days(year)
    holidays = sorted(holidays_for_year(year))
    weekday_zh = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"]

    by_month: dict[int, list[datetime.date]] = {}
    for d in days:
        by_month.setdefault(d.month, []).append(d)

    # 每月 15 日起第一個交易日為長線月頻標準換股日（月營收 10 日公告後）
    rebal_dates: set[datetime.date] = set()
    for m_days in by_month.values():
        after_15 = [d for d in m_days if d.day >= 15]
        if after_15:
            rebal_dates.add(after_15[0])

    rows: list[dict] = []
    for idx, d in enumerate(days, start=1):
        m_list = by_month[d.month]
        m_pos = m_list.index(d) + 1
        rows.append({
            "trading_day_no": idx,
            "date": d.strftime("%Y-%m-%d"),
            "weekday": weekday_zh[d.weekday()],
            "month": d.month,
            "quarter": (d.month - 1) // 3 + 1,
            "month_td_index": m_pos,
            "is_month_first": m_pos == 1,
            "is_month_last": m_pos == len(m_list),
            "is_monthly_rebalance_day": d in rebal_dates,
        })

    csv_path = target_dir / f"tw_trading_days_{year}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = target_dir / f"tw_trading_days_{year}.json"
    payload = {
        "year": year,
        "roc_year": year - 1911,
        "total_trading_days": len(days),
        "first_trading_day": days[0].strftime("%Y-%m-%d") if days else "",
        "last_trading_day": days[-1].strftime("%Y-%m-%d") if days else "",
        "non_weekend_holidays": holidays,
        "monthly_rebalance_days": sorted(d.strftime("%Y-%m-%d") for d in rebal_dates),
        "trading_days": [d.strftime("%Y-%m-%d") for d in days],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path


def trading_days_in_year(year: int) -> int:
    """計算指定年份全年交易日數"""
    return count_tw_trading_days(datetime.date(year, 1, 1), datetime.date(year, 12, 31))


def today_tw() -> datetime.date:
    return (datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=8)).date()


def _cli_check(today: datetime.date) -> int:
    """exit 0：全部涵蓋｜exit 1：12 月時明年尚未涵蓋（預警）｜exit 2：今年未涵蓋或交易日數與官方不符"""
    code = 0
    years = [today.year] + ([today.year + 1] if today.month == 12 else [])
    for y in years:
        if is_year_covered(y):
            src = "內建靜態表" if y in STATIC_YEARS else "TWSE 官方（快取／即時）"
            print(f"✅ {y} 年休市表已涵蓋（{src}，全年 {trading_days_in_year(y)} 交易日）")
        else:
            level = 2 if y == today.year else 1
            code = max(code, level)
            print(f"❌ {y} 年休市表尚未涵蓋，請執行：python tw_calendar.py --fetch {y}")
    for y, expected in EXPECTED_TRADING_DAYS.items():
        actual = trading_days_in_year(y)
        if actual != expected:
            code = 2
            print(f"❌ {y} 年交易日數 {actual} 與官方公告 {expected} 不符")
    return code


def _cli_fetch(year: int) -> int:
    holidays = fetch_twse_holidays(year)
    if not holidays:
        print(f"TWSE 尚未公告 {year} 年休市表或連線失敗。")
        return 2
    lines = ",\n".join(f'        "{d}"' for d in sorted(holidays))
    weekdays = sum(
        1
        for i in range((datetime.date(year, 12, 31) - datetime.date(year, 1, 1)).days + 1)
        if (datetime.date(year, 1, 1) + datetime.timedelta(days=i)).weekday() < 5
    )
    print(f"# {year} 年（民國 {year - 1911} 年），全年 {weekdays - len(holidays)} 交易日")
    print(f"    {year}: frozenset({{\n{lines},\n    }}),")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="台股交易日曆工具")
    parser.add_argument("--check", action="store_true", help="檢查今年（12 月起含明年）休市表是否已涵蓋")
    parser.add_argument("--fetch", type=int, metavar="YEAR", help="自 TWSE 下載指定西元年休市表")
    parser.add_argument("--is-trading-day", metavar="YYYY-MM-DD", help="輸出 true／false")
    parser.add_argument("--export-year", type=int, metavar="YEAR", help="匯出指定年份完整交易日清單（CSV 與 JSON）")
    parser.add_argument("--today", metavar="YYYY-MM-DD", help="覆寫 --check 使用的日期（測試用）")
    args = parser.parse_args(argv)

    if args.fetch:
        return _cli_fetch(args.fetch)
    if args.export_year:
        csv_p, json_p = export_trading_days_files(args.export_year)
        print(f"✅ 已匯出 {args.export_year} 年完整交易日曆：{csv_p.name}、{json_p.name}（共 {trading_days_in_year(args.export_year)} 交易日）")
        return 0
    if args.is_trading_day:
        d = datetime.datetime.strptime(args.is_trading_day, "%Y-%m-%d").date()
        print("true" if is_tw_trading_day(d) else "false")
        return 0
    today = datetime.datetime.strptime(args.today, "%Y-%m-%d").date() if args.today else today_tw()
    return _cli_check(today)


if __name__ == "__main__":
    sys.exit(main())
