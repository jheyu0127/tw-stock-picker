"""台灣證券交易所（TWSE）2026～2027 官方開休市日期表與交易日計算工具。

用途：
  確保短線「滿 7 個交易日時間停損日」與「已持有交易日數」完全排除週末與台灣證交所休市日
  （包含 2026/12/25 行憲紀念日、2027 元旦、春節封關後交割日、228、清明、勞動、端午、中秋、
  教師節、國慶、台灣光復節與年底補假）。
"""

import datetime

# 臺灣證券交易所（TWSE）2026 與 2027 全年非週末休市日期（YYYY-MM-DD）
TW_MARKET_HOLIDAYS: set[str] = {
    # 2026 年（民國 115 年）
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
    # 2027 年（民國 116 年，依證交所官方公告全年 242 交易日）
    "2027-01-01",  # 開國紀念日
    "2027-02-02", "2027-02-03",  # 春節前僅辦理結算交割（無市場交易）
    "2027-02-04", "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10",  # 農曆春節連假
    "2027-03-01",  # 和平紀念日補假
    "2027-04-05",  # 清明節
    "2027-04-06",  # 兒童節補假
    "2027-04-30",  # 勞動節補假
    "2027-06-09",  # 端午節
    "2027-09-15",  # 中秋節
    "2027-09-28",  # 教師節
    "2027-10-11",  # 國慶日補假
    "2027-10-25",  # 台灣光復節
    "2027-12-24",  # 行憲紀念日補假
    "2027-12-31",  # 2028 開國紀念日補假
}


def is_tw_trading_day(dt: datetime.date) -> bool:
    """判斷指定日期是否為台股正常開市交易日"""
    if dt.weekday() >= 5:
        return False
    return dt.strftime("%Y-%m-%d") not in TW_MARKET_HOLIDAYS


def add_tw_trading_days(start_date: datetime.date, n_days: int) -> str:
    """從起始日往後推算 n 個台股真實交易日（自動略過週末與國定休市日）"""
    cur = start_date
    added = 0
    while added < n_days:
        cur += datetime.timedelta(days=1)
        if is_tw_trading_day(cur):
            added += 1
    return cur.strftime("%Y-%m-%d")


def count_tw_trading_days(entry_date: datetime.date, current_date: datetime.date) -> int:
    """計算從進場日（含當日）至指定日期（含當日）累計經歷幾個台股交易日"""
    if current_date < entry_date:
        return 0
    cur = entry_date
    count = 0
    while cur <= current_date:
        if is_tw_trading_day(cur):
            count += 1
        cur += datetime.timedelta(days=1)
    return count
