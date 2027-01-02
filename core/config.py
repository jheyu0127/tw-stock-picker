"""共用設定、環境變數載入、台股檔位計算與民國日期轉換工具。"""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "backtest_cache"
TW_TZ = datetime.timezone(datetime.timedelta(hours=8))

DEFAULT_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def load_dotenv_file(env_path: Path | None = None) -> None:
    """輕量載入專案根目錄 .env 檔案（不覆蓋已存在之系統環境變數）。"""
    target = env_path or (BASE_DIR / ".env")
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def now_tw() -> datetime.datetime:
    """回傳目前台北時間（UTC+8）。"""
    return datetime.datetime.now(TW_TZ)


def get_tw_tick_size(price: float, is_etf: bool = False) -> float:
    """回傳台灣證券交易所標準升降單位（Tick Size；支援 ETF 專屬檔位）。"""
    if is_etf:
        return 0.01 if price < 50.0 else 0.05
    if price < 10.0:
        return 0.01
    if price < 50.0:
        return 0.05
    if price < 100.0:
        return 0.1
    if price < 500.0:
        return 0.5
    if price < 1000.0:
        return 1.0
    return 5.0


def round_tw_tick(price: float, is_etf: bool = False) -> float:
    """將價格四捨五入至最接近之台股合法跳動檔位。"""
    if price != price or price <= 0.0:  # NaN or non-positive
        return 0.0
    if price <= 0.01:
        return 0.01
    tick = get_tw_tick_size(price, is_etf=is_etf)
    rounded = round(price / tick) * tick
    decimals = 2 if tick < 0.1 else (1 if tick < 1.0 else 0)
    return round(float(rounded), decimals)


def format_tw_price(price: float, is_etf: bool = False) -> str:
    """依台股升降單位格式化股價字串。"""
    p = round_tw_tick(price, is_etf=is_etf)
    if not is_etf and p >= 500.0:
        return f"{int(round(p))}"
    if not is_etf and p >= 50.0:
        return f"{p:.1f}"
    return f"{p:.2f}"


def roc_to_iso(raw: str) -> str:
    """將民國 6/7 碼日期（如 '1160104' 或 '116/01/04'）轉為 'YYYY-MM-DD'；失敗回傳空字串。"""
    s = re.sub(r"\D", "", str(raw or "").strip())
    if len(s) not in (6, 7):
        return ""
    try:
        y = int(s[:-4]) + 1911
        m = int(s[-4:-2])
        d = int(s[-2:])
        return datetime.date(y, m, d).strftime("%Y-%m-%d")
    except ValueError:
        return ""
