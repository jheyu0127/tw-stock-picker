"""自動彙整 GitHub 內的長短線持股、清倉紀錄與歷次發送 CSV，
更新 docs/synced_data.json、docs/synced_data.js 與單檔手機版 docs/tw-stock-picker-mobile.html。
"""
from __future__ import annotations

import base64
import csv
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
TW_TZ = timezone(timedelta(hours=8))


def parse_num(val, fallback: float = 0.0) -> float:
    if val is None:
        return fallback
    cleaned = re.sub(r"[,%元張\s]", "", str(val)).strip()
    try:
        return float(cleaned)
    except ValueError:
        return fallback


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build() -> None:
    records: list[dict] = []
    watchlist_map: dict[str, dict] = {}

    def add_watch(code: str, name: str, market: str, price: float, date: str, strategy: str, signal: str, note: str) -> None:
        code = (code or "").strip()
        if not code or code in ("TWD", "CASH"):
            return
        name = (name or code).strip()
        if code not in watchlist_map:
            watchlist_map[code] = {
                "code": code,
                "name": name,
                "market": market,
                "price": price,
                "latestDate": date,
                "firstDate": date,
                "strategies": [],
                "dates": [],
                "signals": [],
                "note": note,
            }
        item = watchlist_map[code]
        if strategy not in item["strategies"]:
            item["strategies"].append(strategy)
        if date and date not in item["dates"]:
            item["dates"].append(date)
        if signal and signal not in item["signals"]:
            item["signals"].append(signal)
        if date and date >= item["latestDate"]:
            item["latestDate"] = date
            if price > 0:
                item["price"] = price
            if note:
                item["note"] = note
        if date and (not item["firstDate"] or date < item["firstDate"]):
            item["firstDate"] = date

    # 1. 長線持股
    for row in read_csv_rows(ROOT / "long_term_holdings.csv"):
        code = (row.get("代號") or "").strip()
        if not code:
            continue
        shares = int(parse_num(row.get("股數")))
        price = parse_num(row.get("買進均價"))
        date = (row.get("進場日") or "").strip()
        name = (row.get("名稱") or code).strip()
        note = (row.get("備註") or "").strip()
        unit = "lot" if shares >= 1000 and shares % 1000 == 0 else "share"
        qty = shares // 1000 if unit == "lot" else shares
        records.append({
            "id": f"gh-long-hold-{code}-{date}",
            "source": "github",
            "strategy": "long",
            "code": code,
            "name": name,
            "action": "buy",
            "unit": unit,
            "qty": qty,
            "shares": shares,
            "price": price,
            "date": date,
            "reasons": ["long_term"],
            "confidence": 4,
            "meta": f"長線持股｜{note}" if note else "長線持股",
            "createdAt": 1,
        })

    # 2. 短線持股
    for row in read_csv_rows(ROOT / "short_term_holdings.csv"):
        code = (row.get("代號") or "").strip()
        if not code:
            continue
        shares = int(parse_num(row.get("股數")))
        price = parse_num(row.get("買進均價"))
        date = (row.get("進場日") or "").strip()
        name = (row.get("名稱") or code).strip()
        tp = parse_num(row.get("停利點"))
        sl = parse_num(row.get("收盤硬停損"))
        time_stop = (row.get("時間停損日") or "").strip()
        note = (row.get("備註") or "").strip()
        unit = "lot" if shares >= 1000 and shares % 1000 == 0 else "share"
        qty = shares // 1000 if unit == "lot" else shares
        parts = []
        if tp > 0:
            parts.append(f"停利 {tp:g}")
        if sl > 0:
            parts.append(f"停損 {sl:g}")
        if time_stop:
            parts.append(f"時損 {time_stop}")
        if note:
            parts.append(note)
        records.append({
            "id": f"gh-short-hold-{code}-{date}",
            "source": "github",
            "strategy": "short",
            "code": code,
            "name": name,
            "action": "buy",
            "unit": unit,
            "qty": qty,
            "shares": shares,
            "price": price,
            "date": date,
            "reasons": ["short_term", "tech_bull"],
            "confidence": 4,
            "meta": "｜".join(parts),
            "createdAt": 2,
        })

    # 3. 短線已清倉紀錄
    for row in read_csv_rows(ROOT / "short_term_trades_log.csv"):
        code = (row.get("代號") or "").strip()
        if not code:
            continue
        shares = int(parse_num(row.get("股數")))
        buy_price = parse_num(row.get("買進均價"))
        sell_price = parse_num(row.get("賣出均價"))
        entry_date = (row.get("進場日") or "").strip()
        exit_date = (row.get("出場日") or "").strip()
        name = (row.get("名稱") or code).strip()
        pnl = parse_num(row.get("已實現淨損益(元)"))
        ret_pct = parse_num(row.get("淨報酬率(%)"))
        days = (row.get("持有交易日") or "").strip()
        unit = "lot" if shares >= 1000 and shares % 1000 == 0 else "share"
        qty = shares // 1000 if unit == "lot" else shares
        sign = "+" if pnl >= 0 else ""
        records.append({
            "id": f"gh-short-sell-{code}-{exit_date}",
            "source": "github",
            "strategy": "short",
            "code": code,
            "name": name,
            "action": "sell",
            "unit": unit,
            "qty": qty,
            "shares": shares,
            "price": sell_price,
            "date": exit_date,
            "reasons": ["short_term"],
            "confidence": 3,
            "pnl": pnl,
            "retPct": ret_pct,
            "meta": f"進場 {entry_date} @{buy_price:g} → 出場 @{sell_price:g}（持有 {days} 日｜淨損益 {sign}{pnl:g} 元 / {sign}{ret_pct:g}%）",
            "createdAt": 3,
        })

    # 3b. 長線已清倉紀錄 (long_term_trades_log.csv)
    for row in read_csv_rows(ROOT / "long_term_trades_log.csv"):
        code = (row.get("代號") or "").strip()
        if not code:
            continue
        shares = int(parse_num(row.get("股數")))
        buy_price = parse_num(row.get("買進均價"))
        sell_price = parse_num(row.get("賣出均價"))
        entry_date = (row.get("進場日") or "").strip()
        exit_date = (row.get("出場日") or "").strip()
        name = (row.get("名稱") or code).strip()
        div = parse_num(row.get("現金股利(元)"))
        pnl = parse_num(row.get("含息淨損益(元)"))
        ret_pct = parse_num(row.get("含息報酬率(%)"))
        days = (row.get("持有交易日") or "").strip()
        unit = "lot" if shares >= 1000 and shares % 1000 == 0 else "share"
        qty = shares // 1000 if unit == "lot" else shares
        sign = "+" if pnl >= 0 else ""
        div_part = f"｜含股利 {div:g} 元" if div > 0 else ""
        records.append({
            "id": f"gh-long-sell-{code}-{exit_date}",
            "source": "github",
            "strategy": "long",
            "code": code,
            "name": name,
            "action": "sell",
            "unit": unit,
            "qty": qty,
            "shares": shares,
            "price": sell_price,
            "date": exit_date,
            "reasons": ["long_term"],
            "confidence": 3,
            "pnl": pnl,
            "retPct": ret_pct,
            "meta": f"長線清倉：進場 {entry_date} @{buy_price:g} → 出場 @{sell_price:g}（持有 {days} 日{div_part}｜含息損益 {sign}{pnl:g} 元 / {sign}{ret_pct:g}%）",
            "createdAt": 3,
        })

    # 4. 長線歷次發送
    long_dir = ROOT / "history"
    if long_dir.exists():
        for csv_file in sorted(long_dir.glob("picks_*.csv")):
            m = re.search(r"\d{4}-\d{2}-\d{2}", csv_file.name)
            file_date = m.group(0) if m else ""
            for row in read_csv_rows(csv_file):
                code = (row.get("代號") or "").strip()
                if not code or code in ("TWD", "CASH"):
                    continue
                name = (row.get("名稱") or code).strip()
                market = (row.get("市場") or "").strip()
                price = parse_num(row.get("收盤價"))
                role = (row.get("部位角色") or "長線選股").strip()
                buy_zone = (row.get("建議買進區間") or "").strip()
                note = f"長線週報 ({file_date})" + (f"｜建議區間 {buy_zone}" if buy_zone and buy_zone != "—" else "")
                add_watch(code, name, market, price, file_date, "long", role, note)

    # 5. 短線歷次發送
    short_dir = ROOT / "history_short"
    if short_dir.exists():
        for csv_file in sorted(short_dir.glob("short_picks_*.csv")):
            m = re.search(r"\d{4}-\d{2}-\d{2}", csv_file.name)
            file_date = m.group(0) if m else ""
            for row in read_csv_rows(csv_file):
                code = (row.get("代號") or "").strip()
                if not code or code in ("TWD", "CASH"):
                    continue
                name = (row.get("名稱") or code).strip()
                market = (row.get("市場") or "").strip()
                price = parse_num(row.get("前日收盤"))
                signal = (row.get("訊號類型") or "短線雷達").strip()
                buy_zone = (row.get("可買進區間") or "").strip()
                tp = (row.get("停利點") or "").strip()
                sl = (row.get("收盤硬停損(-7%)") or "").strip()
                note = f"{signal} ({file_date})"
                if buy_zone:
                    note += f"｜買區 {buy_zone}"
                if tp:
                    note += f"｜停利 {tp}"
                if sl:
                    note += f"｜停損 {sl}"
                add_watch(code, name, market, price, file_date, "short", signal, note)

    watchlist_records = []
    radar_stocks = []
    for w in sorted(watchlist_map.values(), key=lambda x: x["latestDate"], reverse=True):
        strat_key = "both" if len(w["strategies"]) >= 2 else w["strategies"][0]
        strat_label = "長短線共振" if strat_key == "both" else ("長線發送" if strat_key == "long" else "短線發送")
        dates_sorted = sorted(w["dates"], reverse=True)
        reasons = ["long_term", "short_term"] if strat_key == "both" else (["long_term"] if strat_key == "long" else ["short_term"])
        watchlist_records.append({
            "id": f"gh-watch-{w['code']}",
            "source": "github",
            "strategy": strat_key,
            "code": w["code"],
            "name": w["name"],
            "action": "watch",
            "unit": "lot",
            "qty": 0,
            "shares": 0,
            "price": w["price"],
            "date": w["latestDate"],
            "reasons": reasons,
            "confidence": 5 if strat_key == "both" else 3,
            "sentDates": dates_sorted,
            "meta": f"{strat_label}（共發送 {len(dates_sorted)} 次：{', '.join(dates_sorted)}）｜{w['note']}",
            "createdAt": 0,
        })
        radar_stocks.append({
            "code": w["code"],
            "name": w["name"],
            "sector": "radar",
            "strategy": strat_key,
            "price": w["price"],
            "latestDate": w["latestDate"],
            "sentCount": len(dates_sorted),
            "note": w["note"],
            "tags": ["radar", f"radar_{strat_key}"],
        })

    payload = {
        "syncedAt": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "repo": "jheyu0127/tw-stock-picker",
        "summary": {
            "importedTrades": len(records),
            "watchlistCount": len(watchlist_records),
        },
        "records": records + watchlist_records,
        "radarStocks": radar_stocks,
    }

    DOCS.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, ensure_ascii=False, indent=2)
    (DOCS / "synced_data.json").write_text(json_str, encoding="utf-8")
    (DOCS / "synced_data.js").write_text(f"window.SYNCED_GITHUB_DATA = {json_str};", encoding="utf-8")

    # 同步產生單檔手機離線版 docs/tw-stock-picker-mobile.html
    index_path = DOCS / "index.html"
    if index_path.exists():
        html = index_path.read_text(encoding="utf-8")
        css = (DOCS / "styles.css").read_text(encoding="utf-8")
        stocks = (DOCS / "stocks.js").read_text(encoding="utf-8")
        app = (DOCS / "app.js").read_text(encoding="utf-8")
        svg_b64 = base64.b64encode((DOCS / "icon.svg").read_bytes()).decode("ascii")
        svg_uri = f"data:image/svg+xml;base64,{svg_b64}"

        html = html.replace('<link rel="stylesheet" href="styles.css" />', f"<style>\n{css}\n</style>")
        html = html.replace('href="icon.svg"', f'href="{svg_uri}"')
        html = html.replace('src="icon.svg"', f'src="{svg_uri}"')
        html = html.replace('<link rel="manifest" href="manifest.json" />', "")
        html = html.replace('<script src="stocks.js"></script>', f"<script>\n{stocks}\n</script>")
        html = html.replace('<script src="synced_data.js"></script>', f"<script>\nwindow.SYNCED_GITHUB_DATA = {json_str};\n</script>")
        html = html.replace('<script src="app.js"></script>', f"<script>\n{app}\n</script>")
        (DOCS / "tw-stock-picker-mobile.html").write_text(html, encoding="utf-8")

    print(f"Updated docs/: {len(records)} trades, {len(watchlist_records)} watchlist stocks.")


if __name__ == "__main__":
    build()
