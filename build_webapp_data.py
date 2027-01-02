"""自動彙整 GitHub 內的長短線持股、清倉紀錄與歷次發送 CSV，
更新 docs/synced_data.json、docs/synced_data.js 與單檔手機版 docs/tw-stock-picker-mobile.html。

這是「持股 CSV → Web App 資料」與「單檔手機版打包」的唯一實作，
GitHub Actions、本機 sync_from_github.ps1 與 build_standalone.ps1 皆呼叫本檔，避免多份邏輯各自漂移。

用法：
  python build_webapp_data.py                                   # 預設：讀本 Repo、輸出至 docs/
  python build_webapp_data.py --out ..                          # 輸出至上層本機 App 資料夾
  python build_webapp_data.py --web .. --out .. --bundle-only   # 僅重新打包單檔 HTML（沿用既有 synced_data.js）
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
TW_TZ = timezone(timedelta(hours=8))
MOBILE_HTML_NAME = "tw-stock-picker-mobile.html"
WEB_SOURCE_FILES = ("index.html", "styles.css", "stocks.js", "app.js", "sw.js", "manifest.json", "icon.svg")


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


def build_payload(src: Path = ROOT) -> dict:
    """讀取 Repo 內持股、清倉紀錄與歷次發送 CSV，組成 Web App 同步資料"""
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
    for row_idx, row in enumerate(read_csv_rows(src / "long_term_holdings.csv"), start=1):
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
            "id": f"gh-long-hold-{code}-{date}-{row_idx}",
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
    for row_idx, row in enumerate(read_csv_rows(src / "short_term_holdings.csv"), start=1):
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
            "id": f"gh-short-hold-{code}-{date}-{row_idx}",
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
    for row_idx, row in enumerate(read_csv_rows(src / "short_term_trades_log.csv"), start=1):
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
            "id": f"gh-short-sell-{code}-{exit_date}-{row_idx}",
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
    for row_idx, row in enumerate(read_csv_rows(src / "long_term_trades_log.csv"), start=1):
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
            "id": f"gh-long-sell-{code}-{exit_date}-{row_idx}",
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
    long_dir = src / "history"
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
    short_dir = src / "history_short"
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
                sl = ""
                for k_col, v_col in row.items():
                    if k_col and str(k_col).startswith("收盤硬停損") and v_col:
                        sl = str(v_col).strip()
                        break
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

    return {
        "syncedAt": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "repo": "jheyu0127/tw-stock-picker",
        "summary": {
            "importedTrades": len(records),
            "watchlistCount": len(watchlist_records),
        },
        "records": records + watchlist_records,
        "radarStocks": radar_stocks,
    }


def write_synced_data(payload: dict, out: Path) -> str:
    """寫出 synced_data.json 與 synced_data.js，回傳 JSON 字串"""
    out.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, ensure_ascii=False, indent=2)
    (out / "synced_data.json").write_text(json_str, encoding="utf-8")
    (out / "synced_data.js").write_text(f"window.SYNCED_GITHUB_DATA = {json_str};", encoding="utf-8")
    return json_str


def _inline_script(code: str) -> str:
    # 防止內嵌 JS／JSON 中出現 "</script>" 提早結束標籤
    return code.replace("</script", "<\\/script")


def bundle_mobile_html(web: Path, out: Path, synced_js: str) -> Path | None:
    """將 index.html + CSS + JS + 圖示 + 同步資料打包為單一離線 HTML"""
    index_path = web / "index.html"
    if not index_path.exists():
        print(f"提示：找不到 {index_path}，略過單檔手機版打包。")
        return None
    html = index_path.read_text(encoding="utf-8")
    css = (web / "styles.css").read_text(encoding="utf-8")
    stocks = (web / "stocks.js").read_text(encoding="utf-8")
    app = (web / "app.js").read_text(encoding="utf-8")
    svg_b64 = base64.b64encode((web / "icon.svg").read_bytes()).decode("ascii")
    svg_uri = f"data:image/svg+xml;base64,{svg_b64}"

    html = html.replace('<link rel="stylesheet" href="styles.css" />', f"<style>\n{css}\n</style>")
    html = html.replace('href="icon.svg"', f'href="{svg_uri}"')
    html = html.replace('src="icon.svg"', f'src="{svg_uri}"')
    html = html.replace('<link rel="manifest" href="manifest.json" />', "")
    html = html.replace('<script src="stocks.js"></script>', f"<script>\n{_inline_script(stocks)}\n</script>")
    html = html.replace('<script src="synced_data.js"></script>', f"<script>\n{_inline_script(synced_js)}\n</script>")
    html = html.replace('<script src="app.js"></script>', f"<script>\n{_inline_script(app)}\n</script>")

    out.mkdir(parents=True, exist_ok=True)
    out_path = out / MOBILE_HTML_NAME
    out_path.write_text(html, encoding="utf-8")
    return out_path


def build(src: Path = ROOT, web: Path = DOCS, out: Path = DOCS) -> dict:
    payload = build_payload(src)
    json_str = write_synced_data(payload, out)
    bundle_mobile_html(web, out, f"window.SYNCED_GITHUB_DATA = {json_str};")
    print(
        f"Updated {out}: {payload['summary']['importedTrades']} trades, "
        f"{payload['summary']['watchlistCount']} watchlist stocks."
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="產生 Web App 同步資料與單檔手機版 HTML")
    parser.add_argument("--src", type=Path, default=ROOT, help="持股與 history CSV 所在資料夾（預設：本 Repo）")
    parser.add_argument("--web", type=Path, default=None, help="index.html/app.js 等網頁原始碼資料夾（預設：docs/）")
    parser.add_argument("--out", type=Path, default=None, help="輸出資料夾（預設：docs/）")
    parser.add_argument("--bundle-only", action="store_true", help="僅重新打包單檔 HTML，沿用輸出資料夾既有的 synced_data.js")
    args = parser.parse_args(argv)

    out = (args.out or DOCS).resolve()
    web = (args.web or DOCS).resolve()

    if args.bundle_only:
        synced_path = out / "synced_data.js"
        synced_js = synced_path.read_text(encoding="utf-8-sig") if synced_path.exists() else ""
        path = bundle_mobile_html(web, out, synced_js)
        if path:
            print(f"已產生手機單檔版：{path} ({path.stat().st_size / 1024:.1f} KB)")
        return 0 if path else 1

    build(args.src.resolve(), web, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
