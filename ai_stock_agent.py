"""台股雙引擎量化選股系統 — Google Antigravity SDK AI 質化分析 Agent。

定位與紀律分工：
- 量化引擎（free_tw_all_picker.py / track_performance.py）負責大盤主開關、三因子排名、
  相關性去重與零股試算，嚴守 5 年回測驗證紀律。
- AI Agent 負責整合量化結果、免費 Google News 繁體中文近 14 天即時新聞、以及證交所／
  櫃買中心官方「注意股／處置股」公告，產出可執行的「本週質化分析與風險雷達」，並自動
  嵌入 report.html 週報中。
- 週報模式採「單回合打包分析」，僅消耗 1 次 Gemini API 請求，完美相容免費方案（5 RPM）
  不觸發 429 限流。

使用方式：
  1. 產生 AI 質化週報並自動更新 report.html：
     .\.venv\Scripts\python.exe ai_stock_agent.py --mode report
  2. 進入互動式選股問答模式：
     .\.venv\Scripts\python.exe ai_stock_agent.py --mode chat
  3. 於 GitHub Actions 選用模式執行（未設定 GEMINI_API_KEY 時自動略過且不報錯）：
     python ai_stock_agent.py --mode report --optional
"""

import argparse
import asyncio
import email.utils
import html
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import requests

import free_tw_all_picker as picker
import track_performance as tracker

BASE_DIR = Path(__file__).resolve().parent
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def load_dotenv_file(env_path: Path) -> None:
    """輕量載入專案根目錄 .env 檔案（不額外依賴 python-dotenv）"""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# ==========================================
# 1. 免費即時新聞（Google News RSS）與官方注意／處置股公告抓取
# ==========================================
def fetch_exchange_alerts() -> dict[str, dict]:
    """抓取證交所（TWSE）與櫃買中心（TPEx）官方即時注意股／處置股清單"""
    alerts: dict[str, dict] = {}
    endpoints = [
        ("twse_notice", "https://openapi.twse.com.tw/v1/announcement/notice", ["Code"], "注意股", ["TradingInfo", "NumberOfAnnouncement"]),
        ("twse_punish", "https://openapi.twse.com.tw/v1/announcement/punish", ["Code"], "處置股", ["DispositionPeriod", "DispositionMeasures"]),
        ("tpex_notice", "https://www.tpex.org.tw/openapi/v1/tpex_trading_warning_information", ["SecuritiesCompanyCode", "Code"], "注意股", ["TradingInformation"]),
        ("tpex_punish", "https://www.tpex.org.tw/openapi/v1/tpex_disposal_information", ["SecuritiesCompanyCode", "Code"], "處置股", ["DispositionPeriod", "DispositionReasons"]),
    ]

    for _, url, code_keys, label, detail_keys in endpoints:
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            rows = resp.json()
            if not isinstance(rows, list):
                continue
            for item in rows:
                code = ""
                for ck in code_keys:
                    if item.get(ck):
                        code = str(item[ck]).strip()
                        break
                if not code:
                    continue
                detail_parts = [str(item[dk]).strip() for dk in detail_keys if item.get(dk)]
                entry = alerts.setdefault(code, {"tags": [], "details": []})
                if label not in entry["tags"]:
                    entry["tags"].append(label)
                if detail_parts:
                    entry["details"].append(" / ".join(detail_parts)[:140])
        except Exception:
            continue
    return alerts


def fetch_google_news_rss(code: str, name: str, limit: int = 5, days: int = 14) -> list[dict]:
    """透過免費 Google News 台灣繁體中文 RSS 抓取個股近 N 日即時財經新聞標題"""
    query = f"{code} {name} when:{days}d"
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    headlines: list[dict] = []
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=12)
        if resp.status_code != 200:
            return headlines
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[: limit * 2]:
            title = (item.findtext("title") or "").strip()
            if not title:
                continue
            # 過濾掉與個股代號／簡稱無關的雜訊新聞
            if (code not in title) and (name not in title):
                continue
            pub_raw = (item.findtext("pubDate") or "").strip()
            pub_date = pub_raw
            if pub_raw:
                try:
                    dt = email.utils.parsedate_to_datetime(pub_raw)
                    pub_date = dt.strftime("%Y-%m-%d")
                except Exception:
                    pass
            headlines.append({"date": pub_date, "title": title})
            if len(headlines) >= limit:
                break
    except Exception:
        pass
    return headlines


def collect_stock_research(targets: list[dict]) -> list[dict]:
    """整合多檔個股之官方注意／處置狀態與近 14 日新聞標題"""
    exchange_alerts = fetch_exchange_alerts()
    enriched: list[dict] = []
    for item in targets:
        code = str(item.get("代號", "")).strip()
        name = str(item.get("名稱", "")).strip()
        if not code or code in {"TWD", "0050"}:
            continue
        alert_info = exchange_alerts.get(code)
        news_list = fetch_google_news_rss(code, name, limit=5, days=14)
        close_v = item.get("收盤價")
        ma60_v = item.get("季線(60MA)")
        bias60_v = (
            round((float(close_v) / float(ma60_v) - 1.0) * 100.0, 1)
            if isinstance(close_v, (int, float)) and isinstance(ma60_v, (int, float)) and float(ma60_v) > 0
            else None
        )
        enriched.append(
            {
                "code": code,
                "name": name,
                "market": item.get("市場", ""),
                "role": item.get("部位角色", ""),
                "market_cap_billion": item.get("總市值(億)"),
                "close": close_v,
                "suggested_buy_price": item.get("建議買進價"),
                "suggested_buy_zone": item.get("建議買進區間"),
                "buy_price_basis": item.get("買價依據"),
                "suggested_sell_price": item.get("建議賣出價"),
                "suggested_sell_zone": item.get("建議賣出區間"),
                "sell_price_basis": item.get("賣價依據"),
                "ma60": ma60_v,
                "bias60_pct": bias60_v,
                "disaster_sl": item.get("20%災難底線"),
                "rev_yoy": item.get("營收YoY(%)"),
                "cum_yoy": item.get("累計YoY(%)"),
                "mom60": item.get("60日漲幅(%)"),
                "mom120": item.get("120日漲幅(%)"),
                "trust_1d_lots": item.get("投信買超(張)"),
                "trust_5d_lots": item.get("投信5日買超(張)"),
                "foreign_5d_lots": item.get("外資5日買超(張)"),
                "trust_buy_days_5d": item.get("投信5日買超天數"),
                "op_margin_pct": item.get("營益率(%)"),
                "cfo_ttm_billion": item.get("近4季現金流(億)"),
                "margin_chg_10d_pct": item.get("10日融資(%)"),
                "hold_status": item.get("換股狀態"),
                "risk_flag": item.get("風險標記"),
                "score": item.get("綜合評分"),
                "exchange_alert": alert_info if alert_info else {"tags": ["正常（無注意／處置公告）"], "details": []},
                "recent_news_14d": news_list,
            }
        )
    return enriched


# ==========================================
# 2. 提供給 Antigravity Agent 呼叫的自訂工具（互動問答與排程共用）
# ==========================================
def load_latest_picks_summary() -> str:
    """讀取最新一期雙引擎選股結果摘要（picks_summary.json）。"""
    summary_file = BASE_DIR / "picks_summary.json"
    if not summary_file.exists():
        return json.dumps(
            {"ok": False, "message": "尚未產生 picks_summary.json，請先呼叫 run_quant_picker。"},
            ensure_ascii=False,
        )
    return summary_file.read_text(encoding="utf-8")


def run_quant_picker() -> str:
    """即時執行 v4.4 台股雙引擎量化選股引擎，重新抓取上市櫃資料並產出最新配置。"""
    payload = picker.run_picker(output_dir=str(BASE_DIR))
    return json.dumps(payload, ensure_ascii=False)


def run_performance_tracker(rebalance_mode: str = "policy") -> str:
    """執行 history/ 歷史選股 CSV 真實對帳並計算策略累計淨報酬、Alpha 與最大回撤。

    Args:
        rebalance_mode: 對帳模式，"policy" 為依 v4.0 月頻換股與主開關紀律（預設），
            "every" 為逐期換股對照。
    """
    mode = rebalance_mode if rebalance_mode in ("policy", "every") else "policy"
    result = tracker.run_performance_tracking(
        history_dir=str(BASE_DIR / "history"),
        output_dir=str(BASE_DIR),
        rebalance_mode=mode,
    )
    return json.dumps(result, ensure_ascii=False)


def fetch_stock_news_and_alerts(code: str, name: str) -> str:
    """查詢單一台股之近 14 日 Google News 台灣繁體中文新聞，以及證交所／櫃買中心官方注意與處置股公告。

    Args:
        code: 台股 4 碼代號（例如 "2395"）。
        name: 公司簡稱（例如 "研華"）。
    """
    alerts = fetch_exchange_alerts()
    news = fetch_google_news_rss(code.strip(), name.strip(), limit=6, days=14)
    payload = {
        "code": code.strip(),
        "name": name.strip(),
        "exchange_alert": alerts.get(code.strip(), {"tags": ["正常（無注意／處置公告）"], "details": []}),
        "recent_news_14d": news,
    }
    return json.dumps(payload, ensure_ascii=False)


SYSTEM_INSTRUCTIONS = """你是「台股雙引擎量化選股系統（v4.4 去過度擬合實證版）」專屬的 AI 投研辯論團隊（借鏡 TradingAgents 三角色協作架構：🐂 多頭研究員、🐻 空頭研究員／魔鬼代言人、⚖️ 風控官）。

請嚴格遵守以下規範：
1. 【語言規範】一律使用台灣繁體中文與台灣金融／技術慣用語，嚴禁簡體中文或中國大陸用語。
2. 【量化紀律不可違背】
   - 大盤主控開關完全由 0050.TW 還原價的 60MA / 120MA / 20MA（含 ±1.5% 防洗盤遲滯緩衝帶）決定，絕對不可建議推翻開關狀態或更改倉位比例。
   - 衛星標的排名與零股試算由雙主力因子模型（60% 品質動能含 R² ＋ 40% 持續月營收，搭配前 10 名續抱緩衝）決定，不可擅自更換名單。
   - 嚴禁建議 12% 緊停損或 15%/22% 固定停利；僅強調「20% 極端災難底線隔日出場」與「每月 14～20 號換股週 vs 巡檢週續抱」紀律。
3. 【TradingAgents 多空辯論紀律（防確認偏誤）】
   - 每檔候選股都必須強制進行正反辯論：🐂 多頭研究員舉出最強基本面／籌碼／新聞催化劑；🐻 空頭研究員（魔鬼代言人）必須犀利指出最真實的看空破綻（如外資倒貨土洋對作、10 日融資過熱、季線乖離過大、現金流為負、營益率偏薄、或新聞利空／發債稀釋等），絕不可流於客套。
   - ⚖️ 風控官必須綜合多空證據給出明確風險評級（🟢 低風險優先 / 🟡 中風險留意節奏 / 🔴 高風險防追高）與操作紀律。
4. 【實事求是】
   - 僅根據提供的量化數據、官方注意／處置公告、長線庫存再平衡清單與近 14 日新聞標題撰寫分析，不可憑空捏造數據或新聞。
   - 若某檔標的近 14 日無直接相關新聞，請如實說明並聚焦於籌碼（投信 5 日 vs 外資 5 日）、財報品質、融資與季線乖離。
5. 【精簡務實】條列清晰、直接給出可執行重點，避免冗長免責聲明。
"""


def markdown_to_simple_html(md_text: str) -> str:
    """將 Agent 輸出的精簡 Markdown 轉換為適合 Email 內嵌的安全 HTML"""
    lines = md_text.strip().splitlines()
    html_parts: list[str] = []
    in_list = False

    def fmt_inline(text: str) -> str:
        escaped = html.escape(text)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
        escaped = re.sub(
            r"`([^`]+)`",
            r"<code style='background:#f1f5f9;padding:1px 4px;border-radius:3px;'>\1</code>",
            escaped,
        )
        return escaped

    for raw in lines:
        line = raw.strip()
        if not line:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            continue
        if line == "---":
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append("<hr style='border:none;border-top:1px solid #e2e8f0;margin:10px 0;'>")
            continue
        if line.startswith("### "):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<h4 style='margin:10px 0 4px 0;color:#0f172a;font-size:13px;'>{fmt_inline(line[4:])}</h4>")
        elif line.startswith("## "):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<h3 style='margin:12px 0 6px 0;color:#1e3a5f;font-size:14px;'>{fmt_inline(line[3:])}</h3>")
        elif re.match(r"^[-*]\s+", line):
            if not in_list:
                html_parts.append("<ul style='margin:4px 0 8px 18px;padding:0;'>")
                in_list = True
            content = re.sub(r"^[-*]\s+(\[[ xX]\]\s*)?", "", line)
            html_parts.append(f"<li style='margin:3px 0;'>{fmt_inline(content)}</li>")
        else:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<p style='margin:5px 0;'>{fmt_inline(line)}</p>")

    if in_list:
        html_parts.append("</ul>")
    return "\n".join(html_parts)


def inject_ai_brief_into_report(report_path: Path, ai_html: str) -> bool:
    """將 AI 質化分析區塊安全嵌入既有的 report.html 中（若已存在則覆蓋更新）"""
    if not report_path.exists():
        return False
    content = report_path.read_text(encoding="utf-8")
    ai_block = f"""    <!-- AI_BRIEF_START -->
    <div style="padding: 18px 26px; background-color: #fefce8; border-top: 1px solid #fde68a;">
      <div style="font-size: 14px; font-weight: 700; color: #854d0e; margin-bottom: 8px;">
        🤖 Antigravity AI 多空辯論與風控裁決（TradingAgents 單回合架構｜輔助參考，嚴守上方量化紀律）
      </div>
      <div style="font-size: 13px; color: #334155; line-height: 1.7; background: #ffffff; border: 1px solid #fde68a; border-radius: 6px; padding: 14px 16px;">
        {ai_html}
      </div>
    </div>
    <!-- AI_BRIEF_END -->"""

    if "<!-- AI_BRIEF_START -->" in content and "<!-- AI_BRIEF_END -->" in content:
        updated = re.sub(
            r"\s*<!-- AI_BRIEF_START -->.*?<!-- AI_BRIEF_END -->",
            "\n" + ai_block,
            content,
            flags=re.DOTALL,
        )
    else:
        anchor = "    <!-- 輔助總經儀表板"
        if anchor in content:
            updated = content.replace(anchor, ai_block + "\n\n" + anchor, 1)
        else:
            updated = content.replace("</body>", ai_block + "\n</body>", 1)

    report_path.write_text(updated, encoding="utf-8")
    return True


def build_agent_config(api_key: str, enable_tools: bool = True):
    """建立 Google Antigravity SDK Agent 設定（預設沿用 SDK 預設模型，不寫死模型代號）"""
    from google.antigravity import LocalAgentConfig
    from google.antigravity.hooks import policy

    kwargs = {
        "api_key": api_key,
        "system_instructions": SYSTEM_INSTRUCTIONS,
    }

    if enable_tools:
        custom_tools = [
            load_latest_picks_summary,
            run_quant_picker,
            run_performance_tracker,
            fetch_stock_news_and_alerts,
        ]
        kwargs["tools"] = custom_tools
        kwargs["policies"] = [
            policy.deny_all(),
            policy.allow(load_latest_picks_summary.__name__),
            policy.allow(run_quant_picker.__name__),
            policy.allow(run_performance_tracker.__name__),
            policy.allow(fetch_stock_news_and_alerts.__name__),
        ]
    else:
        # 週報打包模式：所有外部資料已於 Python 端蒐集完畢，單次呼叫完成分析以避開 Free Tier 5 RPM 限流
        kwargs["policies"] = [policy.deny_all()]

    explicit_model = os.environ.get("AGENT_MODEL", "").strip()
    if explicit_model:
        kwargs["model"] = explicit_model

    return LocalAgentConfig(**kwargs)


def build_fallback_brief_md(picks_data: dict, perf_data: dict, stock_research: list[dict], err_msg: str) -> str:
    """當 Gemini API 觸及免費配額上限或暫時忙碌時，自動以 TradingAgents 多空辯論格式產出免費即時摘要備援"""
    reg = picks_data.get("regime", {})
    is_rebal = picks_data.get("is_rebalance_week", False)
    week_str = "換股週（每月 14～20 號）" if is_rebal else "巡檢週（原則續抱或依開關避險）"

    lines = [
        "## 本週總體盤勢與對帳解讀",
        f"- **大盤主控開關**：{reg.get('switch_title', '')}（0050 現價 `{reg.get('p0')}`｜月線 `{reg.get('ma20_0')}`｜季線 `{reg.get('ma60_0')}`｜半年線 `{reg.get('ma120_0')}`）。",
        f"- **操作指令**：{reg.get('switch_action', '')}",
        f"- **歷史對帳摘要**：累計 `{perf_data.get('periods', 0)}` 期，策略淨報酬 `{perf_data.get('strategy_return_pct', 0):+.2f}%`（同期 0050 `{perf_data.get('bench_0050_return_pct', 0):+.2f}%`｜超額 Alpha `{perf_data.get('alpha_pct', 0):+.2f}%`）。",
        f"- *(註：本次因 Gemini API 暫時觸及配額／高負載，已自動切換為內建 TradingAgents 結構備援：`{err_msg[:90]}`)*",
        "",
        "## 候選標的「多空辯論 vs 風控裁決」（TradingAgents 單回合架構）",
    ]

    for s in stock_research:
        alert_tags = "、".join(s.get("exchange_alert", {}).get("tags", ["正常"]))
        news_titles = [f"({n['date']}) {n['title']}" for n in s.get("recent_news_14d", [])[:3]]
        news_str = "；".join(news_titles) if news_titles else "近 14 日無顯著焦點新聞"

        t5 = s.get("trust_5d_lots") or 0
        f5 = s.get("foreign_5d_lots") or 0
        opm = s.get("op_margin_pct")
        cfo = s.get("cfo_ttm_billion")
        mg = s.get("margin_chg_10d_pct")
        b60 = s.get("bias60_pct")

        # 自動彙整空方拆雷點
        bear_points = []
        if isinstance(f5, (int, float)) and f5 < -500:
            bear_points.append(f"外資 5 日賣超 `{int(f5):+,}` 張（呈現土洋對作）")
        if isinstance(mg, (int, float)) and mg > 30.0:
            bear_points.append(f"10 日融資暴增 `{mg:+.1f}%`（散戶籌碼過熱）")
        if isinstance(cfo, (int, float)) and cfo < 0:
            bear_points.append(f"近 4 季營運現金流為負（`{cfo:+.1f}` 億）")
        if isinstance(b60, (int, float)) and b60 >= 22.0:
            bear_points.append(f"季線乖離偏高（`{b60:+.1f}%`），短線追高易震盪")
        if s.get("risk_flag", "正常") not in ("正常", "—", ""):
            bear_points.append(f"系統警示：`{s.get('risk_flag')}`")
        if not bear_points:
            bear_points.append("目前籌碼與財報無重大紅旗，主要風險為大盤系統性回檔與高檔量能延續性")

        if len(bear_points) >= 2 and any(("融資暴增" in x or "現金流為負" in x) for x in bear_points):
            verdict = "🔴 高風險防追高（寧等建議買價區間拉回，嚴守紀律）"
        elif any(("土洋對作" in x or "乖離偏高" in x or "融資暴增" in x) for x in bear_points):
            verdict = "🟡 中風險留意節奏（分批逢低佈局，不追高）"
        else:
            verdict = "🟢 低風險優先觀察（體質與籌碼相對整齊）"

        lines.extend(
            [
                f"### {s['code']} {s['name']}（{s['market']}｜市值 {s.get('market_cap_billion')} 億｜評分 {s.get('score')}｜{alert_tags}）",
                f"- **🐂 多方論據**：營收 YoY `{s.get('rev_yoy')}%`（累計 `{s.get('cum_yoy')}%`），投信 5 日 `{int(t5):+,}` 張（買 `{s.get('trust_buy_days_5d')}` 天）、外資 5 日 `{int(f5):+,}` 張；營益率 `{opm}%`、近 4 季現金流 `{cfo}` 億。新聞：{news_str}",
                f"- **🐻 空方拆雷**：{'；'.join(bear_points)}。",
                f"- **⚖️ 風控裁決**：{verdict}｜建議買價 **`{s.get('suggested_buy_price')}`**（`{s.get('suggested_buy_zone')}`）｜過熱賣出 **`{s.get('suggested_sell_price')}`**（`{s.get('suggested_sell_zone')}`）｜20% 災難底線 `{s.get('disaster_sl')}`。",
            ]
        )

    p0 = float(reg.get("p0") or 0)
    ma20 = float(reg.get("ma20_0") or 0)
    dist_ma20 = f"{(ma20 / p0 - 1) * 100:+.2f}%" if p0 > 0 and ma20 > 0 else "—"
    lines.extend(
        [
            "",
            "## 本週執行操作檢查清單",
            f"- **週期判定**：本週為 **{week_str}**。",
            f"- **倉位紀律**：{reg.get('switch_action', '')}",
            f"- **下週觀察重點**：追蹤 `0050.TW` 能否站回月線 `{ma20:.2f}`（距離約 `{dist_ma20}`）；既有長線持股請對照上方再平衡清單檢視除息與避險節奏。",
        ]
    )
    return "\n".join(lines)


async def run_report_mode(api_key: str, refresh_picker: bool) -> None:
    """自動模式：一次打包量化結果、歷史對帳、官方警示與免費 RSS 新聞，單次呼叫 Agent 產出週報"""
    from google.antigravity import Agent

    summary_file = BASE_DIR / "picks_summary.json"
    if refresh_picker or not summary_file.exists():
        print("1/3 執行 v4.3 量化選股引擎更新最新數據...")
        picks_data = picker.run_picker(output_dir=str(BASE_DIR))
    else:
        picks_data = json.loads(summary_file.read_text(encoding="utf-8"))

    print("2/3 正在彙整歷史對帳、官方注意／處置股公告與近 14 日財經新聞（免費來源，不耗用 API 額度）...")
    perf_data = tracker.run_performance_tracking(
        history_dir=str(BASE_DIR / "history"),
        output_dir=str(BASE_DIR),
        rebalance_mode="policy",
    )
    stock_research = collect_stock_research(picks_data.get("portfolio", []))

    bundle = {
        "picks_summary": picks_data,
        "performance_summary": {
            k: perf_data.get(k)
            for k in [
                "periods",
                "date_range",
                "strategy_return_pct",
                "bench_0050_return_pct",
                "alpha_pct",
                "strategy_mdd_pct",
                "avg_exposure_pct",
                "total_fee_drag_pct",
            ]
        },
        "target_stock_research": stock_research,
    }

    prompt = (
        "以下為本期已驗證的量化選股摘要（含長線真實庫存再平衡清單 rebalance_plan）、歷史對帳統計、證交所／櫃買中心官方注意與處置股公告，以及各標的近 14 日即時財經新聞標題（JSON 格式）：\n\n"
        f"```json\n{json.dumps(bundle, ensure_ascii=False, indent=2)}\n```\n\n"
        "請直接依據上述資料（無須再呼叫任何工具），採用 **TradingAgents 多空辯論＋風控裁決架構**，以精簡犀利的台灣繁體中文 Markdown 撰寫本週報告，包含以下三個標題：\n"
        "## 本週總體盤勢與對帳解讀\n"
        "## 候選標的「多空辯論 vs 風控裁決」（TradingAgents 單回合架構）\n"
        "## 本週執行操作檢查清單\n\n"
        "寫作要求：\n"
        "1. 在第二段針對每檔候選股使用 `### 代號 名稱（評分｜風險標記）` 並固定分成三點：\n"
        "   - **🐂 多方論據**：統整最強進攻亮點（營收 YoY／累計 YoY、營益率 op_margin_pct、現金流 cfo_ttm_billion、投信 5 日 trust_5d_lots 與外資 5 日 foreign_5d_lots 買盤、近 14 日正面新聞催化劑）。\n"
        "   - **🐻 空方拆雷（魔鬼代言人）**：強制找出最真實的看空破綻與地雷（外資倒貨土洋對作、10 日融資暴增過熱 margin_chg_10d_pct、季線乖離過高 bias60_pct、現金流為負、營益率偏薄、或新聞利空／無題材支撐），務必直白不客套。\n"
        "   - **⚖️ 風控裁決**：給出明確風險分級（🟢 低風險優先 / 🟡 中風險留意節奏 / 🔴 高風險防追高），並附上建議買進區間（suggested_buy_price / suggested_buy_zone）、上檔過熱分批賣出區間（suggested_sell_price / suggested_sell_zone）與 20% 災難底線。\n"
        "2. 檢查清單必須明確寫出：本週是「換股週」還是「巡檢週」、0050 主開關實際倉位指令、既有長線庫存（rebalance_plan 內標的如 00406A/00919 之損益與除息注意點）、以及下週 0050 站回月線／半年線的關鍵價位幅度。"
    )

    config = build_agent_config(api_key, enable_tools=False)
    try:
        async with Agent(config) as stock_agent:
            print("3/3 正在透過 Google Antigravity SDK 進行單回合 AI 質化分析...")
            response = await stock_agent.chat(prompt)
            brief_md = (await response.text()).strip()
    except Exception as e:
        print(f"警告：Gemini API 暫時無法回應（{e}），改用內建即時數據摘要備援...")
        brief_md = build_fallback_brief_md(picks_data, perf_data, stock_research, str(e))

    brief_md_path = BASE_DIR / "ai_brief.md"
    brief_md_path.write_text(brief_md, encoding="utf-8")
    print(f"\n已儲存 AI 質化分析摘要：{brief_md_path}")

    ai_html = markdown_to_simple_html(brief_md)
    if inject_ai_brief_into_report(BASE_DIR / "report.html", ai_html):
        print(f"已將 AI 質化分析區塊自動嵌入：{BASE_DIR / 'report.html'}")

    print("\n================ AI 質化分析預覽 ================\n")
    print(brief_md)


async def run_chat_mode(api_key: str) -> None:
    """互動模式：在終端機直接與 AI 選股研究員對談（可即時查詢任意個股新聞與官方警示）"""
    from google.antigravity import Agent

    config = build_agent_config(api_key, enable_tools=True)
    async with Agent(config) as stock_agent:
        print("=== 台股雙引擎 AI 選股研究員（Antigravity SDK）已啟動 ===")
        print("輸入問題開始對話（輸入 exit 或 quit 離開）\n")
        while True:
            try:
                user_input = input("您：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已結束對話。")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                print("已結束對話。")
                break
            response = await stock_agent.chat(user_input)
            print(f"\nAI 研究員：\n{await response.text()}\n")


def main() -> int:
    load_dotenv_file(BASE_DIR / ".env")

    parser = argparse.ArgumentParser(description="台股雙引擎量化系統 — Antigravity SDK AI 質化研究員")
    parser.add_argument(
        "--mode",
        choices=["report", "chat"],
        default="report",
        help="report=自動產出質化報告並嵌入 report.html（預設）；chat=終端機互動問答",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="執行 AI 分析前先重新跑一次 v4.1 量化選股引擎",
    )
    parser.add_argument(
        "--optional",
        action="store_true",
        help="選用模式：若未安裝 google-antigravity 或未設定 GEMINI_API_KEY 則安全略過並回傳 0",
    )
    args = parser.parse_args()

    try:
        import google.antigravity  # noqa: F401
    except ImportError:
        msg = (
            "尚未安裝 google-antigravity 套件。\n"
            "若要啟用 AI 質化研究員，請於虛擬環境中安裝：\n"
            "  .\\.venv\\Scripts\\pip.exe install google-antigravity"
        )
        print(msg)
        return 0 if args.optional else 1

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        msg = (
            "尚未偵測到 GEMINI_API_KEY 環境變數（純量化選股引擎仍可完全免費運作）。\n"
            "若要啟用 Antigravity AI 質化分析，請前往 Google AI Studio 取得金鑰：\n"
            "  https://aistudio.google.com/app/api-keys\n"
            "並將 GEMINI_API_KEY=你的金鑰 寫入 .env（或 GitHub Repository Secrets）。"
        )
        print(msg)
        return 0 if args.optional else 1

    if args.mode == "chat":
        asyncio.run(run_chat_mode(api_key))
    else:
        asyncio.run(run_report_mode(api_key, refresh_picker=args.refresh))
    return 0


if __name__ == "__main__":
    sys.exit(main())
