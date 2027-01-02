"""短線盤前雷達 HTML 報表渲染器（core/short_term_report.py｜v4.0）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.health import DataIssue, record_data_issue, render_health_banner_html
from core.logging_utils import get_logger

logger = get_logger("core.short_term_report")


def _format_overnight_cards(overnight: dict[str, Any]) -> dict[str, tuple[str, str, str]]:
    """將隔夜台指期全、費半、台積電 ADR、VIX 格式化為 (color, title, detail)。"""
    tx_n = overnight.get("tx", {}).get("night")
    tx_d = overnight.get("tx", {}).get("day")
    tx_contract = overnight.get("tx", {}).get("contract", "—")
    if tx_n:
        tx_color = "#16a34a" if tx_n["pct"] <= -1.0 else ("#dc2626" if tx_n["pct"] >= 1.0 else "#d97706")
        tx_title = f"夜盤 {tx_n['close']:,.0f} ({tx_n['chg']:+.0f} / {tx_n['pct']:+.2f}%)"
        day_part = f"日盤 {tx_d['close']:,.0f} ({tx_d['chg']:+.0f} / {tx_d['pct']:+.2f}%)" if tx_d else ""
        tx_detail = f"近月 {tx_contract}｜{tx_n['date']}｜{day_part}"
    elif tx_d:
        tx_color = "#16a34a" if tx_d["pct"] <= -1.0 else ("#dc2626" if tx_d["pct"] >= 1.0 else "#d97706")
        tx_title = f"日盤 {tx_d['close']:,.0f} ({tx_d['chg']:+.0f} / {tx_d['pct']:+.2f}%)"
        tx_detail = f"近月 {tx_contract}｜{tx_d['date']}（夜盤尚待更新）"
    else:
        tx_color, tx_title, tx_detail = "#64748b", "無法取得", "—"

    sox = overnight.get("sox")
    if sox:
        sox_color = "#16a34a" if sox["ret1_pct"] <= -1.5 else ("#dc2626" if sox["ret1_pct"] >= 1.0 else "#d97706")
        sox_title = f"{sox['close']:,.0f} ({sox['ret1_pct']:+.2f}%)"
        sox_detail = f"{sox['date']}｜季線乖離 {sox['bias60_pct']:+.1f}%" if sox["bias60_pct"] is not None else sox["date"]
    else:
        sox_color, sox_title, sox_detail = "#64748b", "無法取得", "—"

    tsm = overnight.get("tsm")
    if tsm:
        tsm_color = "#16a34a" if tsm["ret1_pct"] <= -1.5 else ("#dc2626" if tsm["ret1_pct"] >= 1.0 else "#d97706")
        tsm_title = f"{tsm['close']:.2f} ({tsm['ret1_pct']:+.2f}%)"
        tsm_detail = f"{tsm['date']}｜季線乖離 {tsm['bias60_pct']:+.1f}%" if tsm["bias60_pct"] is not None else tsm["date"]
    else:
        tsm_color, tsm_title, tsm_detail = "#64748b", "無法取得", "—"

    vix = overnight.get("vix")
    if vix:
        vix_color = "#dc2626" if vix["close"] >= 28 else ("#d97706" if vix["close"] >= 20 else "#0f766e")
        vix_title = f"VIX {vix['close']:.1f} ({vix['ret1_pct']:+.1f}%)"
        vix_detail = f"{vix['date']}｜{'高度恐慌' if vix['close'] >= 28 else ('波動升溫' if vix['close'] >= 20 else '情緒平穩')}"
    else:
        vix_color, vix_title, vix_detail = "#64748b", "無法取得", "—"

    return {
        "tx": (tx_color, tx_title, tx_detail),
        "sox": (sox_color, sox_title, sox_detail),
        "tsm": (tsm_color, tsm_title, tsm_detail),
        "vix": (vix_color, vix_title, vix_detail),
    }


def _build_holdings_overview_html(out_path: Path) -> str:
    """內嵌精簡版個人持股總覽（讀取 etf_tracker_summary.json / short_term_exit_summary.json）。"""
    etf_sum_p = out_path / "etf_tracker_summary.json"
    st_exit_p = out_path / "short_term_exit_summary.json"
    etf_rows_h = ""
    st_rows_h = ""
    etf_pnl_sum = 0
    st_pnl_sum = 0
    hold_cnt = 0

    if etf_sum_p.exists():
        try:
            etf_data = json.loads(etf_sum_p.read_text(encoding="utf-8")).get("etfs", [])
            for e in etf_data:
                sh = int(e.get("持有股數") or 0)
                if sh <= 0:
                    continue
                hold_cnt += 1
                pnl_v = e.get("含稅費淨損益")
                ret_v = e.get("報酬率(%)")
                if isinstance(pnl_v, (int, float)):
                    etf_pnl_sum += int(pnl_v)
                p_col = "#dc2626" if (isinstance(pnl_v, (int, float)) and pnl_v > 0) else "#16a34a"
                p_str = f"{pnl_v:+,} ({ret_v:+.1f}%)" if isinstance(pnl_v, (int, float)) else "—"
                ex_s = e.get("30日除息預告", "無")
                etf_rows_h += f"""
                <tr style="border-bottom:1px solid #e2e8f0; background:#ffffff;">
                  <td style="padding:6px 5px;"><strong>{e['代號']} {e['名稱']}</strong><br><span style="font-size:10px;color:#64748b;">長線ETF｜{sh:,}股 (均{e.get('買進均價','—')})</span></td>
                  <td style="padding:6px 5px; text-align:right;"><strong>{e.get('最新收盤','—')}</strong><br><span style="font-size:10px;font-weight:700;color:{p_col};">{p_str}</span></td>
                  <td style="padding:6px 5px; text-align:right; font-size:10px; color:#475569;">季線乖離 {e.get('季線乖離(%)','—')}%<br>{ex_s}</td>
                </tr>"""
        except Exception as exc:  # noqa: BLE001
            record_data_issue(
                "ETF 持股摘要讀取",
                f"無法解析 {etf_sum_p.name}：{exc}",
                severity="warning",
                impact="早報底部將缺少長線 ETF 持股總覽",
            )

    if st_exit_p.exists():
        try:
            st_data = json.loads(st_exit_p.read_text(encoding="utf-8")).get("holdings", [])
            for h in st_data:
                hold_cnt += 1
                pnl_v = h.get("未實現損益(元)")
                ret_v = h.get("報酬率(%)")
                if isinstance(pnl_v, (int, float)):
                    st_pnl_sum += int(pnl_v)
                p_col = "#dc2626" if (isinstance(pnl_v, (int, float)) and pnl_v > 0) else "#16a34a"
                p_str = f"{pnl_v:+,} ({ret_v:+.1f}%)" if isinstance(pnl_v, (int, float)) else "—"
                row_bg = "#fef2f2" if "破收盤" in h.get("狀態", "") else ("#fffbeb" if "保本" in h.get("狀態", "") else "#ffffff")
                st_rows_h += f"""
                <tr style="border-bottom:1px solid #e2e8f0; background:{row_bg};">
                  <td style="padding:6px 5px;"><strong>{h['代號']} {h['名稱']}</strong><br><span style="font-size:10px;color:#64748b;">{h.get('狀態','')}｜{h.get('股數',0):,}股 (均{h.get('買進均價','—')})</span></td>
                  <td style="padding:6px 5px; text-align:right;"><strong>{h.get('最新收盤','—')}</strong><br><span style="font-size:10px;font-weight:700;color:{p_col};">{p_str}</span></td>
                  <td style="padding:6px 5px; text-align:right; font-size:10px; color:#475569;">利{h.get('停利點','—')}／損{h.get('收盤硬停損','—')}<br>到期 {h.get('時間停損日','—')}</td>
                </tr>"""
        except Exception as exc:  # noqa: BLE001
            record_data_issue(
                "短線持股摘要讀取",
                f"無法解析 {st_exit_p.name}：{exc}",
                severity="warning",
                impact="早報底部將缺少短線持股損益總覽",
            )

    if not (etf_rows_h or st_rows_h):
        return ""

    tot_pnl = etf_pnl_sum + st_pnl_sum
    tot_c = "#dc2626" if tot_pnl > 0 else ("#16a34a" if tot_pnl < 0 else "#334155")
    return f"""
    <div style="padding:14px 20px; background:#f8fafc; border-top:1px solid #e2e8f0;">
      <div style="font-size:13px; font-weight:700; color:#0f172a; margin-bottom:6px; line-height:1.5;">
        💼 我的目前持股總覽（共 {hold_cnt} 檔｜長線 {etf_pnl_sum:+,} 元 ＋ 短線 {st_pnl_sum:+,} 元 ＝ 合計淨損益 <span style="color:{tot_c};">{tot_pnl:+,} 元</span>）
      </div>
      <table style="width:100%; border-collapse:collapse; font-size:11.5px; background:#ffffff;">
        <thead>
          <tr style="background:#e2e8f0; color:#1e293b;">
            <th style="padding:6px 5px; text-align:left;">標的／狀態</th>
            <th style="padding:6px 5px; text-align:right;">收盤／損益</th>
            <th style="padding:6px 5px; text-align:right;">重點／停利損</th>
          </tr>
        </thead>
        <tbody>{etf_rows_h}{st_rows_h}</tbody>
      </table>
    </div>"""


def render_short_term_html_report(
    *,
    final_picks: list[dict[str, Any]],
    overnight: dict[str, Any],
    gate: dict[str, Any],
    source_0050: str,
    latest_twse_date: str,
    kronos_status: str,
    night_shift_label: str,
    skipped_foreign_dump: int,
    skipped_daytrade: int,
    skipped_lendfee: int,
    skipped_corr: int,
    today_date_str: str,
    run_ts: str,
    out_path: Path,
    max_picks: int = 4,
    health_issues: list[DataIssue] | list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, tuple[str, str, str]]]:
    """渲染盤前短線雷達 HTML 報表（含資料健康度／前置排程異常警示橫幅）。"""
    cards = _format_overnight_cards(overnight)
    tx_color, tx_title, tx_detail = cards["tx"]
    sox_color, sox_title, sox_detail = cards["sox"]
    tsm_color, tsm_title, tsm_detail = cards["tsm"]
    vix_color, vix_title, vix_detail = cards["vix"]

    watch_only = bool(gate["watch_only"])
    health_banner = render_health_banner_html(
        health_issues or [],
        title="⚠️ 盤前雷達資料缺漏／子步驟異常警示（請確認以下異常）",
    )

    if not final_picks:
        table_body = """
        <tr>
          <td colspan="4" style="padding: 22px; text-align: center; color: #64748b; font-size: 13px;">
            今日全市場真市值前 200 大龍頭股無符合短線條件之標的，維持空手觀望。
          </td>
        </tr>
        """
    else:
        rows_html: list[str] = []
        for idx, r in enumerate(final_picks):
            bg = "#fffbeb" if watch_only else ("#ffffff" if idx % 2 == 0 else "#f8fafc")
            notice_tag = f'<br><span style="color:#b91c1c;font-size:10px;font-weight:700;">{r["注意股"]}</span>' if r["注意股"] != "正常" else ""
            exdiv_tag = f'<br><span style="color:#7c3aed;font-size:10px;font-weight:700;">{r["7日除權息預告"]}</span>' if r.get("7日除權息預告", "無") != "無" else ""
            tier_txt = r.get("倉位層級", "標準 1.0x")
            shares_txt = (
                f"0 (觀察)<br><span style='font-size:10px;color:#64748b;'>{tier_txt}</span>"
                if watch_only
                else f"{int(r['建議零股股數']):,} 股<br><span style='font-size:10px;color:#64748b;'>約 {int(r['預估投入(元)']):,} 元｜{tier_txt}</span>"
            )
            k_val = r.get("Kronos 7日預測(%)", "—")
            k_badge = r.get("Kronos AI判讀", "—")
            k_col = r.get("_kronos_color", "#64748b")
            k_txt = (
                f"<span style='color:{k_col};font-weight:700;'>{k_val:+.2f}%</span><br><span style='font-size:10px;color:{k_col};'>{k_badge}</span>"
                if isinstance(k_val, (int, float))
                else "<span style='color:#64748b;'>—</span>"
            )
            news_txt = str(r.get("近7日新聞", "近 7 日無顯著焦點新聞"))
            news_short = (news_txt[:85] + "…") if len(news_txt) > 85 else news_txt
            rows_html.append(
                f"""
                <tr style="background-color:{bg};">
                  <td style="padding:8px 4px; vertical-align:top;">
                    <strong style="font-size:11.5px;color:#0f172a;white-space:nowrap;">{r['代號']} {r['名稱']}</strong>
                    <span style="font-size:9.5px;color:#64748b;white-space:nowrap;">({r['市場']})</span><br>
                    <span style="font-size:9.5px;font-weight:700;color:#0f766e;">{r['訊號類型']}</span>{notice_tag}{exdiv_tag}
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10.5px;">
                    <strong style="font-size:11.5px;">{r['前日收盤']:.2f}</strong> <span style="font-size:9.5px;color:#dc2626;">{r['當日漲跌(%)']:+.2f}%</span><br>
                    <span style="font-weight:700;color:#b45309;">買 {r['可買進區間']}</span><br>
                    <span style="font-size:9.5px;color:#64748b;">&gt;{r['跳空放棄價']}不追</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10.5px;">
                    <span style="font-weight:700;color:#be123c;">利 {r['停利點']}</span><br>
                    <span style="font-weight:700;color:#16a34a;">損 {r['收盤硬停損(-10%)']}</span><br>
                    <span style="font-size:9.5px;color:#64748b;">{r['時間停損日']}</span>
                  </td>
                  <td style="padding:8px 4px; text-align:right; vertical-align:top; font-size:10px; color:#334155;">
                    {k_txt}<br>投信{int(r['投信5日(張)']):+,}<br><strong>{shares_txt}</strong>
                  </td>
                </tr>
                <tr style="background-color:{bg}; border-bottom:1px solid #cbd5e1;">
                  <td colspan="4" style="padding:3px 4px 8px 4px; font-size:10px; color:#475569; line-height:1.5;">
                    <strong>觸發：</strong>{r['觸發原因']}<br>
                    <strong>新聞：</strong>{news_short}
                  </td>
                </tr>
                """
            )
        table_body = "\n".join(rows_html)

    holdings_section_html = _build_holdings_overview_html(out_path)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head><meta charset="UTF-8"></head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans TC', sans-serif; background:#f1f5f9; padding:12px; margin:0;">
  <div style="max-width:680px; margin:0 auto; background:#ffffff; border-radius:12px; overflow:hidden; box-shadow:0 4px 12px rgba(15,23,42,0.08);">
    <div style="background:linear-gradient(135deg,#1e293b 0%,#0f766e 100%); color:#ffffff; padding:20px 22px;">
      <h2 style="margin:0 0 6px 0; font-size:19.5px;">⚡ 【{today_date_str}台股短期】v4.0 零股波段雷達（1～10 日）＆ 持股總覽</h2>
      <p style="margin:0; font-size:12px; color:#cbd5e1; line-height:1.5;">
        產生時間：{run_ts} ｜ 0050：{gate['latest_0050_date']}（{source_0050}）｜ 籌碼：{latest_twse_date} ｜ AI 輔助：{kronos_status}
      </p>
    </div>
{health_banner}
    <div style="padding:16px 26px; background:#f8fafc; border-bottom:1px solid #e2e8f0;">
      <div style="padding:12px 16px; background:#ffffff; border:1px solid #e2e8f0; border-left:6px solid {gate['gate_color']}; border-radius:6px; margin-bottom:12px;">
        <div style="font-size:16px; font-weight:700; color:{gate['gate_color']}; margin-bottom:4px;">{gate['gate_title']}</div>
        <div style="font-size:13px; color:#334155;">{gate['gate_note']}</div>
      </div>

      <div style="font-size:12px; font-weight:700; color:#334155; margin-bottom:8px;">
        🌃 盤前隔夜風控儀表板（夜盤 ≤ -1.5% 或費半／TSM ≤ -2.5% 自動暫緩開盤進場）
      </div>
      <table style="width:100%; border-collapse:separate; border-spacing:6px 6px; margin:0 -6px; table-layout:fixed;">
        <tr>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {tx_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">台指期全（近月日／夜盤）</div>
            <div style="font-size:12px; font-weight:700; color:{tx_color}; margin:3px 0;">{tx_title}</div>
            <div style="font-size:10.5px; color:#475569;">{tx_detail}</div>
          </td>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {sox_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">費城半導體 (^SOX)</div>
            <div style="font-size:12px; font-weight:700; color:{sox_color}; margin:3px 0;">{sox_title}</div>
            <div style="font-size:10.5px; color:#475569;">{sox_detail}</div>
          </td>
        </tr>
        <tr>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {tsm_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">台積電 ADR (TSM)</div>
            <div style="font-size:12px; font-weight:700; color:{tsm_color}; margin:3px 0;">{tsm_title}</div>
            <div style="font-size:10.5px; color:#475569;">{tsm_detail}</div>
          </td>
          <td style="width:50%; background:#ffffff; border:1px solid #e2e8f0; border-top:3px solid {vix_color}; border-radius:6px; padding:9px; vertical-align:top;">
            <div style="font-size:10.5px; color:#64748b;">恐慌情緒 (^VIX)</div>
            <div style="font-size:12px; font-weight:700; color:{vix_color}; margin:3px 0;">{vix_title}</div>
            <div style="font-size:10.5px; color:#475569;">{vix_detail}</div>
          </td>
        </tr>
      </table>
    </div>

    <div style="padding:14px 14px;">
      <div style="font-size:13.5px; font-weight:700; color:#0f172a; margin-bottom:8px;">
        🎯 今日盤前短線 Top {max_picks} 滿編訊號
      </div>
      <table style="width:100%; border-collapse:collapse; table-layout:fixed; font-size:11px; line-height:1.4;">
        <thead>
          <tr style="background:#e2e8f0; color:#1e293b;">
            <th style="width:28%; padding:7px 4px; text-align:left;">標的／訊號</th>
            <th style="width:26%; padding:7px 4px; text-align:right;">收盤／買進</th>
            <th style="width:22%; padding:7px 4px; text-align:right;">停利／停損</th>
            <th style="width:24%; padding:7px 4px; text-align:right;">AI／籌碼／股數</th>
          </tr>
        </thead>
        <tbody>
          {table_body}
        </tbody>
      </table>
      <div style="margin-top:8px; padding:8px 10px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; font-size:10.5px; color:#475569; line-height:1.6;">
        <strong>v4.0 10 年 PIT 實證正期望訊號定義（已淘汰負期望追價 B/C/K）：</strong><br>
        <strong>W2</strong> 強勢股近 5 日淺回檔（相對 0050 強勢 RS60 &gt; 0、Skip-5 動能 &gt; 10%、低乖離）<br>
        <strong>M2</strong> 風險調整 Skip-5 品質動能領頭羊（趨勢平滑度 R² ÷ 60 日波動率 ＋ 營收正成長）
      </div>
    </div>
{holdings_section_html}
    <div style="padding:14px 20px; background:#f1f5f9; border-top:1px solid #e2e8f0; font-size:11.5px; color:#475569; line-height:1.6;">
      <strong>盤前短線與持股風控鐵律（v4.0 放寬停損利＋去重複實證版｜已剔除土洋對作 {skipped_foreign_dump} 檔、當沖≥45% {skipped_daytrade} 檔、借券費率≥3% {skipped_lendfee} 檔、高相關 {skipped_corr} 檔）：</strong><br>
      1. <strong>兩段式動態倉位：</strong>0050 站穩月季線且波動 &lt; 18% 為滿倉（4 檔 × 2.5 萬）；守季線但破月線或波動 18%～25% 自動降為<strong>防禦半倉（4 檔 × 1.25 萬）</strong>；破季線或波動 ≥ 25%／隔夜重挫轉 0 股觀察，跳空逾 +3.0% 不追（{night_shift_label}）。<br>
      2. <strong>放寬停損利與移動停利：</strong>嚴守「收盤跌破 <strong>-10%</strong> 隔日開盤硬停損」；採「參考停利 <strong>+16%</strong>（3 ATR）＋ 帳面收盤漲逾 <strong>+12%</strong> 啟動、自收盤高點回撤 <strong>6%</strong> 移動停利」。<br>
      3. <strong>10 日 Top-10 續榜展期與大盤防禦：</strong>滿 <strong>10 個真實交易日</strong>若仍在合格前 10 名且大盤開放，免雙重稅費滑價續抱；若 0050 跌破季線 -1.5% 緩衝帶則觸發全面防禦出場。
    </div>
  </div>
</body>
</html>
"""
    return html_doc, cards
