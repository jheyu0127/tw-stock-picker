"""長線雙引擎 HTML 週報渲染器（core/long_term_report.py｜v4.5）。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from core.config import format_tw_price, now_tw
from core.health import DataIssue, render_health_banner_html


def render_long_term_html_report(
    display_df: pd.DataFrame,
    regime: dict[str, Any],
    market_info: dict[str, Any],
    sat_filter_note: str,
    stats: dict[str, Any],
    *,
    total_budget: int = 100000,
    top_n: int = 4,
    leader_pool_size: int = 180,
    rank_buffer_hold_n: int = 10,
    switch_hyst_pct: float = 0.015,
    rebalance_min_delta_twd: int = 3000,
    long_term_holdings_file: str = "long_term_holdings.csv",
    ai_brief_html: str | None = None,
    rebalance_plan: dict[str, Any] | None = None,
    health_issues: list[DataIssue] | list[dict[str, Any]] | None = None,
) -> str:
    """產生 HTML 雙引擎專業週報 v4.5（含資料健康度／缺漏警示區塊）。"""
    current_tw = now_tw()
    run_date = current_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

    if 14 <= current_tw.day <= 20:
        week_badge_bg = "#fef3c7"
        week_badge_border = "#f59e0b"
        week_badge_fg = "#92400e"
        week_badge_text = (
            f"🔄【本月換股週｜月營收已全數公告】請依下方清單執行月頻再平衡；"
            f"舊持股仍在合格前 {rank_buffer_hold_n} 名優先續抱、差額 &lt; {rebalance_min_delta_twd:,} 元免動省摩擦。"
        )
    else:
        week_badge_bg = "#e0f2fe"
        week_badge_border = "#0284c7"
        week_badge_fg = "#075985"
        week_badge_text = (
            f"🛡️【每週例行巡檢週】本月原則續抱原持股降摩擦；"
            f"僅在上方「0050 主開關跨過 ±{switch_hyst_pct * 100:.1f}% 遲滯帶變檔」或「個股收盤跌破 20% 災難底線」時調整。"
        )

    health_banner = render_health_banner_html(
        health_issues or [],
        title="⚠️ 長線週報資料缺漏／降級警示（請先確認以下異常）",
    )

    ref_notes_html = "".join(
        f'<li style="margin: 4px 0; color: #334155;">{msg}</li>' for msg in regime["ref_notes"]
    )

    rows_html = ""
    for idx, row in display_df.iterrows():
        role = str(row["部位角色"])
        if role.startswith("核心"):
            bg_color = "#eff6ff"
            role_bg, role_fg = "#1d4ed8", "#ffffff"
        elif role.startswith("觀察"):
            bg_color = "#fffbeb"
            role_bg, role_fg = "#b45309", "#ffffff"
        elif role.startswith("現金"):
            bg_color = "#f8fafc"
            role_bg, role_fg = "#64748b", "#ffffff"
        else:
            bg_color = "#ffffff" if int(idx) % 2 == 0 else "#fcfcfd"
            role_bg, role_fg = "#0f766e", "#ffffff"

        flag_str = str(row.get("風險標記", "正常"))
        flag_badge = (
            f'<br><span style="font-size: 10px; color: #b91c1c; font-weight: 700;">{flag_str}</span>'
            if flag_str not in ("正常", "—", "")
            else ""
        )

        px_str = f"{row['收盤價']:.2f}" if row["代號"] != "TWD" else "—"
        if isinstance(row["建議買進價"], (int, float)):
            is_etf_row = row["市場"] == "ETF"
            bp_str = format_tw_price(float(row["建議買進價"]), is_etf=is_etf_row)
            bz_str = str(row["建議買進區間"])
            buy_cell_html = f'{bp_str}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{bz_str}</span>'
        else:
            buy_cell_html = "—"

        if isinstance(row["建議賣出價"], (int, float)):
            sp_str = format_tw_price(float(row["建議賣出價"]), is_etf=False)
            sz_str = str(row["建議賣出區間"])
            sell_cell_html = f'{sp_str}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{sz_str}</span>'
        elif row["建議賣出價"] not in ("—", "", None):
            sell_cell_html = f'{row["建議賣出價"]}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{row["建議賣出區間"]}</span>'
        else:
            sell_cell_html = "—"

        ma60_str = f"{row['季線(60MA)']:.2f}" if isinstance(row["季線(60MA)"], (int, float)) else str(row["季線(60MA)"])

        yoy_str = f"{row['營收YoY(%)']:+.1f}%" if isinstance(row["營收YoY(%)"], (int, float)) else "—"
        cum_str = f"累計{row['累計YoY(%)']:+.1f}%" if isinstance(row["累計YoY(%)"], (int, float)) else ""
        m60_str = f"{row['60日漲幅(%)']:+.1f}%" if isinstance(row["60日漲幅(%)"], (int, float)) else "—"
        m120_str = f"半年{row['120日漲幅(%)']:+.1f}%" if isinstance(row["120日漲幅(%)"], (int, float)) else ""

        if isinstance(row["投信5日買超(張)"], (int, float)):
            t5 = int(row["投信5日買超(張)"])
            f5 = int(row["外資5日買超(張)"]) if isinstance(row.get("外資5日買超(張)"), (int, float)) else 0
            tdays = int(row["投信5日買超天數"]) if isinstance(row["投信5日買超天數"], (int, float)) else 0
            b400 = row.get("400張大戶(%)", "—")
            b400_part = f'<br><span style="font-size: 10px; color: #0f766e; font-weight: 600;">400張大戶 {b400:.1f}%</span>' if isinstance(b400, (int, float)) else ""
            trust_str = f'投信{t5:+,}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">外資{f5:+,}｜買{tdays}天</span>{b400_part}'
        else:
            trust_str = "—"

        score_str = f"{row['綜合評分']:.3f}" if isinstance(row["綜合評分"], (int, float)) else str(row["綜合評分"])
        shares_str = (
            f"{int(row['建議零股股數']):,} 股"
            if (row["代號"] != "TWD" and not role.startswith("觀察"))
            else ("0 (觀察)" if role.startswith("觀察") else "—")
        )

        name_wrap = "white-space: nowrap;" if row["代號"] != "TWD" else "white-space: normal;"
        disp_name = "避險現金" if row["代號"] == "TWD" else row["名稱"]
        rows_html += f"""
      <tr style="background-color: {bg_color}; border-bottom: 1px solid #e2e8f0;">
        <td style="padding: 8px 4px; text-align: left; vertical-align: top;">
          <span style="display: inline-block; padding: 2px 5px; border-radius: 4px; background-color: {role_bg}; color: {role_fg}; font-size: 9.5px; font-weight: 700;">{role}</span><br>
          <span style="font-weight: 700; color: #0f172a; font-size: 11.5px; {name_wrap}">{row['代號']} {disp_name}</span>
          <span style="font-size: 9.5px; color: #64748b; white-space: nowrap;">({row['市場']})</span>{flag_badge}
        </td>
        <td style="padding: 8px 4px; text-align: right; vertical-align: top; font-size: 10.5px; color: #0f172a;">
          <strong style="font-size: 11.5px;">{px_str}</strong> <span style="font-size: 9.5px; color: #64748b;">(季{ma60_str})</span><br>
          <span style="color: #b45309; font-weight: 700;">買 {buy_cell_html}</span><br>
          <span style="color: #be123c; font-weight: 700; font-size: 9.5px;">賣 {sell_cell_html}</span>
        </td>
        <td style="padding: 8px 4px; text-align: right; vertical-align: top; font-size: 10px; color: #334155;">
          <span style="color: #dc2626; font-weight: 600;">營{yoy_str}</span> <span style="color: #64748b;">({cum_str})</span><br>
          <span style="color: #0369a1; font-weight: 600;">60日{m60_str}｜{m120_str}</span><br>
          {trust_str}
        </td>
        <td style="padding: 8px 4px; text-align: right; vertical-align: top; font-size: 10.5px; color: #0f172a;">
          <span style="color: #2563eb; font-weight: 700;">{score_str}</span><br>
          <strong>{shares_str}</strong><br>
          <span style="font-size: 9.5px; color: #475569;">{int(row['預估投入(元)']):,}元</span>
        </td>
      </tr>
    """

    cards = regime["macro_cards"]
    rebal_section = ""
    if rebalance_plan and rebalance_plan.get("has_holdings"):
        rb_rows_html = ""
        for rr in rebalance_plan["rows"]:
            pnl_v = rr["淨損益(元)"]
            ret_v = rr["報酬率(%)"]
            if isinstance(pnl_v, (int, float)) and isinstance(ret_v, (int, float)):
                p_col = "#dc2626" if pnl_v > 0 else ("#16a34a" if pnl_v < 0 else "#475569")
                pnl_cell = f"<span style='color:{p_col};font-weight:700;'>{pnl_v:+,} 元<br><span style='font-size:10px;'>{ret_v:+.2f}%</span></span>"
            else:
                pnl_cell = "—"
            rb_rows_html += f"""
            <tr style="background-color:{rr['_bg']}; border-bottom:1px solid #e2e8f0;">
              <td style="padding:8px 6px; vertical-align:top;">
                <span style="font-size:10px; color:#64748b; font-weight:700;">{rr['類型']}</span><br>
                <strong style="color:#0f172a;">{rr['代號']} {rr['名稱']}</strong>
              </td>
              <td style="padding:8px 6px; text-align:right; vertical-align:top;">
                現有 <strong>{rr['現有股數']:,}</strong> 股<br>
                <span style="font-size:10px; color:#64748b;">目標 {rr['目標股數']:,} 股</span>
              </td>
              <td style="padding:8px 6px; text-align:right; vertical-align:top;">
                均 {rr['買進均價']}<br>
                <strong style="color:#0f172a;">現 {rr['最新收盤']}</strong>
              </td>
              <td style="padding:8px 6px; text-align:right; vertical-align:top;">{pnl_cell}</td>
              <td style="padding:8px 6px; vertical-align:top; font-size:11px; font-weight:700; color:{rr['_color']}; line-height:1.45;">{rr['建議操作']}</td>
            </tr>
            """
        tot_p = rebalance_plan["total_pnl"]
        tot_r = rebalance_plan["total_ret_pct"]
        tot_col = "#dc2626" if tot_p > 0 else ("#16a34a" if tot_p < 0 else "#334155")
        rebal_section = f"""
    <!-- 我的長線持股再平衡操作清單 -->
    <div style="padding: 18px 20px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 13.5px; font-weight: 700; color: #0f172a; margin-bottom: 8px; line-height:1.5;">
        📋 長線持股現況<br>
        <span style="font-size:11.5px; color:#475569; font-weight:400;">投入 {rebalance_plan['total_cost']:,} 元 → 淨值 {rebalance_plan['total_value']:,} 元｜淨損益 <span style="color:{tot_col}; font-weight:700;">{tot_p:+,} 元 ({tot_r:+.2f}%)</span></span>
      </div>
      <table style="width: 100%; border-collapse: collapse; font-size: 11.5px; background: #ffffff;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="padding: 8px 6px; text-align: left;">標的</th>
            <th style="padding: 8px 6px; text-align: right;">股數</th>
            <th style="padding: 8px 6px; text-align: right;">價位</th>
            <th style="padding: 8px 6px; text-align: right;">損益</th>
            <th style="padding: 8px 6px; text-align: left;">建議動作</th>
          </tr>
        </thead>
        <tbody>
          {rb_rows_html}
        </tbody>
      </table>
    </div>
"""
    else:
        rebal_section = f"""
    <div style="padding: 12px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 12px; color: #475569;">
      📋 <strong>長線持股再平衡模組已就緒：</strong>目前 <code>{long_term_holdings_file}</code> 尚無持股紀錄；日後買進 0050 或衛星龍頭後填入該檔，每週報將自動計算淨損益、20% 災難底線與精準加減碼股數。
    </div>
"""

    ai_section = ""
    if ai_brief_html:
        ai_section = f"""
    <!-- AI_BRIEF_START -->
    <div style="padding: 18px 26px; background-color: #fefce8; border-top: 1px solid #fde68a;">
      <div style="font-size: 14px; font-weight: 700; color: #854d0e; margin-bottom: 8px;">
        🤖 Antigravity AI 質化研究與風險雷達（輔助參考，嚴守上方量化紀律）
      </div>
      <div style="font-size: 13px; color: #334155; line-height: 1.7; background: #ffffff; border: 1px solid #fde68a; border-radius: 6px; padding: 14px 16px;">
        {ai_brief_html}
      </div>
    </div>
    <!-- AI_BRIEF_END -->
"""

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Sans TC', sans-serif; background-color: #f1f5f9; padding: 12px; margin: 0;">
  <div style="max-width: 680px; margin: 0 auto; background-color: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);">

    <!-- 頂部標題 -->
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); color: #ffffff; padding: 20px 22px;">
      <h2 style="margin: 0 0 6px 0; font-size: 19.5px;">📊 台股雙引擎量化週報 v4.5｜50% 0050 遲滯擇時 ＋ 50% Skip-5 動能營收龍頭 Top {top_n}</h2>
      <p style="margin: 0; font-size: 12px; color: #cbd5e1; line-height: 1.5;">
        產生時間：{run_date} &nbsp;|&nbsp; 總預算：{total_budget:,} 元 &nbsp;|&nbsp; 市值 Top {leader_pool_size} × Skip-5 動能60%(含R²)／營收40% × 前{rank_buffer_hold_n}名緩衝
      </p>
    </div>
{health_banner}
    <!-- 換股週 vs 巡檢週 提示條 -->
    <div style="padding: 12px 26px; background-color: {week_badge_bg}; border-bottom: 2px solid {week_badge_border}; color: {week_badge_fg}; font-size: 13px; font-weight: 700;">
      {week_badge_text}
    </div>

    <!-- 0050 主控開關區塊 -->
    <div style="padding: 18px 26px; background-color: #f8fafc; border-bottom: 1px solid #e2e8f0;">
      <div style="padding: 14px 18px; background-color: #ffffff; border: 1px solid #e2e8f0; border-left: 6px solid {regime['switch_color']}; border-radius: 6px;">
        <div style="font-size: 17px; font-weight: 700; color: {regime['switch_color']}; margin-bottom: 6px;">
          {regime['switch_title']}
        </div>
        <div style="font-size: 13px; color: #334155; line-height: 1.6;">
          <strong>判定依據：</strong>{regime['switch_reason']}<br>
          <strong>操作指令：</strong>{regime['switch_action']}<br>
          <strong>0050 均線位階：</strong>現價 <strong>{regime['p0']:.2f}</strong> ｜ 月線(20MA) {regime['ma20_0']:.2f} ｜ 季線(60MA) {regime['ma60_0']:.2f} ｜ 半年線(120MA) {regime['ma120_0']:.2f}<br>
          <strong>本期實際試算：</strong>建議投入 <strong>{stats['total_invested']:,} 元（{stats['actual_invest_pct']}%）</strong> ｜ 保留現金 <strong>{stats['cash_reserve']:,} 元</strong>
        </div>
      </div>
    </div>

    <!-- 投資組合配置主表格 -->
    <div style="padding: 16px 14px;">
      <div style="font-size: 13.5px; font-weight: 700; color: #0f172a; margin-bottom: 10px;">
        📌 本期目標配置、觀察名單
      </div>
      <table style="width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 11px; line-height: 1.4;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="width: 28%; padding: 7px 4px; text-align: left;">角色／標的</th>
            <th style="width: 26%; padding: 7px 4px; text-align: right;">收盤／買賣</th>
            <th style="width: 28%; padding: 7px 4px; text-align: right;">營收／動能／籌碼</th>
            <th style="width: 18%; padding: 7px 4px; text-align: right;">評分／股數</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
      <div style="margin-top: 10px; font-size: 12px; color: #475569;">
        • 衛星選股狀態：{sat_filter_note}
      </div>
    </div>
{rebal_section}{ai_section}
    <!-- 輔助總經儀表板（僅供參考，不干擾 0050 主開關） -->
    <div style="padding: 16px 26px 20px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 13px; font-weight: 700; color: #334155; margin-bottom: 10px;">
        🧭 輔助總經與市場情緒儀表板（僅供人工參考，不干擾上方 0050 主控開關）
      </div>
      <table style="width: 100%; border-collapse: separate; border-spacing: 6px 6px; margin: 0 -6px; table-layout: fixed;">
        <tr>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['breadth']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">台股內部寬度</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['breadth']['color']}; margin: 3px 0;">{cards['breadth']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['breadth']['detail']}</div>
          </td>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['fx']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">外資熱錢 (台幣)</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['fx']['color']}; margin: 3px 0;">{cards['fx']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['fx']['detail']}</div>
          </td>
        </tr>
        <tr>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['us_tech']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">美股科技 (費半/TSM)</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['us_tech']['color']}; margin: 3px 0;">{cards['us_tech']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['us_tech']['detail']}</div>
          </td>
          <td style="width: 50%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {cards['risk']['color']}; border-radius: 6px; padding: 9px; vertical-align: top;">
            <div style="font-size: 10.5px; color: #64748b;">風險情緒 (VIX/美債)</div>
            <div style="font-size: 12px; font-weight: 700; color: {cards['risk']['color']}; margin: 3px 0;">{cards['risk']['title']}</div>
            <div style="font-size: 10.5px; color: #475569;">{cards['risk']['detail']}</div>
          </td>
        </tr>
      </table>

      <div style="margin-top: 12px; padding: 10px 14px; background-color: #ffffff; border: 1px dashed #cbd5e1; border-radius: 6px; font-size: 12px;">
        <ul style="margin: 2px 0 2px 18px; padding: 0;">
          {ref_notes_html}
        </ul>
      </div>
    </div>

    <!-- 實戰操作鐵律與資料同步狀態頁尾 -->
    <div style="padding: 14px 20px; background-color: #f1f5f9; border-top: 1px solid #e2e8f0; font-size: 11.5px; color: #475569; line-height: 1.6;">
      <strong>v4.5 去過度擬合執行紀律（10 年三大空頭動態入池＋2027+ 鎖定樣本外驗證）：</strong><br>
      1. <strong>遲滯擇時與 Skip-5 雙因子評分：</strong>0050 主開關設 ±{switch_hyst_pct * 100:.1f}% 遲滯帶防盤整洗盤；衛星採 <strong>60% Skip-5 品質動能（含 25% R² 趨勢平滑度）＋ 40% 持續月營收</strong> 排序，舊持股居前 {rank_buffer_hold_n} 名續抱、僅設 20% 災難底線隔日出場。<br>
      2. <strong>買賣區間與品質防雷：</strong>自動剔除處置股、本業虧損（EPS／營益率 ≤ 0）與極端融資失控股；買進價依月線乖離與 ATR 換算，賣出區間對應季線過熱乖離（+35%～+50%）供分批減碼參考。<br>
      3. <strong>資料狀態：</strong>TWSE 籌碼 {market_info['latest_twse_date']}（{market_info['chip_days_count']}日累計）｜0050 報價 {regime['yf_latest_date']}（{regime['source_0050']}）｜上櫃：{market_info['tpex_status']}
    </div>
  </div>
</body>
</html>
"""
