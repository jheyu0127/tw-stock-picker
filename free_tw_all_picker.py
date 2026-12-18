import time
import math
import requests
import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# 1. 參數設定區
# ==========================================
TOP_N = 4                 # 最終選出幾檔股票
SHORTLIST_N = 50          # 第一階段挑出幾檔送給 yfinance 精算
BUDGET = 50000            # 總預算（新台幣），用於計算建議零股股數

# 動態停損 / 停利參數（依據 Vol60 調整，預設風報比 1:2）
SL_VOL_MULT = 1.5         # 停損標準差倍數（越大停損越寬）
SL_DAYS_SCALE = 5         # 換算為約 5 個交易日（一週）的波動尺度
SL_MIN_PCT = 0.05         # 停損下限：最少 5%
SL_MAX_PCT = 0.15         # 停損上限：最多 15%
TP_SL_RATIO = 2.0         # 停利 / 停損 風報比（2.0 代表停利距離是停損的 2 倍）

WEIGHTS = {
    "rev_yoy": 0.30,      # 最新月營收年增率 (%)
    "value": 0.25,        # 價值品質（低本益比 + 低股價淨值比）
    "price_mom": 0.25,    # 近 60 日價格動能
    "low_vol": 0.20,      # 近 60 日低波動度
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; TWAllStockPicker/1.0)"
}

# ==========================================
# 2. 通用工具函式（含自動重試）
# ==========================================
def fetch_json(url: str, retries: int = 3, delay: int = 5) -> pd.DataFrame:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            return pd.DataFrame(resp.json())
        except requests.RequestException as e:
            last_err = e
            print(f"  [重試 {attempt}/{retries}] 抓取失敗：{url} -> {e}")
            if attempt < retries:
                time.sleep(delay)
    raise last_err

def to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce"
    )

def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"找不到預期欄位 {candidates}，目前欄位為：{list(df.columns)}")

# ==========================================
# 3. 讀取上市（TWSE）資料
# ==========================================
print("1/4 正在讀取上市（TWSE）開放資料...")
twse_base = "https://openapi.twse.com.tw/v1"

df_twse_p = fetch_json(f"{twse_base}/exchangeReport/STOCK_DAY_ALL")
df_twse_v = fetch_json(f"{twse_base}/exchangeReport/BWIBBU_ALL")
df_twse_r = fetch_json(f"{twse_base}/opendata/t187ap05_L")

twse_p = pd.DataFrame({
    "Code": df_twse_p["Code"].astype(str).str.strip(),
    "Name": df_twse_p["Name"].astype(str).str.strip(),
    "Close": to_num(df_twse_p["ClosingPrice"]),
    "TradeVolume": to_num(df_twse_p["TradeVolume"]),
    "Market": "上市",
    "Suffix": ".TW",
})
twse_p = twse_p[twse_p["Code"].str.fullmatch(r"\d{4}", na=False)]

twse_v = pd.DataFrame({
    "Code": df_twse_v["Code"].astype(str).str.strip(),
    "PEratio": to_num(df_twse_v["PEratio"]),
    "DividendYield": to_num(df_twse_v["DividendYield"]),
    "PBratio": to_num(df_twse_v["PBratio"]),
})

twse_r = pd.DataFrame({
    "Code": df_twse_r[find_col(df_twse_r, ["公司代號", "SecuritiesCompanyCode"])].astype(str).str.strip(),
    "RevYoY": to_num(df_twse_r[find_col(df_twse_r, ["營業收入-去年同月增減(%)"])]),
})

twse_all = twse_p.merge(twse_v, on="Code", how="inner").merge(twse_r, on="Code", how="inner")

# ==========================================
# 4. 讀取上櫃（TPEx）資料（含容錯降級）
# ==========================================
print("2/4 正在讀取上櫃（TPEx）開放資料...")
tpex_base = "https://www.tpex.org.tw/openapi/v1"
tpex_all = pd.DataFrame()
tpex_status = "正常"

try:
    df_tpex_p = fetch_json(f"{tpex_base}/tpex_mainboard_daily_close_quotes")
    df_tpex_v = fetch_json(f"{tpex_base}/tpex_mainboard_peratio_analysis")
    df_tpex_r = fetch_json(f"{tpex_base}/mopsfin_t187ap05_O")

    tpex_p = pd.DataFrame({
        "Code": df_tpex_p[find_col(df_tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
        "Name": df_tpex_p[find_col(df_tpex_p, ["CompanyName", "Name"])].astype(str).str.strip(),
        "Close": to_num(df_tpex_p[find_col(df_tpex_p, ["Close", "ClosingPrice"])]),
        "TradeVolume": to_num(df_tpex_p[find_col(df_tpex_p, ["TradingShares", "TradeVolume"])]),
        "Market": "上櫃",
        "Suffix": ".TWO",
    })
    tpex_p = tpex_p[tpex_p["Code"].str.fullmatch(r"\d{4}", na=False)]

    tpex_v = pd.DataFrame({
        "Code": df_tpex_v[find_col(df_tpex_v, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
        "PEratio": to_num(df_tpex_v[find_col(df_tpex_v, ["PriceEarningRatio", "PEratio"])]),
        "DividendYield": to_num(df_tpex_v[find_col(df_tpex_v, ["YieldRatio", "DividendYield"])]),
        "PBratio": to_num(df_tpex_v[find_col(df_tpex_v, ["PriceBookRatio", "PBratio"])]),
    })

    tpex_r = pd.DataFrame({
        "Code": df_tpex_r[find_col(df_tpex_r, ["公司代號", "SecuritiesCompanyCode"])].astype(str).str.strip(),
        "RevYoY": to_num(df_tpex_r[find_col(df_tpex_r, ["營業收入-去年同月增減(%)"])]),
    })

    tpex_all = tpex_p.merge(tpex_v, on="Code", how="inner").merge(tpex_r, on="Code", how="inner")
except Exception as e:
    tpex_status = f"暫時無法連線（已略過上櫃，僅篩選上市）: {e}"
    print(f"警告：{tpex_status}")

# ==========================================
# 5. 合併股票池並執行第一階段快篩
# ==========================================
all_stocks = pd.concat([twse_all, tpex_all], ignore_index=True)

filtered = all_stocks[
    (all_stocks["TradeVolume"] > 300_000)
    & (all_stocks["Close"] >= 15) & (all_stocks["Close"] <= 1000)
    & (all_stocks["PEratio"] > 0) & (all_stocks["PEratio"] < 40)
    & (all_stocks["RevYoY"] > 0)
].copy()

filtered["rank_rev"] = filtered["RevYoY"].rank(pct=True)
filtered["rank_pe"] = (-filtered["PEratio"]).rank(pct=True)
filtered["rank_pb"] = (-filtered["PBratio"]).rank(pct=True)
filtered["rank_value"] = (filtered["rank_pe"] + filtered["rank_pb"]) / 2

filtered["pre_score"] = 0.55 * filtered["rank_rev"] + 0.45 * filtered["rank_value"]
shortlist = filtered.sort_values("pre_score", ascending=False).head(SHORTLIST_N).copy()

n_twse = (shortlist["Market"] == "上市").sum()
n_tpex = (shortlist["Market"] == "上櫃").sum()
print(f"3/4 初篩完成（共 {len(filtered)} 檔合格），取前 {len(shortlist)} 檔（上市 {n_twse} / 上櫃 {n_tpex}）抓取 yfinance 歷史價...")

# ==========================================
# 6. 用 yfinance 抓取候選股歷史日 K
# ==========================================
mom_list = []
vol_list = []

for _, row in shortlist.iterrows():
    ticker = f"{row['Code']}{row['Suffix']}"
    try:
        hist = yf.download(ticker, period="4mo", progress=False, auto_adjust=True)
        if hist.empty or len(hist) < 62:
            mom_list.append(np.nan)
            vol_list.append(np.nan)
            continue

        close_s = hist["Close"].iloc[:, 0] if isinstance(hist["Close"], pd.DataFrame) else hist["Close"]
        close_s = close_s.dropna()

        if len(close_s) < 62:
            mom_list.append(np.nan)
            vol_list.append(np.nan)
            continue

        mom_60 = close_s.iloc[-1] / close_s.iloc[-61] - 1
        std_60 = close_s.pct_change().tail(60).std()

        mom_list.append(float(mom_60))
        vol_list.append(float(std_60))
    except Exception:
        mom_list.append(np.nan)
        vol_list.append(np.nan)
    time.sleep(0.1)

shortlist["Mom60"] = mom_list
shortlist["Vol60"] = vol_list
shortlist = shortlist.dropna(subset=["Mom60", "Vol60"]).copy()

# ==========================================
# 7. 第二階段綜合評分、動態停損停利與輸出報表
# ==========================================
shortlist["rank_mom"] = shortlist["Mom60"].rank(pct=True)
shortlist["rank_low_vol"] = (-shortlist["Vol60"]).rank(pct=True)

shortlist["FinalScore"] = (
    WEIGHTS["rev_yoy"] * shortlist["rank_rev"]
    + WEIGHTS["value"] * shortlist["rank_value"]
    + WEIGHTS["price_mom"] * shortlist["rank_mom"]
    + WEIGHTS["low_vol"] * shortlist["rank_low_vol"]
)

top_picks = shortlist.sort_values("FinalScore", ascending=False).head(TOP_N).copy()
per_stock_budget = BUDGET / TOP_N

# 計算動態停損與停利比例（依 Vol60 波動率調整並限制在上下限內）
top_picks["SL_pct"] = (top_picks["Vol60"] * math.sqrt(SL_DAYS_SCALE) * SL_VOL_MULT).clip(SL_MIN_PCT, SL_MAX_PCT)
top_picks["TP_pct"] = top_picks["SL_pct"] * TP_SL_RATIO

top_picks["動態停損價"] = (top_picks["Close"] * (1 - top_picks["SL_pct"])).round(2)
top_picks["動態停利價"] = (top_picks["Close"] * (1 + top_picks["TP_pct"])).round(2)
top_picks["停損幅度(%)"] = (top_picks["SL_pct"] * 100).round(1)
top_picks["停利幅度(%)"] = (top_picks["TP_pct"] * 100).round(1)

top_picks["建議零股股數"] = (per_stock_budget // top_picks["Close"]).astype(int)
top_picks["預估金額(元)"] = (top_picks["建議零股股數"] * top_picks["Close"]).round(0).astype(int)
top_picks["營收YoY(%)"] = top_picks["RevYoY"].round(1)
top_picks["60日動能(%)"] = (top_picks["Mom60"] * 100).round(1)
top_picks["綜合評分"] = top_picks["FinalScore"].round(4)

output_cols = [
    "Market", "Code", "Name", "Close",
    "動態停損價", "停損幅度(%)", "動態停利價", "停利幅度(%)",
    "PEratio", "營收YoY(%)", "60日動能(%)", "綜合評分",
    "建議零股股數", "預估金額(元)"
]

rename_map = {
    "Market": "市場",
    "Code": "代號",
    "Name": "名稱",
    "Close": "收盤價",
    "PEratio": "本益比",
}

display_df = top_picks[output_cols].rename(columns=rename_map)

print("\n4/4 === 最新免費版台股選股清單（含 Vol60 動態停損/停利）===")
print(f"上櫃資料狀態: {tpex_status}")
print(f"總預算: {BUDGET:,} 元 | 每檔配置: {per_stock_budget:,.0f} 元")
print(display_df.to_string(index=False))

# 1. 匯出 CSV
display_df.to_csv("tw_all_free_picks.csv", index=False, encoding="utf-8-sig")

# 2. 產生 HTML 表格 Email 內文
rows_html = ""
for idx, (_, row) in enumerate(display_df.iterrows()):
    bg_color = "#ffffff" if idx % 2 == 0 else "#f8fafc"
    mom_val = row["60日動能(%)"]
    mom_color = "#dc2626" if mom_val > 0 else ("#16a34a" if mom_val < 0 else "#334155")
    rev_val = row["營收YoY(%)"]
    rev_color = "#dc2626" if rev_val > 0 else "#334155"

    rows_html += f"""
      <tr style="background-color: {bg_color}; border-bottom: 1px solid #e2e8f0;">
        <td style="padding: 10px 8px; text-align: center; color: #475569; font-size: 13px;">{row['市場']}</td>
        <td style="padding: 10px 8px; text-align: center; font-weight: 600; color: #0f172a;">{row['代號']}</td>
        <td style="padding: 10px 8px; text-align: left; font-weight: 600; color: #0f172a;">{row['名稱']}</td>
        <td style="padding: 10px 8px; text-align: right; font-weight: 600;">{row['收盤價']:.2f}</td>
        <td style="padding: 10px 8px; text-align: right; color: #16a34a; font-weight: 600;">
          {row['動態停損價']:.2f}<br><span style="font-size: 11px; font-weight: 400;">(-{row['停損幅度(%)']:.1f}%)</span>
        </td>
        <td style="padding: 10px 8px; text-align: right; color: #dc2626; font-weight: 600;">
          {row['動態停利價']:.2f}<br><span style="font-size: 11px; font-weight: 400;">(+{row['停利幅度(%)']:.1f}%)</span>
        </td>
        <td style="padding: 10px 8px; text-align: right; color: {rev_color}; font-weight: 600;">{rev_val:+.1f}%</td>
        <td style="padding: 10px 8px; text-align: right; color: {mom_color}; font-weight: 600;">{mom_val:+.1f}%</td>
        <td style="padding: 10px 8px; text-align: right; color: #2563eb; font-weight: 600;">{row['綜合評分']:.3f}</td>
        <td style="padding: 10px 8px; text-align: right; font-weight: 700; color: #0f172a;">{int(row['建議零股股數'])} 股</td>
        <td style="padding: 10px 8px; text-align: right; color: #334155;">{int(row['預估金額(元)']):,} 元</td>
      </tr>
    """

html_content = f"""
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Sans TC', sans-serif; background-color: #f1f5f9; padding: 20px; margin: 0;">
  <div style="max-width: 860px; margin: 0 auto; background-color: #ffffff; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);">
    
    <!-- 標題區塊 -->
    <div style="background-color: #1e293b; color: #ffffff; padding: 20px 24px;">
      <h2 style="margin: 0 0 6px 0; font-size: 20px;">📊 每月台股選股通知｜Top {TOP_N} 零股清單</h2>
      <p style="margin: 0; font-size: 13px; color: #cbd5e1;">
        策略：上市櫃四因子排名（營收 30% ／ 價值 25% ／ 動能 25% ／ 低波動 20%）＋ Vol60 動態停損停利（風報比 1:{int(TP_SL_RATIO)}）
      </p>
    </div>

    <!-- 摘要資訊列 -->
    <div style="padding: 16px 24px; background-color: #f8fafc; border-bottom: 1px solid #e2e8f0; font-size: 14px; color: #334155;">
      <strong>總預算：</strong>{BUDGET:,} 元 &nbsp;|&nbsp;
      <strong>每檔配置：</strong>{per_stock_budget:,.0f} 元 &nbsp;|&nbsp;
      <strong>停損區間：</strong>{int(SL_MIN_PCT*100)}%～{int(SL_MAX_PCT*100)}% &nbsp;|&nbsp;
      <strong>上櫃狀態：</strong>{tpex_status}
    </div>

    <!-- 選股表格（手機可左右滑動） -->
    <div style="padding: 20px 24px; overflow-x: auto;">
      <table style="width: 100%; border-collapse: collapse; min-width: 720px; font-size: 14px;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b; font-size: 13px;">
            <th style="padding: 10px 8px; text-align: center;">市場</th>
            <th style="padding: 10px 8px; text-align: center;">代號</th>
            <th style="padding: 10px 8px; text-align: left;">名稱</th>
            <th style="padding: 10px 8px; text-align: right;">收盤價</th>
            <th style="padding: 10px 8px; text-align: right;">動態停損</th>
            <th style="padding: 10px 8px; text-align: right;">動態停利</th>
            <th style="padding: 10px 8px; text-align: right;">營收YoY</th>
            <th style="padding: 10px 8px; text-align: right;">60日動能</th>
            <th style="padding: 10px 8px; text-align: right;">綜合評分</th>
            <th style="padding: 10px 8px; text-align: right;">建議股數</th>
            <th style="padding: 10px 8px; text-align: right;">預估金額</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>

    <!-- 頁尾 -->
    <div style="padding: 14px 24px; background-color: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 12px; color: #64748b; text-align: center;">
      此信件由 GitHub Actions 自動排程寄出，隨信已附上完整 CSV 檔案（tw_all_free_picks.csv）。停損停利價係依最新收盤價與 Vol60 波動率推算，實際下單請依成交價微調。
    </div>
  </div>
</body>
</html>
"""

with open("report.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("\n已匯出至 tw_all_free_picks.csv 與 report.html")
