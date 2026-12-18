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
SL_VOL_MULT = 1.5         # 停損標準差倍數
SL_DAYS_SCALE = 5         # 換算為約 5 個交易日（一週）的波動尺度
SL_MIN_PCT = 0.05         # 停損下限：最少 5%
SL_MAX_PCT = 0.15         # 停損上限：最多 15%
TP_SL_RATIO = 2.0         # 停利 / 停損 風報比

# 過熱保護：股價高於 20 日均線超過此比例視為短線過熱，避免追高
MAX_BIAS_20 = 0.15        # 15%

# 六因子權重（總和 1.0）
WEIGHTS = {
    "rev_accel": 0.25,    # 營收加速（YoY + MoM）
    "value": 0.20,        # 價值與殖利率（低PE + 低PB + 高殖利率）
    "rs_mom": 0.20,       # 相對大盤強弱動能（跑贏 0050）
    "vol_surge": 0.10,    # 量能推升（5日均量 / 20日均量）
    "low_vol": 0.10,      # 近 60 日低波動度
    "chip": 0.15,         # 法人籌碼（投信買超比 + 外資買超比）
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; TWAllStockPicker/2.1)"
}

# ==========================================
# 2. 通用工具函式（含自動重試）
# ==========================================
def fetch_json(url: str, retries: int = 3, delay: int = 5):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            return resp.json()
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

def get_close_series(ticker: str, period: str = "5mo") -> pd.Series:
    hist = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if hist.empty:
        return pd.Series(dtype=float)
    s = hist["Close"].iloc[:, 0] if isinstance(hist["Close"], pd.DataFrame) else hist["Close"]
    return s.dropna()

# ==========================================
# 3. 總經儀表板：0050 季線、費城半導體 (^SOX)、VIX 恐慌指數
# ==========================================
print("0/4 正在抓取總經儀表板（0050.TW / ^SOX / ^VIX）...")

# 3-1. 0050.TW 季線
tw_title = "無法取得"
tw_detail = "請自行留意大盤位階"
tw_color = "#64748b"
market_advice = "建議配置比例：100%"
eff_budget = BUDGET
mom_60_0050 = 0.0

try:
    c0050 = get_close_series("0050.TW", "5mo")
    if len(c0050) >= 61:
        last_0050 = float(c0050.iloc[-1])
        ma60_0050 = float(c0050.tail(60).mean())
        bias_0050 = (last_0050 / ma60_0050 - 1) * 100
        mom_60_0050 = float(c0050.iloc[-1] / c0050.iloc[-61] - 1)
        if last_0050 >= ma60_0050:
            tw_title = "🟢 多頭（站上季線）"
            tw_detail = f"收盤 {last_0050:.2f}｜季線 {ma60_0050:.2f}（{bias_0050:+.1f}%）"
            tw_color = "#dc2626"
            market_advice = "建議配置：100%（依原定預算投入）"
            eff_budget = BUDGET
        else:
            tw_title = "🔴 警戒（跌破季線）"
            tw_detail = f"收盤 {last_0050:.2f}｜季線 {ma60_0050:.2f}（{bias_0050:+.1f}%）"
            tw_color = "#16a34a"
            market_advice = "建議配置：50%（已自動按半倉試算，保留現金）"
            eff_budget = int(BUDGET * 0.5)
except Exception as e:
    print(f"警告：0050 取得失敗 -> {e}")

# 3-2. 費城半導體指數 (^SOX)
sox_title = "無法取得"
sox_detail = "—"
sox_color = "#64748b"

try:
    c_sox = get_close_series("^SOX", "5mo")
    if len(c_sox) >= 60:
        last_sox = float(c_sox.iloc[-1])
        prev_sox = float(c_sox.iloc[-2])
        chg_sox = (last_sox / prev_sox - 1) * 100
        ma60_sox = float(c_sox.tail(60).mean())
        bias_sox = (last_sox / ma60_sox - 1) * 100
        if last_sox >= ma60_sox:
            sox_title = "🟢 偏多（站上季線）"
            sox_color = "#dc2626"
        else:
            sox_title = "🔴 偏弱（跌破季線）"
            sox_color = "#16a34a"
        sox_detail = f"{last_sox:,.1f}（日 {chg_sox:+.1f}%｜季線 {bias_sox:+.1f}%）"
except Exception as e:
    print(f"警告：^SOX 取得失敗 -> {e}")

# 3-3. VIX 恐慌指數 (^VIX)
vix_title = "無法取得"
vix_detail = "—"
vix_color = "#64748b"

try:
    c_vix = get_close_series("^VIX", "1mo")
    if len(c_vix) >= 2:
        last_vix = float(c_vix.iloc[-1])
        prev_vix = float(c_vix.iloc[-2])
        chg_vix = last_vix - prev_vix
        if last_vix < 20:
            vix_title = "🟢 市場平穩（< 20）"
            vix_color = "#0f766e"
        elif last_vix <= 30:
            vix_title = "🟡 波動升溫（20~30）"
            vix_color = "#d97706"
        else:
            vix_title = "🔴 高度恐慌（> 30）"
            vix_color = "#dc2626"
        vix_detail = f"最新 {last_vix:.2f}（日變動 {chg_vix:+.2f}）"
except Exception as e:
    print(f"警告：^VIX 取得失敗 -> {e}")

# ==========================================
# 4. 讀取上市（TWSE）資料 ＋ 法人買賣超
# ==========================================
print("1/4 正在讀取上市（TWSE）開放資料與法人籌碼...")
twse_base = "https://openapi.twse.com.tw/v1"

df_twse_p = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/STOCK_DAY_ALL"))
df_twse_v = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/BWIBBU_ALL"))
df_twse_r = pd.DataFrame(fetch_json(f"{twse_base}/opendata/t187ap05_L"))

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
    "RevMoM": to_num(df_twse_r[find_col(df_twse_r, ["營業收入-上月比較增減(%)"])]),
})

twse_all = twse_p.merge(twse_v, on="Code", how="inner").merge(twse_r, on="Code", how="inner")

twse_chip = pd.DataFrame(columns=["Code", "TrustNet", "ForeignNet"])
try:
    t86_raw = fetch_json("https://www.twse.com.tw/rwd/zh/fund/T86?response=json&selectType=ALLBUT0999")
    if isinstance(t86_raw, dict) and t86_raw.get("data") and t86_raw.get("fields"):
        df_t86 = pd.DataFrame(t86_raw["data"], columns=t86_raw["fields"])
        code_c = find_col(df_t86, ["證券代號"])
        foreign_c = find_col(df_t86, ["外陸資買賣超股數(不含外資自營商)", "外資買賣超股數"])
        trust_c = find_col(df_t86, ["投信買賣超股數"])
        twse_chip = pd.DataFrame({
            "Code": df_t86[code_c].astype(str).str.strip(),
            "ForeignNet": to_num(df_t86[foreign_c]),
            "TrustNet": to_num(df_t86[trust_c]),
        })
except Exception as e:
    print(f"警告：上市三大法人資料取得失敗（略過）-> {e}")

twse_all = twse_all.merge(twse_chip, on="Code", how="left")

# ==========================================
# 5. 讀取上櫃（TPEx）資料 ＋ 法人買賣超（含容錯降級）
# ==========================================
print("2/4 正在讀取上櫃（TPEx）開放資料與法人籌碼...")
tpex_base = "https://www.tpex.org.tw/openapi/v1"
tpex_all = pd.DataFrame()
tpex_status = "正常"

try:
    df_tpex_p = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_daily_close_quotes"))
    df_tpex_v = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_peratio_analysis"))
    df_tpex_r = pd.DataFrame(fetch_json(f"{tpex_base}/mopsfin_t187ap05_O"))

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
        "RevMoM": to_num(df_tpex_r[find_col(df_tpex_r, ["營業收入-上月比較增減(%)"])]),
    })

    tpex_all = tpex_p.merge(tpex_v, on="Code", how="inner").merge(tpex_r, on="Code", how="inner")

    tpex_chip = pd.DataFrame(columns=["Code", "TrustNet", "ForeignNet"])
    try:
        df_tc = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_3insti_daily_trading"))
        if not df_tc.empty:
            c_col = find_col(df_tc, ["SecuritiesCompanyCode", "Code", "代號"])
            f_col = find_col(df_tc, ["ForeignInvestorsincludeMainlandAreaInvestorsDifference", "ForeignNet", "外資及陸資(不含外資自營商)-買賣超股數"])
            t_col = find_col(df_tc, ["SecuritiesInvestmentTrustCompaniesDifference", "TrustNet", "投信-買賣超股數"])
            tpex_chip = pd.DataFrame({
                "Code": df_tc[c_col].astype(str).str.strip(),
                "ForeignNet": to_num(df_tc[f_col]),
                "TrustNet": to_num(df_tc[t_col]),
            })
    except Exception as ce:
        print(f"警告：上櫃三大法人資料取得失敗（略過）-> {ce}")

    tpex_all = tpex_all.merge(tpex_chip, on="Code", how="left")
except Exception as e:
    tpex_status = f"暫時無法連線（已略過上櫃，僅篩選上市）: {e}"
    print(f"警告：{tpex_status}")

# ==========================================
# 6. 合併股票池、計算營收雙成長與籌碼、初篩
# ==========================================
all_stocks = pd.concat([twse_all, tpex_all], ignore_index=True)
all_stocks["TrustNet"] = all_stocks["TrustNet"].fillna(0)
all_stocks["ForeignNet"] = all_stocks["ForeignNet"].fillna(0)
all_stocks["DividendYield"] = all_stocks["DividendYield"].fillna(0)
all_stocks["RevMoM"] = all_stocks["RevMoM"].fillna(0)

all_stocks["TrustVolRatio"] = (all_stocks["TrustNet"] / (all_stocks["TradeVolume"] + 1)) * 100
all_stocks["ForeignVolRatio"] = (all_stocks["ForeignNet"] / (all_stocks["TradeVolume"] + 1)) * 100

filtered = all_stocks[
    (all_stocks["TradeVolume"] > 300_000)
    & (all_stocks["Close"] >= 15) & (all_stocks["Close"] <= 1000)
    & (all_stocks["PEratio"] > 0) & (all_stocks["PEratio"] < 40)
    & (all_stocks["RevYoY"] > 0)
    & (all_stocks["RevMoM"] > 0)
].copy()

if len(filtered) < 15:
    filtered = all_stocks[
        (all_stocks["TradeVolume"] > 300_000)
        & (all_stocks["Close"] >= 15) & (all_stocks["Close"] <= 1000)
        & (all_stocks["PEratio"] > 0) & (all_stocks["PEratio"] < 40)
        & (all_stocks["RevYoY"] > 0)
    ].copy()

filtered["rank_yoy"] = filtered["RevYoY"].rank(pct=True)
filtered["rank_mom_rev"] = filtered["RevMoM"].rank(pct=True)
filtered["rank_rev_accel"] = 0.6 * filtered["rank_yoy"] + 0.4 * filtered["rank_mom_rev"]

filtered["rank_pe"] = (-filtered["PEratio"]).rank(pct=True)
filtered["rank_pb"] = (-filtered["PBratio"]).rank(pct=True)
filtered["rank_yield"] = filtered["DividendYield"].rank(pct=True)
filtered["rank_value"] = (filtered["rank_pe"] + filtered["rank_pb"] + filtered["rank_yield"]) / 3

filtered["rank_trust"] = filtered["TrustVolRatio"].rank(pct=True)
filtered["rank_foreign"] = filtered["ForeignVolRatio"].rank(pct=True)
filtered["rank_chip"] = 0.7 * filtered["rank_trust"] + 0.3 * filtered["rank_foreign"]

filtered["pre_score"] = (
    0.45 * filtered["rank_rev_accel"]
    + 0.35 * filtered["rank_value"]
    + 0.20 * filtered["rank_chip"]
)
shortlist = filtered.sort_values("pre_score", ascending=False).head(SHORTLIST_N).copy()

n_twse = (shortlist["Market"] == "上市").sum()
n_tpex = (shortlist["Market"] == "上櫃").sum()
print(f"3/4 初篩完成（共 {len(filtered)} 檔合格），取前 {len(shortlist)} 檔（上市 {n_twse} / 上櫃 {n_tpex}）抓取 yfinance 歷史量價...")

# ==========================================
# 7. 用 yfinance 抓取歷史量價
# ==========================================
mom_list, rs_list, vol_list, vol_surge_list, trend_ok_list, bias20_list = [], [], [], [], [], []

for _, row in shortlist.iterrows():
    ticker = f"{row['Code']}{row['Suffix']}"
    try:
        hist = yf.download(ticker, period="4mo", progress=False, auto_adjust=True)
        if hist.empty or len(hist) < 62:
            for lst in (mom_list, rs_list, vol_list, vol_surge_list, trend_ok_list, bias20_list):
                lst.append(np.nan)
            continue

        close_s = hist["Close"].iloc[:, 0] if isinstance(hist["Close"], pd.DataFrame) else hist["Close"]
        vol_s = hist["Volume"].iloc[:, 0] if isinstance(hist["Volume"], pd.DataFrame) else hist["Volume"]
        close_s = close_s.dropna()
        vol_s = vol_s.dropna()

        if len(close_s) < 62 or len(vol_s) < 20:
            for lst in (mom_list, rs_list, vol_list, vol_surge_list, trend_ok_list, bias20_list):
                lst.append(np.nan)
            continue

        last_c = float(close_s.iloc[-1])
        ma20 = float(close_s.tail(20).mean())
        ma60 = float(close_s.tail(60).mean())

        mom_60 = last_c / float(close_s.iloc[-61]) - 1
        rs_60 = mom_60 - mom_60_0050
        std_60 = float(close_s.pct_change().tail(60).std())
        v_surge = float(vol_s.tail(5).mean()) / (float(vol_s.tail(20).mean()) + 1.0)
        trend_ok = 1.0 if (last_c > ma20 and ma20 > ma60) else 0.0
        bias_20 = (last_c / ma20) - 1.0

        mom_list.append(float(mom_60))
        rs_list.append(float(rs_60))
        vol_list.append(std_60)
        vol_surge_list.append(v_surge)
        trend_ok_list.append(trend_ok)
        bias20_list.append(float(bias_20))
    except Exception:
        for lst in (mom_list, rs_list, vol_list, vol_surge_list, trend_ok_list, bias20_list):
            lst.append(np.nan)
    time.sleep(0.1)

shortlist["Mom60"] = mom_list
shortlist["RS60"] = rs_list
shortlist["Vol60"] = vol_list
shortlist["VolSurge"] = vol_surge_list
shortlist["TrendOK"] = trend_ok_list
shortlist["Bias20"] = bias20_list
shortlist = shortlist.dropna(subset=["Mom60", "Vol60", "VolSurge", "Bias20"]).copy()

strict_pool = shortlist[(shortlist["TrendOK"] == 1.0) & (shortlist["Bias20"] <= MAX_BIAS_20)].copy()
if len(strict_pool) >= TOP_N:
    final_pool = strict_pool
    trend_note = "已通過「均線多頭排列 (Close>20MA>60MA)」與「20日乖離 ≤ 15% 防追高」雙重濾網"
else:
    final_pool = shortlist.copy()
    trend_note = "目前符合嚴格多頭且不過熱標的較少，已自動放寬濾網依綜合評分排序"

# ==========================================
# 8. 第二階段六因子綜合評分、動態停損停利與輸出報表
# ==========================================
final_pool["rank_rs"] = final_pool["RS60"].rank(pct=True)
final_pool["rank_vol_surge"] = final_pool["VolSurge"].rank(pct=True)
final_pool["rank_low_vol"] = (-final_pool["Vol60"]).rank(pct=True)

final_pool["FinalScore"] = (
    WEIGHTS["rev_accel"] * final_pool["rank_rev_accel"]
    + WEIGHTS["value"] * final_pool["rank_value"]
    + WEIGHTS["rs_mom"] * final_pool["rank_rs"]
    + WEIGHTS["vol_surge"] * final_pool["rank_vol_surge"]
    + WEIGHTS["low_vol"] * final_pool["rank_low_vol"]
    + WEIGHTS["chip"] * final_pool["rank_chip"]
)

top_picks = final_pool.sort_values("FinalScore", ascending=False).head(TOP_N).copy()
per_stock_budget = eff_budget / TOP_N

top_picks["SL_pct"] = (top_picks["Vol60"] * math.sqrt(SL_DAYS_SCALE) * SL_VOL_MULT).clip(SL_MIN_PCT, SL_MAX_PCT)
top_picks["TP_pct"] = top_picks["SL_pct"] * TP_SL_RATIO

top_picks["動態停損價"] = (top_picks["Close"] * (1 - top_picks["SL_pct"])).round(2)
top_picks["動態停利價"] = (top_picks["Close"] * (1 + top_picks["TP_pct"])).round(2)
top_picks["停損幅度(%)"] = (top_picks["SL_pct"] * 100).round(1)
top_picks["停利幅度(%)"] = (top_picks["TP_pct"] * 100).round(1)

top_picks["建議零股股數"] = (per_stock_budget // top_picks["Close"]).astype(int)
top_picks["預估金額(元)"] = (top_picks["建議零股股數"] * top_picks["Close"]).round(0).astype(int)
top_picks["殖利率(%)"] = top_picks["DividendYield"].round(2)
top_picks["營收YoY(%)"] = top_picks["RevYoY"].round(1)
top_picks["營收MoM(%)"] = top_picks["RevMoM"].round(1)
top_picks["相對0050(%)"] = (top_picks["RS60"] * 100).round(1)
top_picks["量能比(5/20)"] = top_picks["VolSurge"].round(2)
top_picks["投信佔量比(%)"] = top_picks["TrustVolRatio"].round(2)
top_picks["外資買賣超(張)"] = (top_picks["ForeignNet"] / 1000).round(0).astype(int)
top_picks["綜合評分"] = top_picks["FinalScore"].round(4)

output_cols = [
    "Market", "Code", "Name", "Close",
    "動態停損價", "停損幅度(%)", "動態停利價", "停利幅度(%)",
    "殖利率(%)", "營收YoY(%)", "營收MoM(%)",
    "相對0050(%)", "量能比(5/20)", "投信佔量比(%)", "外資買賣超(張)",
    "綜合評分", "建議零股股數", "預估金額(元)"
]

rename_map = {
    "Market": "市場",
    "Code": "代號",
    "Name": "名稱",
    "Close": "收盤價",
}

display_df = top_picks[output_cols].rename(columns=rename_map)

print("\n4/4 === 最新前瞻六因子台股選股清單 ===")
print(f"0050: {tw_title} | {tw_detail}")
print(f"費半: {sox_title} | {sox_detail}")
print(f"VIX : {vix_title} | {vix_detail}")
print(f"有效預算: {eff_budget:,} 元 | 每檔配置: {per_stock_budget:,.0f} 元")
print(display_df.to_string(index=False))

# 1. 匯出 CSV
display_df.to_csv("tw_all_free_picks.csv", index=False, encoding="utf-8-sig")

# 2. 產生 HTML 表格 Email 內文（含總經三欄儀表板）
rows_html = ""
for idx, (_, row) in enumerate(display_df.iterrows()):
    bg_color = "#ffffff" if idx % 2 == 0 else "#f8fafc"
    rs_val = row["相對0050(%)"]
    rs_color = "#dc2626" if rs_val > 0 else ("#16a34a" if rs_val < 0 else "#334155")
    t_ratio = row["投信佔量比(%)"]
    t_color = "#dc2626" if t_ratio > 0 else ("#16a34a" if t_ratio < 0 else "#64748b")
    f_lot = int(row["外資買賣超(張)"])
    f_color = "#dc2626" if f_lot > 0 else ("#16a34a" if f_lot < 0 else "#64748b")

    rows_html += f"""
      <tr style="background-color: {bg_color}; border-bottom: 1px solid #e2e8f0;">
        <td style="padding: 10px 6px; text-align: center; color: #475569; font-size: 12px;">{row['市場']}</td>
        <td style="padding: 10px 6px; text-align: center; font-weight: 600; color: #0f172a;">{row['代號']}</td>
        <td style="padding: 10px 6px; text-align: left; font-weight: 600; color: #0f172a;">{row['名稱']}</td>
        <td style="padding: 10px 6px; text-align: right; font-weight: 600;">{row['收盤價']:.2f}</td>
        <td style="padding: 10px 6px; text-align: right; color: #16a34a; font-weight: 600;">
          {row['動態停損價']:.2f}<br><span style="font-size: 11px; font-weight: 400;">(-{row['停損幅度(%)']:.1f}%)</span>
        </td>
        <td style="padding: 10px 6px; text-align: right; color: #dc2626; font-weight: 600;">
          {row['動態停利價']:.2f}<br><span style="font-size: 11px; font-weight: 400;">(+{row['停利幅度(%)']:.1f}%)</span>
        </td>
        <td style="padding: 10px 6px; text-align: right; color: #0f766e; font-weight: 600;">{row['殖利率(%)']:.2f}%</td>
        <td style="padding: 10px 6px; text-align: right; color: #dc2626; font-weight: 600;">
          {row['營收YoY(%)']:+.1f}%<br><span style="font-size: 11px; color: #64748b; font-weight: 400;">月{row['營收MoM(%)']:+.1f}%</span>
        </td>
        <td style="padding: 10px 6px; text-align: right; color: {rs_color}; font-weight: 600;">{rs_val:+.1f}%</td>
        <td style="padding: 10px 6px; text-align: right; color: #334155;">{row['量能比(5/20)']:.2f}x</td>
        <td style="padding: 10px 6px; text-align: right; color: {t_color}; font-weight: 600;">{t_ratio:+.2f}%</td>
        <td style="padding: 10px 6px; text-align: right; color: {f_color}; font-weight: 600;">{f_lot:+,}</td>
        <td style="padding: 10px 6px; text-align: right; color: #2563eb; font-weight: 600;">{row['綜合評分']:.3f}</td>
        <td style="padding: 10px 6px; text-align: right; font-weight: 700; color: #0f172a;">{int(row['建議零股股數'])} 股</td>
        <td style="padding: 10px 6px; text-align: right; color: #334155;">{int(row['預估金額(元)']):,} 元</td>
      </tr>
    """

html_content = f"""
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Sans TC', sans-serif; background-color: #f1f5f9; padding: 20px; margin: 0;">
  <div style="max-width: 1040px; margin: 0 auto; background-color: #ffffff; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);">
    
    <!-- 標題區塊 -->
    <div style="background-color: #1e293b; color: #ffffff; padding: 20px 24px;">
      <h2 style="margin: 0 0 6px 0; font-size: 20px;">📊 每月台股前瞻選股通知｜六因子 Top {TOP_N} 零股清單</h2>
      <p style="margin: 0; font-size: 13px; color: #cbd5e1;">
        營收加速 25% ／ 價值與殖利率 20% ／ 相對大盤強弱 20% ／ 法人籌碼 15% ／ 量能推升 10% ／ 低波動 10%
      </p>
    </div>

    <!-- 三合一總經儀表板 -->
    <div style="padding: 16px 24px; background-color: #f8fafc; border-bottom: 1px solid #e2e8f0;">
      <table style="width: 100%; border-collapse: separate; border-spacing: 10px 0; margin: 0 -10px;">
        <tr>
          <td style="width: 33.3%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 4px solid {tw_color}; border-radius: 6px; padding: 12px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b; margin-bottom: 4px;">台股大盤基準（0050.TW）</div>
            <div style="font-size: 14px; font-weight: 700; color: {tw_color}; margin-bottom: 4px;">{tw_title}</div>
            <div style="font-size: 12px; color: #334155;">{tw_detail}</div>
          </td>
          <td style="width: 33.3%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 4px solid {sox_color}; border-radius: 6px; padding: 12px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b; margin-bottom: 4px;">美股費城半導體（^SOX）</div>
            <div style="font-size: 14px; font-weight: 700; color: {sox_color}; margin-bottom: 4px;">{sox_title}</div>
            <div style="font-size: 12px; color: #334155;">{sox_detail}</div>
          </td>
          <td style="width: 33.3%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 4px solid {vix_color}; border-radius: 6px; padding: 12px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b; margin-bottom: 4px;">美股恐慌指數（^VIX）</div>
            <div style="font-size: 14px; font-weight: 700; color: {vix_color}; margin-bottom: 4px;">{vix_title}</div>
            <div style="font-size: 12px; color: #334155;">{vix_detail}</div>
          </td>
        </tr>
      </table>

      <div style="margin-top: 12px; font-size: 13px; color: #334155;">
        <strong>{market_advice}</strong> &nbsp;|&nbsp;
        <strong>本次試算總預算：</strong>{eff_budget:,} 元（每檔 {per_stock_budget:,.0f} 元）
      </div>
      <div style="margin-top: 4px; font-size: 12px; color: #64748b;">
        <strong>趨勢與防追高狀態：</strong>{trend_note}
      </div>
    </div>

    <!-- 選股表格（手機可左右滑動） -->
    <div style="padding: 20px 24px; overflow-x: auto;">
      <table style="width: 100%; border-collapse: collapse; min-width: 920px; font-size: 13px;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="padding: 10px 6px; text-align: center;">市場</th>
            <th style="padding: 10px 6px; text-align: center;">代號</th>
            <th style="padding: 10px 6px; text-align: left;">名稱</th>
            <th style="padding: 10px 6px; text-align: right;">收盤價</th>
            <th style="padding: 10px 6px; text-align: right;">動態停損</th>
            <th style="padding: 10px 6px; text-align: right;">動態停利</th>
            <th style="padding: 10px 6px; text-align: right;">殖利率</th>
            <th style="padding: 10px 6px; text-align: right;">營收年/月增</th>
            <th style="padding: 10px 6px; text-align: right;">相對0050</th>
            <th style="padding: 10px 6px; text-align: right;">量能比</th>
            <th style="padding: 10px 6px; text-align: right;">投信佔量</th>
            <th style="padding: 10px 6px; text-align: right;">外資(張)</th>
            <th style="padding: 10px 6px; text-align: right;">綜合評分</th>
            <th style="padding: 10px 6px; text-align: right;">建議股數</th>
            <th style="padding: 10px 6px; text-align: right;">預估金額</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>

    <!-- 頁尾 -->
    <div style="padding: 14px 24px; background-color: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 12px; color: #64748b; text-align: center;">
      此信件由 GitHub Actions 自動排程寄出。隨信附上完整 CSV（tw_all_free_picks.csv）；上櫃狀態：{tpex_status}
    </div>
  </div>
</body>
</html>
"""

with open("report.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("\n已匯出至 tw_all_free_picks.csv 與 report.html")
