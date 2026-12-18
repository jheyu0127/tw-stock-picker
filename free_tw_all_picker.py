import time
import requests
import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# 1. 參數設定區
# ==========================================
TOP_N = 5                 # 最終選出幾檔股票
SHORTLIST_N = 50          # 第一階段挑出幾檔送給 yfinance 精算
BUDGET = 100000           # 總預算（新台幣），用於計算建議零股股數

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
# 7. 第二階段綜合評分與產出零股買進清單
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

top_picks["建議零股股數"] = (per_stock_budget // top_picks["Close"]).astype(int)
top_picks["預估金額(元)"] = (top_picks["建議零股股數"] * top_picks["Close"]).round(0).astype(int)
top_picks["營收YoY(%)"] = top_picks["RevYoY"].round(1)
top_picks["60日動能(%)"] = (top_picks["Mom60"] * 100).round(1)
top_picks["綜合評分"] = top_picks["FinalScore"].round(4)

output_cols = [
    "Market", "Code", "Name", "Close", "PEratio", "營收YoY(%)",
    "60日動能(%)", "綜合評分", "建議零股股數", "預估金額(元)"
]

print("\n4/4 === 最新免費版台股選股清單 ===")
print(f"上櫃資料狀態: {tpex_status}")
print(f"總預算: {BUDGET:,} 元 | 每檔配置: {per_stock_budget:,.0f} 元")
print(top_picks[output_cols].rename(columns={
    "Market": "市場", "Code": "代號", "Name": "名稱", "Close": "收盤價", "PEratio": "本益比"
}).to_string(index=False))

top_picks[output_cols].to_csv("tw_all_free_picks.csv", index=False, encoding="utf-8-sig")
print("\n已匯出至 tw_all_free_picks.csv")
