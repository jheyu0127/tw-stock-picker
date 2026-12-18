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

# 五因子權重（總和 1.0）
WEIGHTS = {
    "rev_yoy": 0.25,      # 最新月營收年增率 (%)
    "value": 0.25,        # 價值與殖利率（低PE + 低PB + 高殖利率）
    "price_mom": 0.20,    # 近 60 日價格動能
    "low_vol": 0.15,      # 近 60 日低波動度
    "chip": 0.15,         # 法人籌碼（投信買超比 + 外資買超比）
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; TWAllStockPicker/1.0)"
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

# ==========================================
# 3. 檢查 0050.TW 季線（60MA）大盤燈號
# ==========================================
print("0/4 正在檢查 0050.TW 季線（60MA）大盤位置...")
market_regime = "無法取得"
market_badge_color = "#64748b"
market_advice = "請自行留意大盤位階"
eff_budget = BUDGET

try:
    h0050 = yf.download("0050.TW", period="5mo", progress=False, auto_adjust=True)
    c0050 = h0050["Close"].iloc[:, 0] if isinstance(h0050["Close"], pd.DataFrame) else h0050["Close"]
    c0050 = c0050.dropna()
    if len(c0050) >= 60:
        last_0050 = float(c0050.iloc[-1])
        ma60_0050 = float(c0050.tail(60).mean())
        bias = (last_0050 / ma60_0050 - 1) * 100
        if last_0050 >= ma60_0050:
            market_regime = f"🟢 多頭環境（0050 收盤 {last_0050:.2f} 站上季線 {ma60_0050:.2f}，乖離 {bias:+.1f}%）"
            market_badge_color = "#dc2626"
            market_advice = "建議配置比例：100%（依原定預算投入）"
            eff_budget = BUDGET
        else:
            market_regime = f"🔴 空頭警戒（0050 收盤 {last_0050:.2f} 跌破季線 {ma60_0050:.2f}，乖離 {bias:+.1f}%）"
            market_badge_color = "#16a34a"
            market_advice = "建議配置比例：50%（以下零股股數已自動按半倉試算，保留現金避險）"
            eff_budget = int(BUDGET * 0.5)
except Exception as e:
    print(f"警告：0050 季線取得失敗 -> {e}")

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
})

twse_all = twse_p.merge(twse_v, on="Code", how="inner").merge(twse_r, on="Code", how="inner")

# 抓取上市三大法人買賣超日報（T86）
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
    })

    tpex_all = tpex_p.merge(tpex_v, on="Code", how="inner").merge(tpex_r, on="Code", how="inner")

    # 抓取上櫃三大法人買賣超日報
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
# 6. 合併股票池、計算殖利率與籌碼比例、初篩
# ==========================================
all_stocks = pd.concat([twse_all, tpex_all], ignore_index=True)
all_stocks["TrustNet"] = all_stocks["TrustNet"].fillna(0)
all_stocks["ForeignNet"] = all_stocks["ForeignNet"].fillna(0)
all_stocks["DividendYield"] = all_stocks["DividendYield"].fillna(0)

# 投信 / 外資當日買賣超佔成交量比例 (%)
all_stocks["TrustVolRatio"] = (all_stocks["TrustNet"] / (all_stocks["TradeVolume"] + 1))
