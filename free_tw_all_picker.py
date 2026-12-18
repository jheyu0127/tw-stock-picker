import time
import datetime
import requests
import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# 1. 架構 1 核心參數設定（50% 0050 擇時 + 50% 龍頭動能 Top 4）
# ==========================================
TOTAL_BUDGET = 100000            # 總預算（新台幣 10 萬元）
CORE_RATIO = 0.50                # 核心部位：0050 擇時（50%）
SAT_RATIO = 0.50                 # 衛星部位：龍頭動能（50%）
TOP_N = 4                        # 滿倉期衛星最多持股檔數（半倉期自動縮為 Top 2）

LEADER_POOL_SIZE = 150           # 免費版龍頭池：全市場當日成交金額前 150 大
SHORTLIST_N = 90                 # 送入 yfinance 驗證 20 日均量與 60/120 日動能之上限
MIN_DAY_VAL_PRE = 50_000_000     # 初篩單日最低成交金額：5,000 萬元
MIN_AVG_VAL_20 = 100_000_000     # 精篩近 20 日平均成交金額：1 億元（剔除一日行情冷門股）
MAX_PE = 80.0                    # 容許高成長龍頭股之本益比上限
MAX_BIAS_60 = 0.35               # 避開末升段過熱：60 日乖離率上限 35%
MAX_PAIR_CORR = 0.75             # 族群分散：60 日日報酬相關係數上限
DISASTER_SL_PCT = 0.20           # 極端黑天鵝災難底線參考（非盤中緊停損）

# 高訊噪比三因子權重（總和 1.0，對齊 5 年驗證架構）
WEIGHTS = {
    "mom": 0.45,                 # 純價格複合動能（60日 50% + 120日 50%）
    "rev": 0.35,                 # 持續營收成長（當月 YoY 60% + 累計 YoY 40%）
    "trust": 0.20,               # 投信買賣超金額佔成交金額比例
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; TWQuantDualEngine/4.0)"
}

# ==========================================
# 2. 通用工具函式（含連線重試與新版 yfinance 防呆）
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
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("+", "", regex=False)
        .str.strip(),
        errors="coerce",
    )


def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"找不到預期欄位 {candidates}，目前欄位為：{list(df.columns)}")


def find_col_optional(df: pd.DataFrame, candidates: list[str]):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def extract_ohlcv(hist: pd.DataFrame) -> pd.DataFrame:
    """相容新版 yfinance MultiIndex，統一轉為單層 Open/High/Low/Close/Volume"""
    if hist is None or hist.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=hist.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in hist.columns:
            val = hist[col]
            if isinstance(val, pd.DataFrame):
                out[col] = pd.to_numeric(val.iloc[:, 0], errors="coerce")
            else:
                out[col] = pd.to_numeric(val, errors="coerce")
    return out.dropna(subset=["Close"])


def fetch_ohlcv_retry(ticker: str, period: str = "1y", retries: int = 3) -> pd.DataFrame:
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            df = extract_ohlcv(raw)
            if not df.empty:
                return df
        except Exception:
            pass
        if attempt < retries:
            time.sleep(1.5)
    return pd.DataFrame()


def get_close_series(ticker: str, period: str = "1y") -> pd.Series:
    df = fetch_ohlcv_retry(ticker, period=period)
    return df["Close"] if not df.empty else pd.Series(dtype=float)


# ==========================================
# 3. 讀取上市（TWSE）與上櫃（TPEx）全市場資料
# ==========================================
print("1/5 正在讀取上市（TWSE）全市場股價、估值、營收與投信資料...")
twse_base = "https://openapi.twse.com.tw/v1"

df_twse_p = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/STOCK_DAY_ALL"))
df_twse_v = pd.DataFrame(fetch_json(f"{twse_base}/exchangeReport/BWIBBU_ALL"))
df_twse_r = pd.DataFrame(fetch_json(f"{twse_base}/opendata/t187ap05_L"))

tv_col = find_col_optional(df_twse_p, ["TradeValue"])
chg_col = find_col_optional(df_twse_p, ["Change"])

twse_p = pd.DataFrame({
    "Code": df_twse_p["Code"].astype(str).str.strip(),
    "Name": df_twse_p["Name"].astype(str).str.strip(),
    "Close": to_num(df_twse_p["ClosingPrice"]),
    "TradeVolume": to_num(df_twse_p["TradeVolume"]),
    "TradeValue": to_num(df_twse_p[tv_col]) if tv_col else np.nan,
    "Change": to_num(df_twse_p[chg_col]) if chg_col else np.nan,
    "Market": "上市",
    "Suffix": ".TW",
}).drop_duplicates(subset=["Code"])

twse_p = twse_p[twse_p["Code"].str.fullmatch(r"\d{4}", na=False)]
twse_p["TradeValue"] = twse_p["TradeValue"].fillna(twse_p["Close"] * twse_p["TradeVolume"])

twse_v = pd.DataFrame({
    "Code": df_twse_v["Code"].astype(str).str.strip(),
    "PEratio": to_num(df_twse_v["PEratio"]),
    "DividendYield": to_num(df_twse_v["DividendYield"]),
}).drop_duplicates(subset=["Code"])

cum_col_l = find_col_optional(df_twse_r, ["累計營業收入-前期比較增減(%)"])
twse_r = pd.DataFrame({
    "Code": df_twse_r[find_col(df_twse_r, ["公司代號", "SecuritiesCompanyCode"])].astype(str).str.strip(),
    "RevYoY": to_num(df_twse_r[find_col(df_twse_r, ["營業收入-去年同月增減(%)"])]),
    "CumYoY": to_num(df_twse_r[cum_col_l]) if cum_col_l else np.nan,
}).drop_duplicates(subset=["Code"])

twse_all = twse_p.merge(twse_v, on="Code", how="inner").merge(twse_r, on="Code", how="inner")

# 上市三大法人日報（T86）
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
        }).drop_duplicates(subset=["Code"])
except Exception as e:
    print(f"警告：上市三大法人資料取得失敗（略過）-> {e}")

twse_all = twse_all.merge(twse_chip, on="Code", how="left")

# 讀取上櫃（TPEx）資料（含容錯降級）
print("2/5 正在讀取上櫃（TPEx）全市場股價、估值、營收與投信資料...")
tpex_base = "https://www.tpex.org.tw/openapi/v1"
tpex_all = pd.DataFrame()
tpex_status = "正常"

try:
    df_tpex_p = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_daily_close_quotes"))
    df_tpex_v = pd.DataFrame(fetch_json(f"{tpex_base}/tpex_mainboard_peratio_analysis"))
    df_tpex_r = pd.DataFrame(fetch_json(f"{tpex_base}/mopsfin_t187ap05_O"))

    tp_val_col = find_col_optional(df_tpex_p, ["TransactionAmount", "TradeValue"])
    tp_chg_col = find_col_optional(df_tpex_p, ["Change"])

    tpex_p = pd.DataFrame({
        "Code": df_tpex_p[find_col(df_tpex_p, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
        "Name": df_tpex_p[find_col(df_tpex_p, ["CompanyName", "Name"])].astype(str).str.strip(),
        "Close": to_num(df_tpex_p[find_col(df_tpex_p, ["Close", "ClosingPrice"])]),
        "TradeVolume": to_num(df_tpex_p[find_col(df_tpex_p, ["TradingShares", "TradeVolume"])]),
        "TradeValue": to_num(df_tpex_p[tp_val_col]) if tp_val_col else np.nan,
        "Change": to_num(df_tpex_p[tp_chg_col]) if tp_chg_col else np.nan,
        "Market": "上櫃",
        "Suffix": ".TWO",
    }).drop_duplicates(subset=["Code"])

    tpex_p = tpex_p[tpex_p["Code"].str.fullmatch(r"\d{4}", na=False)]
    tpex_p["TradeValue"] = tpex_p["TradeValue"].fillna(tpex_p["Close"] * tpex_p["TradeVolume"])

    tpex_v = pd.DataFrame({
        "Code": df_tpex_v[find_col(df_tpex_v, ["SecuritiesCompanyCode", "Code"])].astype(str).str.strip(),
        "PEratio": to_num(df_tpex_v[find_col(df_tpex_v, ["PriceEarningRatio", "PEratio"])]),
        "DividendYield": to_num(df_tpex_v[find_col(df_tpex_v, ["YieldRatio", "DividendYield"])]),
    }).drop_duplicates(subset=["Code"])

    cum_col_o = find_col_optional(df_tpex_r, ["累計營業收入-前期比較增減(%)"])
    tpex_r = pd.DataFrame({
        "Code": df_tpex_r[find_col(df_tpex_r, ["公司代號", "SecuritiesCompanyCode"])].astype(str).str.strip(),
        "RevYoY": to_num(df_tpex_r[find_col(df_tpex_r, ["營業收入-去年同月增減(%)"])]),
        "CumYoY": to_num(df_tpex_r[cum_col_o]) if cum_col_o else np.nan,
    }).drop_duplicates(subset=["Code"])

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
            }).drop_duplicates(subset=["Code"])
    except Exception as ce:
        print(f"警告：上櫃三大法人資料取得失敗（略過）-> {ce}")

    tpex_all = tpex_all.merge(tpex_chip, on="Code", how="left")
except Exception as e:
    tpex_status = f"暫時無法連線（已略過上櫃，僅篩選上市）: {e}"
    print(f"警告：{tpex_status}")

all_stocks = pd.concat([twse_all, tpex_all], ignore_index=True)

# 計算全市場內部寬度（騰落比，供總經儀表板參考）
valid_chg = all_stocks["Change"].dropna()
adv_count = int((valid_chg > 0).sum())
dec_count = int((valid_chg < 0).sum())
adv_ratio = adv_count / (adv_count + dec_count) if (adv_count + dec_count) > 0 else 0.50

# ==========================================
# 4. 0050 大盤擇時主開關 ＋ 輔助總經儀表板（參考用）
# ==========================================
print("3/5 正在計算 0050 季線/半年線/月線主控開關與國際總經參考指標...")
c0050 = get_close_series("0050.TW", period="1y")

if len(c0050) < 120:
    raise RuntimeError(f"0050.TW 歷史資料不足（僅取得 {len(c0050)} 筆），無法計算 120 日半年線開關。")

p0 = float(c0050.iloc[-1])
ma20_0 = float(c0050.tail(20).mean())
ma60_0 = float(c0050.tail(60).mean())
ma120_0 = float(c0050.tail(120).mean())
mom60_0050 = (p0 / float(c0050.iloc[-61]) - 1.0) * 100
mom120_0050 = (p0 / float(c0050.iloc[-120]) - 1.0) * 100
bias60_0 = (p0 / ma60_0 - 1.0) * 100

# 【5 年驗證主開關】嚴格只聽 0050 均線，避免拉積盤誤殺倉位
if p0 >= ma60_0:
    pos_scale = 1.00
    target_sat_n = TOP_N
    switch_title = "🟢 滿倉多頭模式（總倉位 100%）"
    switch_color = "#dc2626"
    switch_reason = f"0050 收盤 {p0:.2f} 站上季線 {ma60_0:.2f}（乖離 {bias60_0:+.1f}%），雙引擎全速運作。"
    switch_action = f"核心 0050 配置 50%（50,000 元）＋ 衛星龍頭最多 Top {TOP_N} 配置 50%（每檔 12,500 元）。"
elif (p0 >= ma120_0) or (p0 >= ma20_0):
    pos_scale = 0.50
    target_sat_n = max(1, TOP_N // 2)
    switch_title = "🟡 半倉警戒模式（總倉位 50%）"
    switch_color = "#d97706"
    if p0 >= ma120_0:
        switch_reason = f"0050 收盤 {p0:.2f} 跌破季線 {ma60_0:.2f}，但仍守穩半年線 {ma120_0:.2f}。"
    else:
        switch_reason = f"0050 雖在半年線 {ma120_0:.2f} 之下，但已率先站回月線 {ma20_0:.2f} 呈現反彈訊號。"
    switch_action = f"核心 0050 降至 25%（25,000 元）＋ 衛星縮減為最多 Top {target_sat_n}（每檔 12,500 元），保留 50% 現金。"
else:
    pos_scale = 0.00
    target_sat_n = 0
    switch_title = "🔴 空手避險模式（總倉位 0%）"
    switch_color = "#16a34a"
    switch_reason = f"0050 收盤 {p0:.2f} 同時跌破半年線 {ma120_0:.2f} 與月線 {ma20_0:.2f}，啟動長空頭防禦機制。"
    switch_action = "建議 0050 核心與衛星龍頭全數出清，保留 100% 現金（100,000 元）靜待站回月線或半年線。"

# 輔助總經參考卡片（僅供人工判讀，不干擾主開關）
ref_notes = []

# 卡片 1：市場內部寬度
if adv_ratio >= 0.55:
    br_title, br_color = "🟢 全面偏多", "#dc2626"
elif adv_ratio >= 0.45:
    br_title, br_color = "🟡 族群輪動", "#d97706"
else:
    br_title, br_color = "🔴 結構偏弱", "#16a34a"
br_detail = f"上漲 {adv_count} / 下跌 {dec_count}（{adv_ratio*100:.1f}%）"
if p0 >= ma20_0 and adv_ratio < 0.40:
    ref_notes.append("⚠️ 市場寬度提醒：0050 站上月線但全市場逾六成個股收黑，呈現「拉積盤」結構，衛星個股切勿過度追價。")

# 卡片 2：台幣匯率 TWD=X
fx_title, fx_detail, fx_color = "無法取得", "—", "#64748b"
c_fx = get_close_series("TWD=X", "3mo")
if len(c_fx) >= 20:
    p_fx, m20_fx = float(c_fx.iloc[-1]), float(c_fx.tail(20).mean())
    fx_bias = (p_fx / m20_fx - 1.0) * 100
    if p_fx <= m20_fx:
        fx_title, fx_color = "🟢 台幣偏升（匯入）", "#dc2626"
    elif p_fx <= m20_fx * 1.008:
        fx_title, fx_color = "🟡 匯率持平", "#d97706"
    else:
        fx_title, fx_color = "🔴 台幣偏貶（匯出）", "#16a34a"
        ref_notes.append("⚠️ 匯率提醒：台幣弱於月均線，留意潛在外資提款權值股之短線波動。")
    fx_detail = f"{p_fx:.2f}（相對月均 {fx_bias:+.2f}%）"

# 卡片 3：美股科技 ^SOX + TSM
us_title, us_detail, us_color = "無法取得", "—", "#64748b"
c_sox = get_close_series("^SOX", "6mo")
c_tsm = get_close_series("TSM", "6mo")
us_parts, us_pts = [], 0
if len(c_sox) >= 60:
    ps, ms60 = float(c_sox.iloc[-1]), float(c_sox.tail(60).mean())
    us_pts += 1 if ps >= ms60 else 0
    us_parts.append(f"費半 {ps:,.0f} ({(ps/ms60-1)*100:+.1f}%)")
if len(c_tsm) >= 60:
    pt, mt60 = float(c_tsm.iloc[-1]), float(c_tsm.tail(60).mean())
    us_pts += 1 if pt >= mt60 else 0
    us_parts.append(f"TSM {pt:.1f} ({(pt/mt60-1)*100:+.1f}%)")
if us_parts:
    us_detail = "｜".join(us_parts)
    if us_pts == 2:
        us_title, us_color = "🟢 半導體雙多", "#dc2626"
    elif us_pts == 1:
        us_title, us_color = "🟡 科技分歧", "#d97706"
    else:
        us_title, us_color = "🔴 半導體轉弱", "#16a34a"
        ref_notes.append("⚠️ 美股科技提醒：費半與台積電 ADR 均低於季線，電子權值開盤震盪機率升高。")

# 卡片 4：全球風險情緒 ^VIX + ^TNX
risk_title, risk_detail, risk_color = "無法取得", "—", "#64748b"
c_vix = get_close_series("^VIX", "2mo")
c_tnx = get_close_series("^TNX", "2mo")
r_parts = []
vix_val = np.nan
if len(c_vix) >= 2:
    vix_val = float(c_vix.iloc[-1])
    r_parts.append(f"VIX {vix_val:.1f}")
if len(c_tnx) >= 20:
    ptnx = float(c_tnx.iloc[-1])
    r_parts.append(f"美債10Y {ptnx:.2f}%")
if r_parts:
    risk_detail = "｜".join(r_parts)
    if not np.isnan(vix_val) and vix_val < 20:
        risk_title, risk_color = "🟢 情緒平穩", "#0f766e"
    elif not np.isnan(vix_val) and vix_val <= 28:
        risk_title, risk_color = "🟡 波動升溫", "#d97706"
    else:
        risk_title, risk_color = "🔴 高度恐慌", "#dc2626"
        ref_notes.append("⚠️ 恐慌指標提醒：VIX 處於高位，建議週一開盤後分批掛零股、避開早盤劇烈跳空。")

if not ref_notes:
    ref_notes.append("✅ 外部總經與內部寬度皆無明顯異常背離，依 0050 主開關與月頻紀律執行即可。")

# ==========================================
# 5. 衛星部位：龍頭動能選股（僅在 pos_scale > 0 時執行）
# ==========================================
all_stocks["TrustNet"] = all_stocks["TrustNet"].fillna(0)
all_stocks["ForeignNet"] = all_stocks["ForeignNet"].fillna(0)
all_stocks["DividendYield"] = all_stocks["DividendYield"].fillna(0)
all_stocks["CumYoY"] = all_stocks["CumYoY"].fillna(all_stocks["RevYoY"])
all_stocks["RevSustained"] = 0.60 * all_stocks["RevYoY"] + 0.40 * all_stocks["CumYoY"]
all_stocks["TrustValRatio"] = (all_stocks["TrustNet"] * all_stocks["Close"]) / (all_stocks["TradeValue"] + 1.0)

sat_picks = pd.DataFrame()
sat_filter_note = ""

if pos_scale == 0.0:
    print("4/5 大盤主開關為「0% 空手避險」，略過衛星選股並保留 100% 現金。")
    sat_filter_note = "0050 主開關已觸發 0% 空手避險，本期不挑選任何衛星個股，嚴守紀律保留 100% 現金。"
else:
    # 免費版龍頭池：全市場成交金額前 150 大普通股
    leaders = all_stocks.sort_values("TradeValue", ascending=False).head(LEADER_POOL_SIZE).copy()

    # 初篩：單日成交額 >= 5000萬、股價 15~2000、0 < PE < 80、持續營收正成長
    pre_filtered = leaders[
        (leaders["TradeValue"] >= MIN_DAY_VAL_PRE)
        & (leaders["Close"] >= 15) & (leaders["Close"] <= 2000)
        & (leaders["PEratio"] > 0) & (leaders["PEratio"] < MAX_PE)
        & (leaders["RevYoY"] > 0)
        & (leaders["RevSustained"] > 0)
    ].copy()

    # 若嚴格累計成長篩出過少，退一步僅要求最新單月 YoY > 0
    if len(pre_filtered) < 12:
        pre_filtered = leaders[
            (leaders["TradeValue"] >= MIN_DAY_VAL_PRE)
            & (leaders["Close"] >= 15) & (leaders["Close"] <= 2000)
            & (leaders["PEratio"] > 0) & (leaders["PEratio"] < MAX_PE)
            & (leaders["RevYoY"] > 0)
        ].copy()

    shortlist = pre_filtered.sort_values("TradeValue", ascending=False).head(SHORTLIST_N).copy()
    print(f"4/5 龍頭池前 {LEADER_POOL_SIZE} 大初篩出 {len(shortlist)} 檔，正在透過 yfinance 精算 20日均量與 60/120日動能...")

    records = []
    returns_map = {}

    for _, row in shortlist.iterrows():
        code = row["Code"]
        ticker = f"{code}{row['Suffix']}"
        try:
            ohlcv = fetch_ohlcv_retry(ticker, period="1y", retries=2)
            if ohlcv.empty or len(ohlcv) < 125:
                continue

            c = ohlcv["Close"]
            v = ohlcv["Volume"]
            last_c = float(c.iloc[-1])
            ma20 = float(c.tail(20).mean())
            ma60 = float(c.tail(60).mean())

            # 驗證近 20 日均成交金額 >= 1 億（若 Yahoo 偶發缺量則以官方當日成交額防呆）
            vol_med = float(v.tail(20).median())
            if vol_med > 0:
                avg_val_20 = float((c * v).tail(20).mean())
            else:
                avg_val_20 = float(row["TradeValue"])

            mom60 = last_c / float(c.iloc[-61]) - 1.0
            mom120 = last_c / float(c.iloc[-120]) - 1.0
            comp_mom = 0.50 * mom60 + 0.50 * mom120
            bias60 = last_c / ma60 - 1.0
            ret60 = c.pct_change().dropna().tail(60)

            returns_map[code] = ret60
            records.append({
                "Code": code,
                "AvgVal20": avg_val_20,
                "MA20": ma20,
                "MA60": ma60,
                "Mom60": mom60,
                "Mom120": mom120,
                "CompMom": comp_mom,
                "Bias60": bias60,
                "AboveMA20": last_c > ma20,
                "AboveMA60": last_c > ma60,
            })
        except Exception:
            continue
        time.sleep(0.06)

    if records:
        tech_df = pd.DataFrame(records)
        merged = shortlist.merge(tech_df, on="Code", how="inner")

        # 嚴格寧缺勿濫濾網（對齊 5 年驗證架構 A：20日均額>=1億、站上月季線、60日乖離<=35%）
        strict_pool = merged[
            (merged["AvgVal20"] >= MIN_AVG_VAL_20)
            & (merged["AboveMA60"])
            & (merged["AboveMA20"])
            & (merged["Bias60"] <= MAX_BIAS_60)
        ].copy()

        if strict_pool.empty:
            sat_filter_note = "本期無任何龍頭股同時通過「20日均量>=1億、站上月季線、60日乖離<=35%」嚴格濾網，依寧缺勿濫原則保留衛星現金。"
        else:
            strict_pool["r_mom"] = strict_pool["CompMom"].rank(pct=True)
            strict_pool["r_rev"] = strict_pool["RevSustained"].rank(pct=True)
            strict_pool["r_trust"] = strict_pool["TrustValRatio"].rank(pct=True)
            strict_pool["FinalScore"] = (
                WEIGHTS["mom"] * strict_pool["r_mom"]
                + WEIGHTS["rev"] * strict_pool["r_rev"]
                + WEIGHTS["trust"] * strict_pool["r_trust"]
            )
            ranked = strict_pool.sort_values("FinalScore", ascending=False).reset_index(drop=True)

            # 低相關性貪婪選股（相關係數 <= 0.75，絕不硬湊不相關性過高或不合格標的）
            selected_idx = []
            skipped_corr = 0
            for idx, r in ranked.iterrows():
                if len(selected_idx) >= target_sat_n:
                    break
                cand_ret = returns_map.get(r["Code"])
                too_corr = False
                if cand_ret is not None:
                    for s_i in selected_idx:
                        sel_ret = returns_map.get(ranked.loc[s_i, "Code"])
                        if sel_ret is not None:
                            aligned = pd.concat([cand_ret, sel_ret], axis=1).dropna()
                            if len(aligned) >= 20:
                                cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                                if not np.isnan(cv) and cv > MAX_PAIR_CORR:
                                    too_corr = True
                                    break
                if not too_corr:
                    selected_idx.append(idx)
                else:
                    skipped_corr += 1

            sat_picks = ranked.loc[selected_idx].copy().reset_index(drop=True)
            sat_filter_note = (
                f"嚴格篩出 {len(strict_pool)} 檔多頭龍頭股，經相關性去重（上限 {MAX_PAIR_CORR:.2f}，跳過 {skipped_corr} 檔同質標的）"
                f"後入選 {len(sat_picks)} / {target_sat_n} 檔（寧缺勿濫，缺額自動轉為現金）。"
            )
    else:
        sat_filter_note = "無法取得衛星候選股歷史報價，本期衛星部位暫保留為現金。"

# ==========================================
# 6. 組裝完整投資組合配置表（核心 0050 + 衛星龍頭 + 現金保留）
# ==========================================
core_budget = int(round(TOTAL_BUDGET * CORE_RATIO * pos_scale))
sat_unit_budget = int(round((TOTAL_BUDGET * SAT_RATIO) / TOP_N))  # 每檔固定 12,500 元

portfolio_rows = []

# 1) 核心部位：0050
if core_budget > 0:
    core_shares = int(core_budget // p0)
    core_est = int(round(core_shares * p0))
    portfolio_rows.append({
        "部位角色": f"核心 0050 ({int(CORE_RATIO * pos_scale * 100)}%)",
        "市場": "ETF",
        "代號": "0050",
        "名稱": "元大台灣50",
        "收盤價": round(p0, 2),
        "季線(60MA)": round(ma60_0, 2),
        "20%災難底線": "依大盤開關",
        "營收YoY(%)": "—",
        "累計YoY(%)": "—",
        "60日漲幅(%)": round(mom60_0050, 1),
        "120日漲幅(%)": round(mom120_0050, 1),
        "投信買超(張)": "—",
        "綜合評分": "主控核心",
        "目標預算(元)": core_budget,
        "建議零股股數": core_shares,
        "預估投入(元)": core_est,
    })

# 2) 衛星部位：龍頭動能 Top 4（或半倉 Top 2）
if not sat_picks.empty:
    for _, r in sat_picks.iterrows():
        px = float(r["Close"])
        shares = int(sat_unit_budget // px)
        est = int(round(shares * px))
        portfolio_rows.append({
            "部位角色": f"衛星龍頭 ({round(sat_unit_budget / TOTAL_BUDGET * 100, 1)}%)",
            "市場": r["Market"],
            "代號": r["Code"],
            "名稱": r["Name"],
            "收盤價": round(px, 2),
            "季線(60MA)": round(float(r["MA60"]), 2),
            "20%災難底線": round(px * (1.0 - DISASTER_SL_PCT), 2),
            "營收YoY(%)": round(float(r["RevYoY"]), 1),
            "累計YoY(%)": round(float(r["CumYoY"]), 1),
            "60日漲幅(%)": round(float(r["Mom60"]) * 100, 1),
            "120日漲幅(%)": round(float(r["Mom120"]) * 100, 1),
            "投信買超(張)": int(round(float(r["TrustNet"]) / 1000.0)),
            "綜合評分": round(float(r["FinalScore"]), 3),
            "目標預算(元)": sat_unit_budget,
            "建議零股股數": shares,
            "預估投入(元)": est,
        })

# 3) 現金保留列（計算未投入零頭與避險現金）
total_invested = sum(item["預估投入(元)"] for item in portfolio_rows)
cash_reserve = max(0, TOTAL_BUDGET - total_invested)
actual_invest_pct = round(total_invested / TOTAL_BUDGET * 100, 1)

portfolio_rows.append({
    "部位角色": f"現金保留 ({round(cash_reserve / TOTAL_BUDGET * 100, 1)}%)",
    "市場": "CASH",
    "代號": "TWD",
    "名稱": "避險現金 / 零股餘額",
    "收盤價": 1.00,
    "季線(60MA)": "—",
    "20%災難底線": "—",
    "營收YoY(%)": "—",
    "累計YoY(%)": "—",
    "60日漲幅(%)": "—",
    "120日漲幅(%)": "—",
    "投信買超(張)": "—",
    "綜合評分": "—",
    "目標預算(元)": cash_reserve,
    "建議零股股數": 0,
    "預估投入(元)": cash_reserve,
})

display_df = pd.DataFrame(portfolio_rows)

print("\n5/5 === v4.0 架構 1（50% 0050 擇時 + 50% 龍頭動能）最終配置清單 ===")
print(f"主開關狀態：{switch_title}")
print(f"實際建議投入：{total_invested:,} 元（{actual_invest_pct}%）｜保留現金：{cash_reserve:,} 元")
print(display_df.to_string(index=False))

# 匯出 CSV（無論滿倉或空手皆保證產生有效檔案）
display_df.to_csv("tw_all_free_picks.csv", index=False, encoding="utf-8-sig")

# ==========================================
# 7. 產生 HTML 雙引擎專業週報（自動辨識每月 14 號換股週）
# ==========================================
now_tw = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=8)
run_date = now_tw.strftime("%Y-%m-%d %H:%M (台北時間)")

# 判斷本週日是否為「每月 14 號後換股週」（14~20 號之間剛好涵蓋每月第一個營收後週日）
if 14 <= now_tw.day <= 20:
    week_badge_bg = "#fef3c7"
    week_badge_border = "#f59e0b"
    week_badge_fg = "#92400e"
    week_badge_text = "🔄【本月換股週（月營收已全數公告）】請依下方清單執行「0050 核心＋衛星龍頭」月頻再平衡。"
else:
    week_badge_bg = "#e0f2fe"
    week_badge_border = "#0284c7"
    week_badge_fg = "#075985"
    week_badge_text = "🛡️【每週例行巡檢週】本月原則續抱原持股（減少手續費與洗盤）；僅在上方「0050 主開關降倉／轉空手」或「舊持股收盤跌破 20% 災難底線」時調整部位。"

ref_notes_html = "".join(
    f'<li style="margin: 4px 0; color: #334155;">{msg}</li>' for msg in ref_notes
)

rows_html = ""
for idx, row in display_df.iterrows():
    role = str(row["部位角色"])
    if role.startswith("核心"):
        bg_color = "#eff6ff"
        role_bg, role_fg = "#1d4ed8", "#ffffff"
    elif role.startswith("現金"):
        bg_color = "#f8fafc"
        role_bg, role_fg = "#64748b", "#ffffff"
    else:
        bg_color = "#ffffff" if idx % 2 == 0 else "#fcfcfd"
        role_bg, role_fg = "#0f766e", "#ffffff"

    px_str = f"{row['收盤價']:.2f}" if row["代號"] != "TWD" else "—"
    ma60_str = f"{row['季線(60MA)']:.2f}" if isinstance(row["季線(60MA)"], (int, float)) else str(row["季線(60MA)"])
    sl_str = f"{row['20%災難底線']:.2f}" if isinstance(row["20%災難底線"], (int, float)) else str(row["20%災難底線"])

    yoy_str = f"{row['營收YoY(%)']:+.1f}%" if isinstance(row["營收YoY(%)"], (int, float)) else "—"
    cum_str = f"累計{row['累計YoY(%)']:+.1f}%" if isinstance(row["累計YoY(%)"], (int, float)) else ""
    m60_str = f"{row['60日漲幅(%)']:+.1f}%" if isinstance(row["60日漲幅(%)"], (int, float)) else "—"
    m120_str = f"半年{row['120日漲幅(%)']:+.1f}%" if isinstance(row["120日漲幅(%)"], (int, float)) else ""
    trust_str = f"{int(row['投信買超(張)']):+,} 張" if isinstance(row["投信買超(張)"], (int, float)) else "—"
    score_str = f"{row['綜合評分']:.3f}" if isinstance(row["綜合評分"], (int, float)) else str(row["綜合評分"])
    shares_str = f"{int(row['建議零股股數']):,} 股" if row["代號"] != "TWD" else "—"

    rows_html += f"""
      <tr style="background-color: {bg_color}; border-bottom: 1px solid #e2e8f0;">
        <td style="padding: 11px 8px; text-align: center;">
          <span style="display: inline-block; padding: 3px 7px; border-radius: 4px; background-color: {role_bg}; color: {role_fg}; font-size: 11px; font-weight: 700;">{role}</span>
        </td>
        <td style="padding: 11px 6px; text-align: center; font-weight: 700; color: #0f172a;">
          {row['代號']}<br><span style="font-size: 10px; color: #64748b; font-weight: 400;">{row['市場']}</span>
        </td>
        <td style="padding: 11px 6px; text-align: left; font-weight: 700; color: #0f172a;">{row['名稱']}</td>
        <td style="padding: 11px 6px; text-align: right; font-weight: 600; color: #0f172a;">{px_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #475569;">{ma60_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #16a34a; font-weight: 600;">{sl_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #dc2626; font-weight: 600;">
          {yoy_str}<br><span style="font-size: 11px; color: #64748b; font-weight: 400;">{cum_str}</span>
        </td>
        <td style="padding: 11px 6px; text-align: right; color: #0369a1; font-weight: 600;">
          {m60_str}<br><span style="font-size: 11px; color: #64748b; font-weight: 400;">{m120_str}</span>
        </td>
        <td style="padding: 11px 6px; text-align: right; color: #334155;">{trust_str}</td>
        <td style="padding: 11px 6px; text-align: right; color: #2563eb; font-weight: 700;">{score_str}</td>
        <td style="padding: 11px 6px; text-align: right; font-weight: 700; color: #0f172a;">{shares_str}</td>
        <td style="padding: 11px 8px; text-align: right; font-weight: 700; color: #0f172a;">{int(row['預估投入(元)']):,} 元</td>
      </tr>
    """

html_content = f"""
<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Noto Sans TC', sans-serif; background-color: #f1f5f9; padding: 20px; margin: 0;">
  <div style="max-width: 1100px; margin: 0 auto; background-color: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);">

    <!-- 頂部標題 -->
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); color: #ffffff; padding: 22px 26px;">
      <h2 style="margin: 0 0 6px 0; font-size: 21px;">📊 台股雙引擎量化週報 v4.0｜50% 0050 擇時 ＋ 50% 龍頭動能 Top {TOP_N}</h2>
      <p style="margin: 0; font-size: 13px; color: #cbd5e1;">
        產生時間：{run_date} &nbsp;|&nbsp; 總預算：{TOTAL_BUDGET:,} 元 &nbsp;|&nbsp; 三因子：純複合動能 45% ／ 持續營收 35% ／ 投信籌碼 20%
      </p>
    </div>

    <!-- 換股週 vs 巡檢週 提示條 -->
    <div style="padding: 12px 26px; background-color: {week_badge_bg}; border-bottom: 2px solid {week_badge_border}; color: {week_badge_fg}; font-size: 13px; font-weight: 700;">
      {week_badge_text}
    </div>

    <!-- 0050 主控開關區塊 -->
    <div style="padding: 18px 26px; background-color: #f8fafc; border-bottom: 1px solid #e2e8f0;">
      <div style="padding: 14px 18px; background-color: #ffffff; border: 1px solid #e2e8f0; border-left: 6px solid {switch_color}; border-radius: 6px;">
        <div style="font-size: 17px; font-weight: 700; color: {switch_color}; margin-bottom: 6px;">
          {switch_title}
        </div>
        <div style="font-size: 13px; color: #334155; line-height: 1.6;">
          <strong>判定依據：</strong>{switch_reason}<br>
          <strong>操作指令：</strong>{switch_action}<br>
          <strong>0050 均線位階：</strong>現價 <strong>{p0:.2f}</strong> ｜ 月線(20MA) {ma20_0:.2f} ｜ 季線(60MA) {ma60_0:.2f} ｜ 半年線(120MA) {ma120_0:.2f}<br>
          <strong>本期實際試算：</strong>建議投入 <strong>{total_invested:,} 元（{actual_invest_pct}%）</strong> ｜ 保留現金 <strong>{cash_reserve:,} 元</strong>
        </div>
      </div>
    </div>

    <!-- 投資組合配置主表格 -->
    <div style="padding: 20px 26px; overflow-x: auto;">
      <div style="font-size: 14px; font-weight: 700; color: #0f172a; margin-bottom: 10px;">
        📌 本期雙引擎配置與零股試算清單
      </div>
      <table style="width: 100%; border-collapse: collapse; min-width: 920px; font-size: 13px;">
        <thead>
          <tr style="background-color: #e2e8f0; color: #1e293b;">
            <th style="padding: 10px 8px; text-align: center;">部位角色</th>
            <th style="padding: 10px 6px; text-align: center;">代號</th>
            <th style="padding: 10px 6px; text-align: left;">名稱</th>
            <th style="padding: 10px 6px; text-align: right;">收盤價</th>
            <th style="padding: 10px 6px; text-align: right;">季線(60MA)</th>
            <th style="padding: 10px 6px; text-align: right;">20%災難底線</th>
            <th style="padding: 10px 6px; text-align: right;">營收成長</th>
            <th style="padding: 10px 6px; text-align: right;">60/120日動能</th>
            <th style="padding: 10px 6px; text-align: right;">投信買超</th>
            <th style="padding: 10px 6px; text-align: right;">評分</th>
            <th style="padding: 10px 6px; text-align: right;">建議股數</th>
            <th style="padding: 10px 8px; text-align: right;">預估金額</th>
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

    <!-- 輔助總經儀表板（僅供參考，不干擾 0050 主開關） -->
    <div style="padding: 16px 26px 20px 26px; background-color: #f8fafc; border-top: 1px solid #e2e8f0;">
      <div style="font-size: 13px; font-weight: 700; color: #334155; margin-bottom: 10px;">
        🧭 輔助總經與市場情緒儀表板（僅供人工參考，不干擾上方 0050 主控開關）
      </div>
      <table style="width: 100%; border-collapse: separate; border-spacing: 8px 0; margin: 0 -8px;">
        <tr>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {br_color}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">台股內部寬度</div>
            <div style="font-size: 13px; font-weight: 700; color: {br_color}; margin: 3px 0;">{br_title}</div>
            <div style="font-size: 11px; color: #475569;">{br_detail}</div>
          </td>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {fx_color}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">外資熱錢 (台幣)</div>
            <div style="font-size: 13px; font-weight: 700; color: {fx_color}; margin: 3px 0;">{fx_title}</div>
            <div style="font-size: 11px; color: #475569;">{fx_detail}</div>
          </td>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {us_color}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">美股科技 (費半/TSM)</div>
            <div style="font-size: 13px; font-weight: 700; color: {us_color}; margin: 3px 0;">{us_title}</div>
            <div style="font-size: 11px; color: #475569;">{us_detail}</div>
          </td>
          <td style="width: 25%; background: #ffffff; border: 1px solid #e2e8f0; border-top: 3px solid {risk_color}; border-radius: 6px; padding: 10px; vertical-align: top;">
            <div style="font-size: 11px; color: #64748b;">風險情緒 (VIX/美債)</div>
            <div style="font-size: 13px; font-weight: 700; color: {risk_color}; margin: 3px 0;">{risk_title}</div>
            <div style="font-size: 11px; color: #475569;">{risk_detail}</div>
          </td>
        </tr>
      </table>

      <div style="margin-top: 12px; padding: 10px 14px; background-color: #ffffff; border: 1px dashed #cbd5e1; border-radius: 6px; font-size: 12px;">
        <ul style="margin: 2px 0 2px 18px; padding: 0;">
          {ref_notes_html}
        </ul>
      </div>
    </div>

    <!-- 實戰操作鐵律頁尾 -->
    <div style="padding: 14px 26px; background-color: #f1f5f9; border-top: 1px solid #e2e8f0; font-size: 12px; color: #475569; line-height: 1.6;">
      <strong>執行紀律備忘：</strong>
      1. 衛星股依 5 年實證取消 12% 緊停損與固定停利上限，避免在主升段遭洗盤；僅以 20% 災難底線防範極端黑天鵝。&nbsp;
      2. 舊持股於每月 14 號換股週若仍在強勢名單或未跌破季線，可優先續抱省下雙邊稅費。&nbsp;
      3. 上櫃連線狀態：{tpex_status}
    </div>
  </div>
</body>
</html>
"""

with open("report.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("\n已成功匯出 tw_all_free_picks.csv 與 report.html")
