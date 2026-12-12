import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from io import StringIO

st.set_page_config(page_title="Swing Screener Pro", layout="wide")
st.title("📈 2–3 Day Swing Screener Pro")

# --- 1. Fetch Full Ticker Universe ---
@st.cache_data(ttl=86400)
def get_universe_tickers():
    tickers = set()

    try:
        from pytickersymbols import PyTickerSymbols
        stock_data = PyTickerSymbols()
        for index_name in ["S&P 500", "S&P 400", "NASDAQ 100"]:
            for stock in stock_data.get_stocks_by_index(index_name):
                sym = stock.get("symbol", "").strip().replace(".", "-")
                if sym:
                    tickers.add(sym)
    except Exception:
        pass

    if len(tickers) < 500:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        base = "https://" + "en.wikipedia.org" + "/wiki/"
        pages = [
            ("List_of_S%26P_500_companies", "Symbol"),
            ("List_of_S%26P_400_companies", "Symbol"),
            ("Nasdaq-100", "Ticker"),
        ]
        for slug, col in pages:
            try:
                resp = requests.get(base + slug, headers=headers, timeout=12)
                tables = pd.read_html(StringIO(resp.text))
                for t in tables:
                    if col in t.columns:
                        syms = (
                            t[col]
                            .astype(str)
                            .str.strip()
                            .str.replace(".", "-", regex=False)
                            .tolist()
                        )
                        tickers.update(syms)
                        break
            except Exception:
                continue

    return sorted([t for t in tickers if t.replace("-", "").isalpha() and 1 <= len(t) <= 5])

# --- 2. Download Market Data Once ---
@st.cache_data(ttl=900)
def fetch_market_data(tickers):
    if not tickers:
        return pd.DataFrame()
    return yf.download(
        tickers, period="4mo", interval="1d", group_by="ticker", threads=True, progress=False
    )

# --- 3. Screen Current Stocks + Momentum Ranking ---
def run_screener(
    data,
    tickers,
    min_vol=1_200_000,
    min_price=10.0,
    min_upside=4.0,
    max_upside=8.5,
    rsi_range=(40, 72),
    require_uptrend=True,
):
    results = []
    if data.empty:
        return pd.DataFrame()

    for ticker in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if ticker not in data.columns.get_level_values(0):
                    continue
                df = data[ticker].dropna()
            else:
                df = data.dropna()

            if len(df) < 50:
                continue

            close = df["Close"]
            high = df["High"]
            low = df["Low"]
            vol = df["Volume"]

            curr_price = float(close.iloc[-1])
            avg_vol_20 = float(vol.tail(20).mean())
            curr_vol = float(vol.iloc[-1])

            if curr_price < min_price or avg_vol_20 < min_vol:
                continue

            ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
            ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            sma50 = float(close.tail(50).mean())

            if require_uptrend and not (curr_price > sma50 and ema9 > ema21):
                continue

            # 14-day ATR
            tr = pd.concat([
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            ], axis=1).max(axis=1)
            atr14 = float(tr.tail(14).mean())
            atr_pct = (atr14 / curr_price) * 100

            # RSI (14)
            delta = close.diff()
            gain = float(delta.clip(lower=0).tail(14).mean())
            loss = float(-delta.clip(upper=0).tail(14).mean())
            rs = gain / loss if loss != 0 else 0
            rsi14 = 100 - (100 / (1 + rs))

            if not (rsi_range[0] <= rsi14 <= rsi_range[1]):
                continue

            # Momentum Score (5d return % + relative volume + RSI strength)
            ret_5d = ((curr_price - float(close.iloc[-6])) / float(close.iloc[-6])) * 100
            rel_vol = curr_vol / avg_vol_20
            momentum_score = round((ret_5d * 1.5) + (rel_vol * 10) + (rsi14 * 0.3), 1)

            # Exact Entry, Target & Stop Loss
            entry_price = curr_price
            target_price = entry_price + (1.75 * atr14)
            stop_loss = entry_price - (1.0 * atr14)
            upside_pct = ((target_price - entry_price) / entry_price) * 100

            if min_upside <= upside_pct <= max_upside:
                results.append({
                    "Ticker": ticker,
                    "Momentum": momentum_score,
                    "Entry": round(entry_price, 2),
                    "Target (2-3d)": round(target_price, 2),
                    "Upside %": round(upside_pct, 2),
                    "Stop Loss": round(stop_loss, 2),
                    "5d Ret %": round(ret_5d, 2),
                    "Rel Vol": round(rel_vol, 2),
                    "RSI": round(rsi14, 1),
                    "Avg Vol (M)": round(avg_vol_20 / 1_000_000, 2),
                })
        except Exception:
            continue

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(by="Momentum", ascending=False).reset_index(drop=True)
        res_df.index = res_df.index + 1
        res_df.index.name = "Rank"
    return res_df

# --- 4. Backtest Past Picks & P&L (Last 15 Trading Days) ---
@st.cache_data(ttl=900)
def run_past_performance(_data, tickers, min_vol=1_200_000, min_upside=4.0, max_upside=8.5, rsi_range=(40, 72)):
    trades = []
    if _data.empty:
        return pd.DataFrame()

    # Check signals from 18 trading days ago up to 4 trading days ago (allowing 3-day exit)
    for ticker in tickers:
        try:
            if isinstance(_data.columns, pd.MultiIndex):
                if ticker not in _data.columns.get_level_values(0):
                    continue
                df = _data[ticker].dropna()
            else:
                df = _data.dropna()

            if len(df) < 75:
                continue

            close = df["Close"]
            high = df["High"]
            low = df["Low"]
            vol = df["Volume"]

            ema9 = close.ewm(span=9, adjust=False).mean()
            ema21 = close.ewm(span=21, adjust=False).mean()
            sma50 = close.rolling(50).mean()
            avg_vol_20 = vol.rolling(20).mean()

            tr = pd.concat([
                high - low,
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            ], axis=1).max(axis=1)
            atr14 = tr.rolling(14).mean()

            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = -delta.clip(upper=0).rolling(14).mean()
            rsi14 = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

            # Scan historical entry bars (index -18 to -4)
            start_idx = len(df) - 18
            end_idx = len(df) - 3
            cooldown = 0

            for i in range(start_idx, end_idx):
                if cooldown > 0:
                    cooldown -= 1
                    continue

                c_price = float(close.iloc[i])
                v_avg = float(avg_vol_20.iloc[i])
                atr_val = float(atr14.iloc[i])
                rsi_val = float(rsi14.iloc[i])

                if np.isnan(atr_val) or np.isnan(rsi_val) or v_avg < min_vol or c_price < 10.0:
                    continue

                if not (c_price > float(sma50.iloc[i]) and float(ema9.iloc[i]) > float(ema21.iloc[i])):
                    continue

                if not (rsi_range[0] <= rsi_val <= rsi_range[1]):
                    continue

                target = c_price + (1.75 * atr_val)
                stop = c_price - (1.0 * atr_val)
                upside = ((target - c_price) / c_price) * 100

                if min_upside <= upside <= max_upside:
                    entry_date = df.index[i].strftime("%Y-%m-%d")
                    exit_date = df.index[i + 3].strftime("%Y-%m-%d")
                    exit_price = float(close.iloc[i + 3])
                    status = "3-Day Exit"

                    # Simulate intraday high/low over next 3 trading days
                    for d in range(1, 4):
                        day_high = float(high.iloc[i + d])
                        day_low = float(low.iloc[i + d])
                        if day_low <= stop:
                            exit_price = stop
                            exit_date = df.index[i + d].strftime("%Y-%m-%d")
                            status = "Stopped Out"
                            break
                        if day_high >= target:
                            exit_price = target
                            exit_date = df.index[i + d].strftime("%Y-%m-%d")
                            status = "Target Hit"
                            break

                    pnl_pct = ((exit_price - c_price) / c_price) * 100
                    trades.append({
                        "Entry Date": entry_date,
                        "Exit Date": exit_date,
                        "Ticker": ticker,
                        "Entry ($)": round(c_price, 2),
                        "Exit ($)": round(exit_price, 2),
                        "Outcome": status,
                        "P&L %": round(pnl_pct, 2),
                    })
                    cooldown = 3  # Avoid overlapping trades on same ticker
        except Exception:
            continue

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(by=["Entry Date", "P&L %"], ascending=[False, False]).reset_index(drop=True)
