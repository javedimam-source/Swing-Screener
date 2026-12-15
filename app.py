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

@st.cache_data(ttl=86400)
def get_universe_tickers():
    tickers = set()
    try:
        from pytickersymbols import PyTickerSymbols
        stock_data = PyTickerSymbols()
        for idx in ["S&P 500", "NASDAQ 100"]:
            for s in stock_data.get_stocks_by_index(idx):
                sym = s.get("symbol", "").strip().replace(".", "-")
                if sym:
                    tickers.add(sym)
    except Exception:
        pass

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
            for t in pd.read_html(StringIO(resp.text)):
                if col in t.columns:
                    tickers.update(
                        t[col].astype(str).str.strip().str.replace(".", "-", regex=False).tolist()
                    )
                    break
        except Exception:
            continue

    return sorted([t for t in tickers if t.replace("-", "").isalpha() and 1 <= len(t) <= 5])

@st.cache_data(ttl=900)
def fetch_market_data(tickers):
    if not tickers:
        return pd.DataFrame()
    return yf.download(tickers, period="4mo", interval="1d", group_by="ticker", threads=True, progress=False)

def get_ticker_df(data, ticker):
    if isinstance(data.columns, pd.MultiIndex):
        return data[ticker].dropna() if ticker in data.columns.get_level_values(0) else pd.DataFrame()
    return data.dropna()

def compute_indicators(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    sma50 = c.rolling(50).mean()
    avg_vol = v.rolling(20).mean()
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rsi14 = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    return ema9, ema21, sma50, avg_vol, atr14, rsi14

def check_signal(df, i, ema9, ema21, sma50, avg_vol, atr14, rsi14, mode, min_vol, min_up, max_up, rsi_rng, req_up):
    c_price = float(df["Close"].iloc[i])
    c_high = float(df["High"].iloc[i])
    c_low = float(df["Low"].iloc[i])
    v_avg = float(avg_vol.iloc[i])
    atr_v = float(atr14.iloc[i])
    rsi_v = float(rsi14.iloc[i])
    if np.isnan(atr_v) or np.isnan(rsi_v) or c_price < 10.0 or v_avg < min_vol:
        return None
    if mode == "Momentum Breakouts":
        if req_up and not (c_price > float(sma50.iloc[i]) and float(ema9.iloc[i]) > float(ema21.iloc[i])):
            return None
        if not (rsi_rng[0] <= rsi_v <= rsi_rng[1]):
            return None
        stop = c_price - (1.0 * atr_v)
    else:
        p_low, p_high = float(df["Low"].iloc[i - 1]), float(df["High"].iloc[i - 1])
        ema21_v = float(ema21.iloc[i])
        sma50_v = float(sma50.iloc[i])
        recent_high = float(df["High"].iloc[max(0, i - 10):i].max())
        if req_up and not (c_price > sma50_v):
            return None
        # 1. Must be a real pullback from recent 10-day high (at least 0.8 ATR off peak)
        pulled_back = (recent_high - min(c_low, p_low)) >= (0.8 * atr_v)
        # 2. Swing low must physically kiss EMA21 or SMA50 (within +0.5% above to -1.5% below)
        swing_low = min(c_low, p_low)
        near_ema21 = (ema21_v * 0.985) <= swing_low <= (ema21_v * 1.005)
        near_sma50 = (sma50_v * 0.985) <= swing_low <= (sma50_v * 1.005)
        active_support = ema21_v if near_ema21 else sma50_v
        # 3. Anti-chase cap: Entry price must still be close to support (within 1.2 ATR)
        not_extended = (c_price - active_support) <= (1.2 * atr_v)
        # 4. Strong bullish reversal candle closing in top 40% of range above yesterday's high
        candle_rng = max(c_high - c_low, 1e-6)
        strong_close = ((c_price - c_low) / candle_rng) >= 0.60
        bounced = (
            (c_low >= p_low * 0.995)
            and (c_price > p_high)
            and strong_close
            and (float(df["Volume"].iloc[i]) > float(df["Volume"].iloc[i - 1]))
        )
        if not (pulled_back and (near_ema21 or near_sma50) and not_extended and bounced and (35 <= rsi_v <= 60)):
            return None
        stop = max(swing_low * 0.995, c_price - (1.0 * atr_v))
    target = c_price + (1.75 * atr_v)
    upside = ((target - c_price) / c_price) * 100
    if not (min_up <= upside <= max_up):
        return None
    return c_price, target, stop, upside, rsi_v, v_avg

def run_screener(data, tickers, mode, min_vol, min_up, max_up, rsi_rng, req_up):
    results = []
    if data.empty:
        return pd.DataFrame()
    for ticker in tickers:
        try:
            df = get_ticker_df(data, ticker)
            if len(df) < 55:
                continue
            ema9, ema21, sma50, avg_vol, atr14, rsi14 = compute_indicators(df)
            sig = check_signal(df, len(df) - 1, ema9, ema21, sma50, avg_vol, atr14, rsi14, mode, min_vol, min_up, max_up, rsi_rng, req_up)
            if sig:
                entry, target, stop, upside, rsi_v, v_avg = sig
                ret_5d = ((entry - float(df["Close"].iloc[-6])) / float(df["Close"].iloc[-6])) * 100
                rel_vol = float(df["Volume"].iloc[-1]) / v_avg
                mom = round((ret_5d * 1.5) + (rel_vol * 10) + (rsi_v * 0.3), 1)
                results.append({"Ticker": ticker, "Momentum": mom, "Entry": round(entry, 2), "Target (2-3d)": round(target, 2), "Upside %": round(upside, 2), "Stop Loss": round(stop, 2), "5d Ret %": round(ret_5d, 2), "Rel Vol": round(rel_vol, 2), "RSI": round(rsi_v, 1), "Avg Vol (M)": round(v_avg / 1e6, 2)})
        except Exception:
            continue
    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(by="Momentum", ascending=False).reset_index(drop=True)
        res_df.index = res_df.index + 1
        res_df.index.name = "Rank"
    return res_df

@st.cache_data(ttl=900)
def run_past_performance(_data, tickers, mode, min_vol, min_up, max_up, rsi_rng):
    trades = []
    if _data.empty:
        return pd.DataFrame()
    for ticker in tickers:
        try:
            df = get_ticker_df(_data, ticker)
            if len(df) < 75:
                continue
            ema9, ema21, sma50, avg_vol, atr14, rsi14 = compute_indicators(df)
            cooldown = 0
            for i in range(len(df) - 18, len(df) - 3):
                if cooldown > 0:
                    cooldown -= 1
                    continue
                sig = check_signal(df, i, ema9, ema21, sma50, avg_vol, atr14, rsi14, mode, min_vol, min_up, max_up, rsi_rng, True)
                if not sig:
                    continue
                entry, target, stop, _, _, _ = sig
                exit_date, exit_price, status = df.index[i + 3].strftime("%Y-%m-%d"), float(df["Close"].iloc[i + 3]), "3-Day Exit"
                for d in range(1, 4):
                    if float(df["Low"].iloc[i + d]) <= stop:
                        exit_price, exit_date, status = stop, df.index[i + d].strftime("%Y-%m-%d"), "Stopped Out"
                        break
                    if float(df["High"].iloc[i + d]) >= target:
                        exit_price, exit_date, status = target, df.index[i + d].strftime("%Y-%m-%d"), "Target Hit"
                        break
                trades.append({"Entry Date": df.index[i].strftime("%Y-%m-%d"), "Exit Date": exit_date, "Ticker": ticker, "Entry ($)": round(entry, 2), "Exit ($)": round(exit_price, 2), "Outcome": status, "P&L %": round(((exit_price - entry) / entry) * 100, 2)})
                cooldown = 3
        except Exception:
            continue
    t_df = pd.DataFrame(trades)
    return t_df.sort_values(by=["Entry Date", "P&L %"], ascending=[False, False]).reset_index(drop=True) if not t_df.empty else t_df

def plot_chart(ticker, entry, target, stop, interval="15m", period="5d"):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.75, 0.25])
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA9"], mode="lines", line=dict(color="#ffd54f", width=1.2), name="EMA 9"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA21"], mode="lines", line=dict(color="#ba68c8", width=1.2), name="EMA 21"), row=1, col=1)
    if len(df) >= 50:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], mode="lines", line=dict(color="#4fc3f7", width=1.4), name="SMA 50"), row=1, col=1)
    fig.add_hline(y=entry, line_dash="solid", line_color="#29b6f6", line_width=2, annotation_text=f"ENTRY: ${entry:.2f}", row=1, col=1)
    fig.add_hline(y=target, line_dash="dash", line_color="#00e676", line_width=1.5, annotation_text=f"TARGET: ${target:.2f}", row=1, col=1)
    fig.add_hline(y=stop, line_dash="dash", line_color="#ff5252", line_width=1.5, annotation_text=f"STOP: ${stop:.2f}", row=1, col=1)
    colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors, showlegend=False), row=2, col=1)
    if interval in ["15m", "1h"]:
        fig.update_xaxes(type="category", nticks=8)
    fig.update_layout(xaxis_rangeslider_visible=False, height=460, margin=dict(l=10, r=10, t=25, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)

strategy_mode = st.radio("Setup Strategy Mode:", ["Momentum Breakouts", "Confirmed Support Bounces"], horizontal=True)
with st.expander("⚙️ Screener Filter Settings", expanded=False):
    c1, c2 = st.columns(2)
    min_vol_m = c1.number_input("Min 20d Avg Vol (Millions)", value=1.2, step=0.2)
    upside_range = c1.slider("Target Upside % (2–3d)", 2.0, 12.0, (4.0, 8.5), step=0.5)
    rsi_range = c2.slider("RSI (14) Range", 20, 85, (40, 72))
    require_uptrend = c2.checkbox("Require Primary Uptrend (Price > SMA50)", value=True)

if st.button("🔄 Refresh Market Data", use_container_width=True):
    st.cache_data.clear()

with st.spinner("Loading market data..."):
    universe = get_universe_tickers()
    market_data = fetch_market_data(universe)

tab1, tab2 = st.tabs(["🎯 Current Picks & Charts", "📊 Past Picks & P&L"])

with tab1:
    matches = run_screener(market_data, universe, strategy_mode, int(min_vol_m * 1e6), upside_range[0], upside_range[1], rsi_range, require_uptrend)
    st.caption(f"Universe scanned: **{len(universe)}** stocks • Mode: **{strategy_mode}**")
    if matches.empty:
        st.warning(f"No stocks matched **{strategy_mode}** right now. Try switching modes or widening your filter settings.")
    else:
        st.subheader(f"🏆 Momentum Ranking ({len(matches)} Setups)")
        st.dataframe(matches, use_container_width=True)
        st.subheader("📉 Collapsible Setup Charts (Tap to Expand)")
        chart_tf = st.radio("Chart Timeframe:", ["15m", "1h", "1d"], horizontal=True)
        period_map = {"15m": "5d", "1h": "1mo", "1d": "6mo"}
        for rank, row in matches.head(15).iterrows():
            label = f"#{rank} {row['Ticker']} | Entry: ${row['Entry']} → Target: ${row['Target (2-3d)']} (+{row['Upside %']}%) | Mom: {row['Momentum']}"
            with st.expander(label, expanded=(rank == 1)):
                m1, m2, m3 = st.columns(3)
                m1.metric("Exact Entry", f"${row['Entry']}")
                m2.metric("2–3d Target", f"${row['Target (2-3d)']}", f"+{row['Upside %']}%")
                m3.metric("Stop Loss", f"${row['Stop Loss']}", f"RSI {row['RSI']}")
                plot_chart(row["Ticker"], row["Entry"], row["Target (2-3d)"], row["Stop Loss"], chart_tf, period_map[chart_tf])

with tab2:
    st.subheader(f"📊 Historical Performance: {strategy_mode}")
    past_trades = run_past_performance(market_data, universe, strategy_mode, int(min_vol_m * 1e6), upside_range[0], upside_range[1], rsi_range)
    if past_trades.empty:
        st.info("No historical trades triggered under the current filter settings.")
    else:
        wins = len(past_trades[past_trades["P&L %"] > 0])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Signals", f"{len(past_trades)}")
        c2.metric("Win Rate", f"{(wins / len(past_trades)) * 100:.1f}%")
        c3.metric("Avg Return / Trade", f"{past_trades['P&L %'].mean():+.2f}%")
        c4.metric("Cumulative P&L %", f"{past_trades['P&L %'].sum():+.2f}%")
        st.dataframe(past_trades.style.map(lambda v: f"color: {'#00e676' if v > 0 else ('#ff5252' if v < 0 else 'white')}; font-weight: bold", subset=["P&L %"]), use_container_width=True, hide_index=True)
