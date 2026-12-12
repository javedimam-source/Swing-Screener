import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from io import StringIO

st.set_page_config(page_title="Swing Screener", layout="wide")
st.title("📈 2–3 Day Swing Screener")

# --- 1. Fetch Tickers (S&P 500, S&P 400, NASDAQ-100) ---
@st.cache_data(ttl=86400)
def get_universe_tickers():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    tickers = set()
    sources = [
        ("https://wikipedia.org", "Symbol"),
        ("https://wikipedia.org", "Symbol"),
        ("https://wikipedia.org", "Ticker"),
    ]
    for url, col in sources:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            tables = pd.read_html(StringIO(resp.text))
            for t in tables:
                if col in t.columns:
                    syms = t[col].astype(str).str.strip().str.replace(".", "-", regex=False).tolist()
                    tickers.update(syms)
                    break
        except Exception:
            continue

    # Fallback liquid tickers in case Wikipedia blocks a cloud IP
    if not tickers:
        tickers.update([
            "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD", "AVGO", "NFLX",
            "CRM", "ADBE", "QCOM", "INTC", "MU", "AMAT", "LRCX", "KLAC", "PANW", "CRWD",
            "SNOW", "PLTR", "COIN", "SQ", "SHOP", "UBER", "ABNB", "DKNG", "ROKU", "NET"
        ])

    return sorted([t for t in tickers if t.replace("-", "").isalpha()])

# --- 2. Screen Stocks ---
@st.cache_data(ttl=900)
def run_screener(tickers, min_vol=1_200_000, min_price=10.0):
    if not tickers:
        return pd.DataFrame()

    data = yf.download(
        tickers, period="3mo", interval="1d", group_by="ticker", threads=True, progress=False
    )
    results = []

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

            # Liquidity & Price Filter
            if curr_price < min_price or avg_vol_20 < min_vol:
                continue

            # Trend & Momentum (EMA 9 > EMA 21, Price > SMA 50)
            ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
            ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            sma50 = float(close.tail(50).mean())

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

            # Swing Setup Criteria
            if (curr_price > sma50) and (ema9 > ema21) and (2.0 <= atr_pct <= 6.5) and (45 <= rsi14 <= 68):
                target_price = curr_price + (1.75 * atr14)
                stop_loss = curr_price - (1.0 * atr14)
                upside_pct = ((target_price - curr_price) / curr_price) * 100

                if 4.0 <= upside_pct <= 8.5:
                    results.append({
                        "Ticker": ticker,
                        "Price": round(curr_price, 2),
                        "Target (2-3d)": round(target_price, 2),
                        "Upside %": round(upside_pct, 2),
                        "Stop Loss": round(stop_loss, 2),
                        "ATR %": round(atr_pct, 2),
                        "RSI": round(rsi14, 1),
                        "Avg Vol (M)": round(avg_vol_20 / 1_000_000, 2),
                    })
        except Exception:
            continue

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(by="Upside %", ascending=False).reset_index(drop=True)
    return res_df

# --- 3. Interactive Candlestick + Volume Chart ---
def plot_candlestick(ticker, interval="15m", period="5d"):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.05, row_heights=[0.75, 0.25]
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price"
    ), row=1, col=1)

    colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], marker_color=colors, name="Volume"
    ), row=2, col=1)

    fig.update_layout(
        title=f"{ticker} ({interval} Chart)",
        xaxis_rangeslider_visible=False,
        height=500,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

# --- UI Layout ---
col1, col2 = st.columns([1, 1])
with col1:
    min_vol_m = st.number_input("Min 20d Avg Vol (Millions)", value=1.2, step=0.2)
with col2:
    if st.button("🔄 Refresh Screener", use_container_width=True):
        st.cache_data.clear()

with st.spinner("Scanning large & mid-cap stocks..."):
    universe = get_universe_tickers()
    matches = run_screener(universe, min_vol=int(min_vol_m * 1_000_000))

if matches.empty:
    st.warning("No stocks matched the exact 4%–8% swing criteria right now. Try lowering the volume filter.")
else:
    st.subheader(f"Top Swing Setups ({len(matches)} found)")
    st.dataframe(matches, use_container_width=True, hide_index=True)

    selected_ticker = st.selectbox("Select a stock to inspect chart:", matches["Ticker"].tolist())
    timeframe = st.radio("Chart Interval:", ["15m", "1h", "1d"], horizontal=True)
    period_map = {"15m": "5d", "1h": "1mo", "1d": "6mo"}

    if selected_ticker:
        plot_candlestick(selected_ticker, interval=timeframe, period=period_map[timeframe])
