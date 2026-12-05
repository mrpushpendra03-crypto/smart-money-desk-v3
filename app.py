import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

st.set_page_config(page_title="Smart Money Desk V3", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top:1rem; padding-bottom:2rem;}
[data-testid="stMetric"] {background:#111827; padding:12px; border-radius:10px;}
</style>
""", unsafe_allow_html=True)

st.title("📊 Smart Money Desk V3")
st.caption("Multi-market research • Multi-timeframe structure • Strategy Builder • Backtesting Lab")
st.warning("Research prototype only. No live execution. Backtest results are simulations, not predictions or guaranteed accuracy.")

with st.sidebar:
    st.header("Market Workspace")
    market = st.selectbox("Asset class", ["Crypto", "Forex", "US Stocks", "US Indices", "Metals", "Energy", "USD"])
    symbol = st.text_input("Symbol / ticker", value={"Crypto":"BTCUSD","Forex":"EURUSD","US Stocks":"NVDA","US Indices":"NAS100","Metals":"XAUUSD","Energy":"WTI","USD":"DXY"}[market])
    base_tf = st.selectbox("Execution timeframe", ["5min", "15min", "30min", "1h"], index=0)
    st.caption("Live multi-asset feed is not connected yet. Upload historical OHLCV CSV to run the research engine.")

tabs = st.tabs(["Market Data", "SMC Analysis", "Strategy Builder", "Backtesting Lab", "Roadmap"])

def normalize_csv(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip().lower() for c in df.columns]
    aliases = {"timestamp":"time","datetime":"time","date":"time","vol":"volume"}
    df = df.rename(columns=aliases)
    required = ["time","open","high","low","close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("CSV must contain: time, open, high, low, close. Missing: " + ", ".join(missing))
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df

def add_structure(df, swing):
    x = df.copy()
    x["swing_high"] = x["high"].rolling(swing*2+1, center=True).apply(lambda a: float(a[swing] == np.max(a)), raw=True).fillna(0).astype(bool)
    x["swing_low"] = x["low"].rolling(swing*2+1, center=True).apply(lambda a: float(a[swing] == np.min(a)), raw=True).fillna(0).astype(bool)
    # Shift pivots one bar to prevent using a pivot before it is confirmed.
    x["confirmed_high"] = x["high"].where(x["swing_high"]).shift(swing)
    x["confirmed_low"] = x["low"].where(x["swing_low"]).shift(swing)
    x["last_swing_high"] = x["confirmed_high"].ffill()
    x["last_swing_low"] = x["confirmed_low"].ffill()
    x["bos_up"] = (x["close"] > x["last_swing_high"]) & (x["close"].shift(1) <= x["last_swing_high"].shift(1))
    x["bos_down"] = (x["close"] < x["last_swing_low"]) & (x["close"].shift(1) >= x["last_swing_low"].shift(1))
    x["ema"] = x["close"].ewm(span=9, adjust=False).mean()
    x["vol_avg"] = x["volume"].rolling(20).mean()
    x["bull_engulf"] = (x["close"] > x["open"]) & (x["close"].shift(1) < x["open"].shift(1)) & (x["close"] >= x["open"].shift(1)) & (x["open"] <= x["close"].shift(1))
    x["bear_engulf"] = (x["close"] < x["open"]) & (x["close"].shift(1) > x["open"].shift(1)) & (x["open"] >= x["close"].shift(1)) & (x["close"] <= x["open"].shift(1))
    x["sweep_low"] = (x["low"] < x["low"].shift(1).rolling(10).min()) & (x["close"] > x["low"].shift(1).rolling(10).min())
    x["sweep_high"] = (x["high"] > x["high"].shift(1).rolling(10).max()) & (x["close"] < x["high"].shift(1).rolling(10).max())
    return x

def resample_ohlcv(df, rule):
    z = df.set_index("time").resample(rule).agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna(subset=["open","high","low","close"]).reset_index()
    return z

def run_backtest(d, side_mode, rr, sl_lookback, fee_bps, slippage_bps, use_ema, use_sweep, use_bos, use_engulf):
    x = d.copy()
    long_ok = pd.Series(True, index=x.index)
    short_ok = pd.Series(True, index=x.index)
    if use_ema:
        long_ok &= x["close"] > x["ema"]
        short_ok &= x["close"] < x["ema"]
    if use_sweep:
        long_ok &= x["sweep_low"]
        short_ok &= x["sweep_high"]
    if use_bos:
        long_ok &= x["bos_up"]
        short_ok &= x["bos_down"]
    if use_engulf:
        long_ok &= x["bull_engulf"]
        short_ok &= x["bear_engulf"]
    if side_mode == "Long only":
        short_ok[:] = False
    elif side_mode == "Short only":
        long_ok[:] = False

    trades = []
    i = max(30, sl_lookback + 2)
    while i < len(x)-1:
        direction = 1 if bool(long_ok.iloc[i]) else (-1 if bool(short_ok.iloc[i]) else 0)
        if direction == 0:
            i += 1
            continue
        entry_i = i + 1
        entry = float(x["open"].iloc[entry_i])
        if direction == 1:
            stop = float(x["low"].iloc[max(0,i-sl_lookback+1):i+1].min())
            risk = entry-stop
            target = entry + rr*risk
        else:
            stop = float(x["high"].iloc[max(0,i-sl_lookback+1):i+1].max())
            risk = stop-entry
            target = entry - rr*risk
        if not np.isfinite(risk) or risk <= 0:
            i += 1
            continue
        outcome, exit_price, exit_i = "Open", float(x["close"].iloc[-1]), len(x)-1
        for j in range(entry_i, len(x)):
            hi, lo = float(x["high"].iloc[j]), float(x["low"].iloc[j])
            hit_sl = lo <= stop if direction == 1 else hi >= stop
            hit_tp = hi >= target if direction == 1 else lo <= target
            if hit_sl and hit_tp:
                outcome, exit_price, exit_i = "Loss (same-bar conservative)", stop, j
                break
            if hit_sl:
                outcome, exit_price, exit_i = "Loss", stop, j
                break
            if hit_tp:
                outcome, exit_price, exit_i = "Win", target, j
                break
        gross_r = ((exit_price-entry)/risk) * direction
        cost_r = ((fee_bps+slippage_bps)/10000 * entry * 2) / risk
        net_r = gross_r - cost_r
        trades.append({"Entry time":x["time"].iloc[entry_i],"Exit time":x["time"].iloc[exit_i],
                       "Side":"BUY" if direction==1 else "SELL","Entry":entry,"Stop":stop,"Target":target,
                       "Exit":exit_price,"Outcome":outcome,"Gross R":gross_r,"Net R":net_r})
        i = exit_i + 1
    return pd.DataFrame(trades)

with tabs[0]:
    st.subheader("Historical market data")
    up = st.file_uploader("Upload OHLCV CSV", type=["csv"], help="Required columns: time, open, high, low, close. Volume is optional.")
    st.info("CSV format: time, open, high, low, close, volume. Use UTC timestamps where possible. For multi-timeframe analysis, upload the lowest timeframe data available.")
    if up:
        try:
            raw = normalize_csv(up)
            st.session_state["raw_data"] = raw
            st.success(f"Loaded {len(raw):,} candles | {raw.time.min()} to {raw.time.max()}")
            c1,c2,c3 = st.columns(3)
            c1.metric("Candles", f"{len(raw):,}")
            c2.metric("Date range", f"{(raw.time.max()-raw.time.min()).days:,} days")
            c3.metric("Symbol", symbol)
            st.dataframe(raw.tail(10), use_container_width=True)
        except Exception as e:
            st.error(str(e))
    elif "raw_data" in st.session_state:
        raw = st.session_state["raw_data"]
        st.success(f"Previously loaded: {len(raw):,} candles")
        st.dataframe(raw.tail(5), use_container_width=True)

with tabs[1]:
    st.subheader("Smart Money / Price Action analysis")
    if "raw_data" not in st.session_state:
        st.info("Upload historical OHLCV CSV in Market Data first.")
    else:
        swing = st.slider("Swing confirmation bars", 2, 10, 3)
        d = add_structure(st.session_state["raw_data"], swing)
        st.session_state["analysis_data"] = d
        latest = d.iloc[-1]
        a,b,c,dcol = st.columns(4)
        a.metric("Last close", f"{latest.close:,.5f}")
        b.metric("EMA 9", f"{latest.ema:,.5f}")
        c.metric("BOS", "Bullish" if latest.bos_up else ("Bearish" if latest.bos_down else "None"))
        dcol.metric("Liquidity sweep", "SSL" if latest.sweep_low else ("BSL" if latest.sweep_high else "None"))
        fig = go.Figure(data=[go.Candlestick(x=d.time, open=d.open, high=d.high, low=d.low, close=d.close, name="Price")])
        fig.add_trace(go.Scatter(x=d.time,y=d.ema,name="EMA 9",line=dict(width=1)))
        fig.update_layout(height=520,xaxis_rangeslider_visible=False,template="plotly_dark",margin=dict(l=10,r=10,t=25,b=10))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("BOS and sweep labels are rule-based approximations. Confirmed pivots are delayed to avoid using an unconfirmed swing. OB/FVG/CHoCH and institutional order-flow inference are not yet implemented.")

with tabs[2]:
    st.subheader("Strategy Builder")
    st.write("Build a transparent rule-based strategy. Conditions are evaluated on the uploaded execution-timeframe candles.")
    col1,col2 = st.columns(2)
    with col1:
        side = st.selectbox("Trade direction", ["Both", "Long only", "Short only"])
        rr = st.select_slider("Reward / Risk target", options=[1.0,1.5,2.0,2.5,3.0], value=2.0)
        sl_lb = st.slider("Stop-loss lookback bars", 2, 30, 5)
        use_ema = st.checkbox("EMA 9 trend filter", True)
        use_sweep = st.checkbox("Liquidity sweep condition", False)
    with col2:
        use_bos = st.checkbox("BOS confirmation", False)
        use_engulf = st.checkbox("Engulfing candle confirmation", False)
        fee = st.number_input("Commission estimate (basis points per side)",0.0,100.0,5.0,0.5)
        slip = st.number_input("Slippage estimate (basis points per side)",0.0,200.0,2.0,0.5)
    st.caption("Current builder uses next-bar-open entries and conservative same-bar stop/target handling. It is a starter rule builder, not a full SMC scripting language yet.")
    if st.button("Save current strategy settings"):
        st.session_state["strategy_settings"] = dict(side=side,rr=rr,sl_lb=sl_lb,use_ema=use_ema,use_sweep=use_sweep,use_bos=use_bos,use_engulf=use_engulf,fee=fee,slip=slip)
        st.success("Settings saved for this session.")

with tabs[3]:
    st.subheader("Backtesting Lab")
    if "raw_data" not in st.session_state:
        st.info("Upload historical OHLCV CSV first.")
    else:
        st.warning("A 2/3/5-year test is only possible if your uploaded file contains that much history. No missing history will be fabricated.")
        d = st.session_state.get("analysis_data", add_structure(st.session_state["raw_data"],3))
        settings = st.session_state.get("strategy_settings", dict(side="Both",rr=2.0,sl_lb=5,use_ema=True,use_sweep=False,use_bos=False,use_engulf=False,fee=5.0,slip=2.0))
        period = st.selectbox("Test window", ["All available data", "Last 2 years", "Last 3 years", "Last 5 years"])
        if period != "All available data":
            years = int(period.split()[1])
            cutoff = d.time.max() - pd.Timedelta(days=365*years)
            d = d[d.time >= cutoff].reset_index(drop=True)
        if st.button("Run backtest", type="primary"):
            trades = run_backtest(d, settings["side"], settings["rr"], settings["sl_lb"], settings["fee"], settings["slip"],
                                  settings["use_ema"], settings["use_sweep"], settings["use_bos"], settings["use_engulf"])
            st.session_state["trades"] = trades
            st.session_state["tested_period"] = period
        if "trades" in st.session_state and len(st.session_state["trades"]):
            t = st.session_state["trades"]
            wins = (t["Net R"] > 0).sum()
            losses = (t["Net R"] <= 0).sum()
            winrate = wins/len(t)*100
            gp = t.loc[t["Net R"]>0,"Net R"].sum()
            gl = abs(t.loc[t["Net R"]<0,"Net R"].sum())
            pf = gp/gl if gl else np.nan
            equity = t["Net R"].cumsum()
            dd = equity - equity.cummax()
            mdd = dd.min() if len(dd) else 0
            expectancy = t["Net R"].mean()
            x1,x2,x3,x4 = st.columns(4)
            x1.metric("Win rate", f"{winrate:.1f}%")
            x2.metric("Profit factor", f"{pf:.2f}" if np.isfinite(pf) else "N/A")
            x3.metric("Net R", f"{t['Net R'].sum():.2f}R")
            x4.metric("Max drawdown", f"{mdd:.2f}R")
            st.metric("Expectancy per trade", f"{expectancy:.3f}R")
            st.line_chart(equity.rename("Cumulative net R"))
            st.dataframe(t, use_container_width=True)
            st.download_button("Download trade log CSV", t.to_csv(index=False).encode(), "backtest_trades.csv", "text/csv")
        elif "trades" in st.session_state:
            st.info("No trades generated. Loosen the conditions or check the uploaded data.")
    st.caption("For valid research, also require out-of-sample testing, walk-forward validation, sensitivity checks, realistic spread/commission/slippage, and a separate paper-trading period. Do not optimize on the same data used to report final performance.")

with tabs[4]:
    st.subheader("Development roadmap")
    st.markdown("""
    **V3.0 starter:** CSV data import, basic swing/BOS/sweep approximations, configurable rule builder, conservative next-bar backtest, trade log.

    **Next modules:**
    1. Multi-timeframe synchronization (1D / 4H / 1H / 15M / 5M / 1M).
    2. Deeper SMC definitions: internal/external structure, CHoCH, inducement, OB, breaker, mitigation, FVG/iFVG, premium/discount.
    3. Market data adapters for crypto, FX, US equities, indices, metals and energy, with provider-specific history/licensing checks.
    4. Strategy templates and a user-defined condition builder with AND/OR groups.
    5. Walk-forward optimization, in-sample/out-of-sample split, parameter sensitivity, cost stress and regime breakdown.
    6. Secure API key storage, alerts and paper-trading journal.

    **Important:** A backtest can be misleading due to look-ahead bias, overfitting, survivorship bias, missing sessions, and underestimated costs. A high historical win rate alone is not proof of a robust strategy.
    """)
