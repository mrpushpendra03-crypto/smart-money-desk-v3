import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go

st.set_page_config(page_title="Smart Money Desk V3.1",page_icon="📊",layout="wide")
st.title("📊 Smart Money Desk V3.1")
st.caption("Auto market data • SMC research • Strategy Builder • Backtesting Lab")
st.warning("Research prototype only. No live orders. Backtests are simulations, not guaranteed predictions.")

def api_key():
    try: return st.secrets["TWELVE_DATA_API_KEY"]
    except Exception: return ""

@st.cache_data(ttl=60,show_spinner=False)
def fetch_data(symbol,interval,size,key):
    r=requests.get("https://api.twelvedata.com/time_series",
        params={"symbol":symbol,"interval":interval,"outputsize":size,"apikey":key,"format":"JSON"},timeout=30)
    r.raise_for_status()
    p=r.json()
    if "values" not in p: raise ValueError(p.get("message",str(p)))
    d=pd.DataFrame(p["values"]).rename(columns={"datetime":"time"})
    if "volume" not in d: d["volume"]=0
    d["time"]=pd.to_datetime(d["time"],utc=True,errors="coerce")
    for c in ["open","high","low","close","volume"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d.dropna(subset=["time","open","high","low","close"]).sort_values("time").reset_index(drop=True)

def csv_data(f):
    d=pd.read_csv(f); d.columns=[str(c).strip().lower() for c in d.columns]
    d=d.rename(columns={"datetime":"time","timestamp":"time","date":"time","vol":"volume"})
    need=["time","open","high","low","close"]
    if not all(c in d for c in need): raise ValueError("CSV needs time, open, high, low, close columns.")
    if "volume" not in d: d["volume"]=0
    d["time"]=pd.to_datetime(d["time"],utc=True,errors="coerce")
    for c in ["open","high","low","close","volume"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d.dropna(subset=need).sort_values("time").reset_index(drop=True)

def smc(d,n=3):
    x=d.copy(); x["ema9"]=x.close.ewm(span=9,adjust=False).mean()
    k=2*n+1
    x["ph"]=x.high.rolling(k,center=True).apply(lambda a: float(a[n]==np.max(a)),raw=True).fillna(0).astype(bool)
    x["pl"]=x.low.rolling(k,center=True).apply(lambda a: float(a[n]==np.min(a)),raw=True).fillna(0).astype(bool)
    x["sh"]=x.high.where(x.ph).shift(n).ffill(); x["sl"]=x.low.where(x.pl).shift(n).ffill()
    x["bos_up"]=(x.close>x.sh)&(x.close.shift(1)<=x.sh.shift(1))
    x["bos_dn"]=(x.close<x.sl)&(x.close.shift(1)>=x.sl.shift(1))
    lo=x.low.shift(1).rolling(10).min(); hi=x.high.shift(1).rolling(10).max()
    x["ssl"]=(x.low<lo)&(x.close>lo); x["bsl"]=(x.high>hi)&(x.close<hi)
    return x

def bt(d,rr,ema,sweep,bos,fees,slip):
    L=pd.Series(True,index=d.index); S=L.copy()
    if ema: L &= d.close>d.ema9; S &= d.close<d.ema9
    if sweep: L &= d.ssl; S &= d.bsl
    if bos: L &= d.bos_up; S &= d.bos_dn
    out=[]; i=30
    while i<len(d)-1:
        side=1 if bool(L.iloc[i]) else (-1 if bool(S.iloc[i]) else 0)
        if not side: i+=1; continue
        j=i+1; en=float(d.open.iloc[j])
        sl=float(d.low.iloc[max(0,i-4):i+1].min()) if side==1 else float(d.high.iloc[max(0,i-4):i+1].max())
        risk=en-sl if side==1 else sl-en
        if risk<=0: i+=1; continue
        tp=en+rr*risk if side==1 else en-rr*risk
        ex=float(d.close.iloc[-1]); ej=len(d)-1; outcome="Open"
        for q in range(j,len(d)):
            hi=float(d.high.iloc[q]); low=float(d.low.iloc[q])
            stop=(low<=sl if side==1 else hi>=sl); target=(hi>=tp if side==1 else low<=tp)
            if stop: ex=sl; ej=q; outcome="Loss"; break
            if target: ex=tp; ej=q; outcome="Win"; break
        net=((ex-en)/risk*side)-((fees+slip)/10000*en*2/risk)
        out.append({"Entry time":d.time.iloc[j],"Exit time":d.time.iloc[ej],"Side":"BUY" if side==1 else "SELL","Entry":en,"SL":sl,"TP":tp,"Exit":ex,"Outcome":outcome,"Net R":net})
        i=ej+1
    return pd.DataFrame(out)

with st.sidebar:
    st.header("Market selector")
    cls=st.selectbox("Asset class",["Crypto","Forex","US Stocks","US Indices","Metals","Energy","USD"])
    defaults={"Crypto":"BTC/USD","Forex":"EUR/USD","US Stocks":"NVDA","US Indices":"QQQ","Metals":"XAU/USD","Energy":"WTI","USD":"DXY"}
    sym=st.text_input("Twelve Data symbol",defaults[cls])
    tf=st.selectbox("Timeframe",["1min","5min","15min","30min","1h","4h","1day"],index=1)
    size=st.select_slider("Candles",options=[100,250,500,1000,2000,5000],value=1000)
    fetch=st.button("Fetch / Refresh data",type="primary")

tabs=st.tabs(["Market Data","SMC Analysis","Strategy Builder","Backtesting Lab","Limitations"])
key=api_key()
with tabs[0]:
    st.subheader("Automatic market data")
    if key: st.success("Twelve Data API key detected in Streamlit Secrets.")
    else: st.error('Missing secret. Add TWELVE_DATA_API_KEY = "your_key" in Manage app → Settings → Secrets.')
    if fetch:
        if not key: st.error("Add API key in Secrets first.")
        else:
            try:
                with st.spinner("Fetching market candles..."):
                    st.session_state["mdf"]=fetch_data(sym,tf,int(size),key)
                    st.session_state["symbol"]=sym; st.session_state["tf"]=tf
                st.success(f"Loaded {len(st.session_state['mdf'])} candles.")
            except Exception as e: st.error(f"Data request failed: {e}")
    if "mdf" in st.session_state:
        d=st.session_state["mdf"]
        st.metric("Latest close",f"{d.close.iloc[-1]:,.5f}")
        st.caption(f"{st.session_state.get('symbol')} • {st.session_state.get('tf')} • {d.time.min()} to {d.time.max()}")
        st.dataframe(d.tail(20),use_container_width=True)
    st.divider(); f=st.file_uploader("Optional CSV fallback",type=["csv"])
    if f:
        try: st.session_state["mdf"]=csv_data(f); st.success("CSV loaded.")
        except Exception as e: st.error(str(e))
with tabs[1]:
    st.subheader("SMC / Price Action")
    if "mdf" not in st.session_state: st.info("Fetch data in Market Data tab first.")
    else:
        d=smc(st.session_state["mdf"]); z=d.iloc[-1]
        a,b,c,e=st.columns(4); a.metric("Close",f"{z.close:,.5f}"); b.metric("EMA 9",f"{z.ema9:,.5f}")
        c.metric("BOS","Bullish" if z.bos_up else ("Bearish" if z.bos_dn else "None"))
        e.metric("Liquidity sweep","SSL" if z.ssl else ("BSL" if z.bsl else "None"))
        fig=go.Figure([go.Candlestick(x=d.time,open=d.open,high=d.high,low=d.low,close=d.close),go.Scatter(x=d.time,y=d.ema9,name="EMA 9")])
        fig.update_layout(template="plotly_dark",height=480,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
        st.caption("BOS and liquidity labels are rule-based approximations. Full CHoCH, OB, FVG and synchronized multi-timeframe engine are future modules.")
with tabs[2]:
    st.subheader("Strategy Builder")
    rr=st.select_slider("Reward / Risk",options=[1,1.5,2,2.5,3],value=2)
    ema=st.checkbox("EMA 9 filter",True); sweep=st.checkbox("Liquidity sweep filter",False); bos=st.checkbox("BOS confirmation",False)
    fees=st.number_input("Commission estimate (bps per side)",0.0,100.0,5.0); slip=st.number_input("Slippage estimate (bps per side)",0.0,200.0,2.0)
    st.session_state["settings"]={"rr":rr,"ema":ema,"sweep":sweep,"bos":bos,"fees":fees,"slip":slip}
with tabs[3]:
    st.subheader("Backtesting Lab")
    if "mdf" not in st.session_state: st.info("Fetch or upload data first.")
    elif st.button("Run backtest",type="primary"):
        d=smc(st.session_state["mdf"]); s=st.session_state.get("settings",{"rr":2,"ema":True,"sweep":False,"bos":False,"fees":5,"slip":2})
        t=bt(d,s["rr"],s["ema"],s["sweep"],s["bos"],s["fees"],s["slip"]); st.session_state["trades"]=t
    if "trades" in st.session_state:
        t=st.session_state["trades"]
        if len(t):
            wr=(t["Net R"]>0).mean()*100; gp=t.loc[t["Net R"]>0,"Net R"].sum(); gl=abs(t.loc[t["Net R"]<0,"Net R"].sum())
            pf=gp/gl if gl else np.nan; eq=t["Net R"].cumsum(); dd=eq-eq.cummax()
            a,b,c,e=st.columns(4); a.metric("Win rate",f"{wr:.1f}%"); b.metric("Profit factor",f"{pf:.2f}" if np.isfinite(pf) else "N/A"); c.metric("Net R",f"{t['Net R'].sum():.2f}R"); e.metric("Max drawdown",f"{dd.min():.2f}R")
            st.line_chart(eq); st.dataframe(t,use_container_width=True); st.download_button("Download trade log",t.to_csv(index=False).encode(),"trades.csv","text/csv")
        else: st.info("No trades generated.")
with tabs[4]:
    st.markdown("""
**V3.1 Auto Data starter**
- Twelve Data time_series API is connected using Streamlit Secrets.
- Select a market symbol and timeframe, then tap Fetch / Refresh.
- Exact symbol availability, intraday access, historical depth and quotas depend on your Twelve Data plan.
- Refresh is manual in this starter; scheduled refresh is a later feature.
- 2/3/5-year tests require that much actual historical data.
- Full multi-timeframe SMC, CHoCH, OB, FVG, inducement, AND/OR strategy scripting, walk-forward validation and AI strategy review are not implemented yet.
- Never put API keys in GitHub or chat. Backtests do not guarantee future results.
""")
