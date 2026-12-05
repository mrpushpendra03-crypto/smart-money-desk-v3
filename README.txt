SMART MONEY DESK V3 - STARTER

Files:
- app.py
- requirements.txt

Run locally:
  pip install -r requirements.txt
  streamlit run app.py

Deploy:
- Upload these files to a NEW GitHub repository.
- In Streamlit Community Cloud choose the repository, branch main, main file app.py.

Current capabilities:
- CSV OHLCV import
- Basic swing / BOS / liquidity-sweep approximations
- EMA 9 and engulfing filters
- Rule-based strategy builder
- Next-bar-open backtest with configurable commission/slippage estimate
- Trade log and basic performance metrics

Important limitations:
- This is a research prototype, not a live multi-market data platform.
- Live feeds and provider API integrations are not connected.
- SMC labels are approximations; full CHoCH, OB, FVG, inducement and multi-timeframe engine are future modules.
- 2/3/5-year tests require uploaded data covering those periods.
- No guarantee of 70-80% accuracy or profitability. Test out-of-sample and paper trade before considering real money.
- Never commit API keys to GitHub. Use Streamlit Secrets for credentials.
