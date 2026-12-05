SMART MONEY DESK V3.1 AUTO DATA
Replace app.py and requirements.txt in the existing smart-money-desk-v3 GitHub repository.
Keep API key only in Streamlit Manage app > Settings > Secrets:
TWELVE_DATA_API_KEY = "your_actual_key"
Then wait for Streamlit redeploy, open Market Data and tap Fetch / Refresh.
Twelve Data symbol coverage, plan quotas, intraday access and historical depth vary by subscription.
This is a research prototype, not a live execution system. Full SMC and multi-timeframe modules are future work.
Never commit API keys to GitHub.
