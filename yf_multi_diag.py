# yf_multi_diag.py
# Run this. It prints what Yahoo returns per ticker per interval.
import yfinance as yf
import pandas as pd
from datetime import datetime

TICKERS = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","HDFC.NS","KOTAKBANK.NS","LT.NS","AXISBANK.NS","SBIN.NS"]
PERIOD = "7d"
INTERVALS = ["5m","15m","60m","1d"]

def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print("Diagnostic start:", now())
print(f"{'Ticker':15} | {'Interval':6} | {'Bars':4} | {'HasVol':6} | {'Note'}")
print("-"*70)

for t in TICKERS:
    found = False
    for iv in INTERVALS:
        try:
            df = yf.download(tickers=t, period=PERIOD, interval=iv, progress=False, threads=False, auto_adjust=False)
        except Exception as e:
            print(f"{t:15} | {iv:6} |   -  |   -   | download error: {e}")
            continue
        if df is None or df.empty:
            # nothing returned at this interval
            print(f"{t:15} | {iv:6} | {0:4} | {False:6} | no data")
            continue
        # flatten if needed
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(map(str,c)).strip() for c in df.columns.values]
        bars = len(df)
        has_vol = ('Volume' in df.columns) and (df['Volume'].notna().sum() > 0)
        print(f"{t:15} | {iv:6} | {bars:4} | {str(bool(has_vol)):6} | success")
        found = True
    if not found:
        print(f"{t:15} |  ----  |  0   |  False  | no usable data on any interval")
print("Diagnostic finished:", now())
