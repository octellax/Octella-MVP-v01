# octella_slim_ui.py  -- 15m-first, 30d period, console logging for intervals
from flask import Flask, jsonify, render_template_string
import yfinance as yf
import pandas as pd, numpy as np, math
from datetime import datetime

# ========= settings =========
TICKERS = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","HDFC.NS","KOTAKBANK.NS","LT.NS","AXISBANK.NS","SBIN.NS"]
PERIOD = "30d"                  # larger lookback for more stable indicators
INTERVALS = ["15m","5m","60m","1d"]  # try 15m first (often more complete than 5m)
REFRESH_SECS = 10
MAX_BARS_TO_SCAN = 300
HIGH_ROLL = 20
VOL_ROLL = 20
EMA_FAST = 50
EMA_SLOW = 200
# ============================

app = Flask(__name__)

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def fetch_with_fallback(ticker):
    for interval in INTERVALS:
        try:
            df = yf.download(tickers=ticker, period=PERIOD, interval=interval, progress=False, threads=False, auto_adjust=False)
        except Exception as e:
            print(f"[{nowstr()}] {ticker} download error at {interval}: {e}")
            df = None
        if df is None or df.empty:
            print(f"[{nowstr()}] {ticker} no data at {interval}")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(map(str,c)).strip() for c in df.columns.values]
        cols_lower = [c.lower() for c in df.columns]
        # find Close-like
        close_col = None
        for choice in ['close','adj close','adj_close']:
            if choice in cols_lower:
                close_col = df.columns[cols_lower.index(choice)]
                break
        if close_col is None:
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if numeric_cols:
                close_col = numeric_cols[0]
        if close_col is None:
            print(f"[{nowstr()}] {ticker} no Close-like column at {interval} — columns: {list(df.columns)}")
            continue
        if close_col != 'Close':
            df = df.rename(columns={close_col:'Close'})
        mapping = {}
        for k in ['open','high','low','volume']:
            if k in cols_lower:
                mapping[df.columns[cols_lower.index(k)]] = k.capitalize()
        if mapping:
            df = df.rename(columns=mapping)
        df = df.dropna(subset=['Close'])
        try:
            df.index = df.index.tz_convert(None)
        except Exception:
            pass
        print(f"[{nowstr()}] {ticker} ok: interval={interval}, bars={len(df)}, hasVolume={'Volume' in df.columns and df['Volume'].notna().sum()>0}")
        return df, interval
    print(f"[{nowstr()}] {ticker} FAILED on all intervals")
    return pd.DataFrame(), None

# (rest of code: same compute_indicators, scoring, UI endpoints as previous slim UI)
# To keep reply compact, we reuse the same UI rendering & scoring functions from your last working slim UI code.
# Paste the same compute_indicators, compute_score_for_bar, evaluate_ticker, run_scan_once, PAGE and Flask endpoints here.
# (If you'd like, I will paste the full combined file in the next message — say "paste full 15m file" and I will.)
