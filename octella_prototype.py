"""
Octella Prototype - Robust scanner (copy-paste ready)

Key improvements:
 - Tries multiple intervals automatically (5m -> 15m -> 60m -> 1d)
 - Uses 'Close' or falls back to 'Adj Close'
 - Handles empty/no-data tickers without crashing
 - Clear simple print messages so you can understand what's happening
"""

import time, math
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

# -----------------------------
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HDFC.NS", "KOTAKBANK.NS", "LT.NS", "AXISBANK.NS", "SBIN.NS"
]
# -----------------------------

PERIOD = "7d"          # keep short for 5m data; increase if needed
INTERVALS_TO_TRY = ["5m", "15m", "60m", "1d"]  # automatic fallback list
HIGH_ROLL = 20
VOL_ROLL = 20
EMA_FAST = 50
EMA_SLOW = 200
MAX_BARS_TO_SCAN = 300

def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def fetch_with_fallback(ticker):
    """
    Try multiple intervals until usable data with Close (or Adj Close) is found.
    Returns (df, used_interval) or (empty df, None) if nothing works.
    """
    for interval in INTERVALS_TO_TRY:
        print(f"[{nowstr()}] Trying {ticker} interval={interval} ...")
        try:
            df = yf.download(tickers=ticker, period=PERIOD, interval=interval, progress=False, threads=False, auto_adjust=True)
        except Exception as e:
            print(f"  Download error at {interval}: {e}")
            df = None

        if df is None or df.empty:
            print(f"  No data at {interval}.")
            continue

        # If df has MultiIndex columns (rare), flatten them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(map(str, c)).strip() for c in df.columns.values]

        # Normalize column names: prefer 'Close', else try 'Adj Close' or variants
        cols_lower = [c.lower() for c in df.columns]
        close_col = None
        for choice in ['close', 'adj close', 'adj_close', 'adjusted_close', 'close_adj']:
            if choice in cols_lower:
                close_col = df.columns[cols_lower.index(choice)]
                break

        # If Close isn't found, try if numeric single-column exists (rare)
        if close_col is None:
            print(f"  Columns returned: {list(df.columns)}")
            print("  No Close/Adj Close column found; trying to use first numeric column if available.")
            # pick first column that is numeric
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if len(numeric_cols) >= 1:
                close_col = numeric_cols[0]
                print(f"  Using '{close_col}' as Close substitute.")
            else:
                print("  No numeric columns to use. Skipping this interval.")
                continue

        # If we have a close column, ensure we have the basic OHLCV set or create missing ones
        if 'Open' not in df.columns and 'open' in cols_lower:
            df.rename(columns={df.columns[cols_lower.index('open')]: 'Open'}, inplace=True)
        if 'High' not in df.columns and 'high' in cols_lower:
            df.rename(columns={df.columns[cols_lower.index('high')]: 'High'}, inplace=True)
        if 'Low' not in df.columns and 'low' in cols_lower:
            df.rename(columns={df.columns[cols_lower.index('low')]: 'Low'}, inplace=True)
        if 'Volume' not in df.columns and 'volume' in cols_lower:
            df.rename(columns={df.columns[cols_lower.index('volume')]: 'Volume'}, inplace=True)

        # Ensure Close column is named 'Close' for downstream code
        if close_col != 'Close':
            df.rename(columns={close_col: 'Close'}, inplace=True)

        # Drop rows where Close is NaN
        df = df.dropna(subset=['Close'])
        if df.empty:
            print(f"  After dropping NaN Close rows, dataframe empty at {interval}.")
            continue

        # Convert tz-aware index to naive timestamps for simplicity
        try:
            df.index = df.index.tz_convert(None)
        except Exception:
            pass

        print(f"  Success: using interval {interval} with {len(df)} bars.")
        return df, interval

    # nothing worked
    return pd.DataFrame(), None

def compute_indicators(df):
    df = df.copy()
    df['ema_fast'] = df['Close'].ewm(span=EMA_FAST, adjust=False).mean()
    df['ema_slow'] = df['Close'].ewm(span=EMA_SLOW, adjust=False).mean()
    df['roll_high'] = df['High'].rolling(window=HIGH_ROLL, min_periods=1).max() if 'High' in df.columns else df['Close'].rolling(window=HIGH_ROLL, min_periods=1).max()
    df['roll_low'] = df['Low'].rolling(window=HIGH_ROLL, min_periods=1).min() if 'Low' in df.columns else df['Close'].rolling(window=HIGH_ROLL, min_periods=1).min()
    df['vol_avg'] = df['Volume'].rolling(window=VOL_ROLL, min_periods=1).mean() if 'Volume' in df.columns else 0
    df['pct_change_1'] = df['Close'].pct_change(1).fillna(0)
    df['true_range'] = np.maximum(df.get('High', df['Close']) - df.get('Low', df['Close']),
                                  np.maximum(abs(df.get('High', df['Close']) - df['Close'].shift(1)),
                                             abs(df.get('Low', df['Close']) - df['Close'].shift(1))))
    df['atr'] = df['true_range'].rolling(14, min_periods=1).mean()
    return df

def compute_score_for_bar(df, idx):
    row = df.loc[idx]
    score = 0.0
    reasons = []

    if row['ema_fast'] > row['ema_slow']:
        rel = (row['ema_fast'] - row['ema_slow']) / (row['ema_slow'] + 1e-9)
        trend_strength = min(30, rel * 1000)
        score += trend_strength
        reasons.append(f"Trend bullish (+{trend_strength:.1f})")
    else:
        rel = (row['ema_slow'] - row['ema_fast']) / (row['ema_slow'] + 1e-9)
        trend_pen = min(20, rel * 500)
        score -= trend_pen
        reasons.append(f"Trend bearish (-{trend_pen:.1f})")

    if row['Close'] > df.loc[:idx]['roll_high'].iloc[-1] * 0.999:
        breakout_bonus = 25 * (1 + min(0.5, (row['Close'] - df.loc[:idx]['roll_high'].iloc[-1]) / (df.loc[:idx]['roll_high'].iloc[-1] + 1e-9)))
        breakout_bonus = max(15, breakout_bonus)
        score += breakout_bonus
        reasons.append(f"Breakout (+{breakout_bonus:.1f})")

    if row['pct_change_1'] > 0:
        mom = min(10, row['pct_change_1'] * 100 * 2)
        score += mom
        reasons.append(f"Momentum (+{mom:.1f})")
    else:
        mom_pen = min(8, abs(row['pct_change_1']) * 100 * 1.5)
        score -= mom_pen
        reasons.append(f"Negative momentum (-{mom_pen:.1f})")

    if ('Volume' in df.columns) and (row['Volume'] > 0) and (row.get('vol_avg', 0) > 0):
        vol_ratio = row['Volume'] / (row['vol_avg'] + 1e-9)
        if vol_ratio >= 1.5:
            vol_bonus = min(15, (vol_ratio - 1.0) * 10)
            score += vol_bonus
            reasons.append(f"Volume surge x{vol_ratio:.2f} (+{vol_bonus:.1f})")

    atr_ratio = (row['atr'] / (row['Close'] + 1e-9))
    if atr_ratio > 0.02:
        vol_pen = min(10, (atr_ratio - 0.02) * 1000)
        score -= vol_pen
        reasons.append(f"High ATR (-{vol_pen:.1f})")

    raw = score
    if raw < 0:
        raw = max(-50, raw)
    normalized = 50 + raw
    final_score = max(0.0, min(100.0, normalized))
    positives = sum(1 for r in reasons if '+' in r)
    confidence = min(100, int(final_score * 0.6) + positives * 8)
    reasons_short = reasons[:6]
    return {"score": round(final_score, 1), "confidence": int(confidence), "reasons": reasons_short, "raw_score": round(score,2)}

def evaluate_ticker(ticker):
    df, interval_used = fetch_with_fallback(ticker)
    if df.empty:
        print(f"  No usable data for {ticker} on any interval. Skipping.")
        return None
    df = compute_indicators(df)
    results = []
    indices = list(df.index[-MAX_BARS_TO_SCAN:])
    if not indices:
        print(f"  Not enough bars for {ticker}.")
        return None
    for idx in indices:
        try:
            partial = df.loc[:idx].copy()
            latest_idx = partial.index[-1]
            score_obj = compute_score_for_bar(partial, latest_idx)
            results.append({
                "timestamp": latest_idx,
                "Close": partial.loc[latest_idx, 'Close'],
                "Volume": int(partial.loc[latest_idx, 'Volume']) if 'Volume' in partial.columns else 0,
                "score": score_obj['score'],
                "confidence": score_obj['confidence'],
                "reasons": "; ".join(score_obj['reasons']),
                "raw_score": score_obj['raw_score']
            })
        except Exception:
            continue

    if not results:
        print(f"  No scored bars for {ticker}.")
        return None

    hist = pd.DataFrame(results)
    if 'timestamp' in hist.columns:
        hist = hist.set_index('timestamp')
    latest = hist.iloc[-1].to_dict()
    latest['ticker'] = ticker
    latest['interval_used'] = interval_used
    return {"ticker": ticker, "history": hist, "latest": latest}

def run_scan(tickers):
    all_latest = []
    start = time.time()
    for t in tickers:
        try:
            res = evaluate_ticker(t)
            if res and res.get("latest"):
                all_latest.append(res["latest"])
        except Exception as e:
            print(f"Error with {t}: {e}")
    end = time.time()
    print(f"[{nowstr()}] Scan finished in {end-start:.1f}s. Processed {len(all_latest)} tickers.")
    if not all_latest:
        print("No results produced by the scanner.")
        return pd.DataFrame(), pd.DataFrame()
    df_all = pd.DataFrame(all_latest)
    df_all_sorted = df_all.sort_values(by=['score','confidence'], ascending=[False,False])
    df_all_sorted.to_csv("octella_scan_results.csv", index=False)
    top3 = df_all_sorted.head(3).copy()
    return df_all_sorted, top3

def print_top3(top3_df):
    print("\n=== OCTELLA: Top 3 Signals (latest bar) ===")
    if top3_df is None or top3_df.empty:
        print("No top signals.")
        return
    i = 1
    for _, row in top3_df.iterrows():
        print(f"\n#{i}: {row['ticker']}  (interval used: {row.get('interval_used','?')})")
        print(f"  Score: {row['score']} / 100    Confidence: {row['confidence']}%")
        print(f"  Close: {row['Close']:.2f}    Volume: {int(row['Volume'])}")
        reasons = row.get('reasons', '')
        print(f"  Reasons: {reasons}")
        i += 1
    print("\nA CSV 'octella_scan_results.csv' was saved.")

if __name__ == "__main__":
    print("Octella prototype scanner starting...")
    print("Tickers:", ", ".join(TICKERS))
    df_all, top3 = run_scan(TICKERS)
    if isinstance(top3, pd.DataFrame) and not top3.empty:
        print_top3(top3)
    else:
        print("Scan completed but no top signals were found.")
