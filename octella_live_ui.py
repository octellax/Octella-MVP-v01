# octella_live_ui.py
# Copy-paste and run. Opens a local web page that auto-refreshes Top-3 signals.
# Requires: pip install yfinance pandas numpy flask

from flask import Flask, jsonify, render_template_string
import yfinance as yf
import pandas as pd, numpy as np, time, math
from datetime import datetime

# ---------- USER SETTINGS (change if you want) ----------
TICKERS = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","HDFC.NS","KOTAKBANK.NS","LT.NS","AXISBANK.NS","SBIN.NS"]
PERIOD = "7d"
INTERVALS = ["5m","15m","60m","1d"]
REFRESH_SECS = 10           # how often the page and scan refresh
MAX_BARS_TO_SCAN = 300
HIGH_ROLL = 20
VOL_ROLL = 20
EMA_FAST = 50
EMA_SLOW = 200
# -------------------------------------------------------

app = Flask(__name__)

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def fetch_with_fallback(ticker):
    for interval in INTERVALS:
        try:
            df = yf.download(tickers=ticker, period=PERIOD, interval=interval, progress=False, threads=False, auto_adjust=False)
        except Exception:
            df = None
        if df is None or df.empty:
            continue
        # ensure Close exists (use first numeric if not)
        if 'Close' not in df.columns:
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if numeric_cols:
                df = df.rename(columns={numeric_cols[0]:'Close'})
            else:
                continue
        df = df.dropna(subset=['Close'])
        try:
            df.index = df.index.tz_convert(None)
        except Exception:
            pass
        return df, interval
    return pd.DataFrame(), None

def compute_indicators(df):
    df = df.copy()
    df['ema_fast'] = df['Close'].ewm(span=EMA_FAST, adjust=False).mean()
    df['ema_slow'] = df['Close'].ewm(span=EMA_SLOW, adjust=False).mean()
    df['roll_high'] = df['High'].rolling(window=HIGH_ROLL, min_periods=1).max() if 'High' in df.columns else df['Close'].rolling(window=HIGH_ROLL, min_periods=1).max()
    df['vol_avg'] = df['Volume'].rolling(window=VOL_ROLL, min_periods=1).mean() if 'Volume' in df.columns else 0
    df['pct_change_1'] = df['Close'].pct_change(1).fillna(0)
    df['true_range'] = np.maximum(df.get('High', df['Close']) - df.get('Low', df['Close']),
                                  np.maximum(abs(df.get('High', df['Close']) - df['Close'].shift(1)),
                                             abs(df.get('Low', df['Close']) - df['Close'].shift(1))))
    df['atr'] = df['true_range'].rolling(14, min_periods=1).mean()
    return df

def compute_score_for_bar(df, idx):
    row = df.loc[idx]
    score = 0.0; reasons=[]
    if row['ema_fast'] > row['ema_slow']:
        rel = (row['ema_fast'] - row['ema_slow'])/(row['ema_slow']+1e-9)
        trend_strength = min(30, rel*1000); score += trend_strength; reasons.append(f"Trend bullish (+{trend_strength:.1f})")
    else:
        rel = (row['ema_slow'] - row['ema_fast'])/(row['ema_slow']+1e-9)
        trend_pen = min(20, rel*500); score -= trend_pen; reasons.append(f"Trend bearish (-{trend_pen:.1f})")
    if row['Close'] > df.loc[:idx]['roll_high'].iloc[-1]*0.999:
        breakout_bonus = 25*(1+min(0.5,(row['Close']-df.loc[:idx]['roll_high'].iloc[-1])/(df.loc[:idx]['roll_high'].iloc[-1]+1e-9)))
        breakout_bonus = max(15, breakout_bonus); score += breakout_bonus; reasons.append(f"Breakout (+{breakout_bonus:.1f})")
    if row['pct_change_1'] > 0:
        mom = min(10, row['pct_change_1']*100*2); score += mom; reasons.append(f"Momentum (+{mom:.1f})")
    else:
        mom_pen = min(8, abs(row['pct_change_1'])*100*1.5); score -= mom_pen; reasons.append(f"Negative momentum (-{mom_pen:.1f})")
    if ('Volume' in df.columns) and (row['Volume']>0) and (row.get('vol_avg',0) > 0):
        vol_ratio = row['Volume']/(row['vol_avg']+1e-9)
        if vol_ratio>=1.5:
            vol_bonus = min(15,(vol_ratio-1.0)*10); score += vol_bonus; reasons.append(f"Volume surge x{vol_ratio:.2f} (+{vol_bonus:.1f})")
    atr_ratio = (row['atr']/(row['Close']+1e-9))
    if atr_ratio>0.02:
        vol_pen = min(10,(atr_ratio-0.02)*1000); score -= vol_pen; reasons.append(f"High ATR (-{vol_pen:.1f})")
    raw = score
    if raw < 0: raw = max(-50, raw)
    normalized = 50 + raw
    final_score = max(0.0, min(100.0, normalized))
    positives = sum(1 for r in reasons if '+' in r)
    confidence = min(100, int(final_score*0.6) + positives*8)
    return {"score": round(final_score,1), "confidence":int(confidence), "reasons": reasons, "raw_score": round(score,2)}

def evaluate_ticker(ticker):
    df, interval = fetch_with_fallback(ticker)
    if df.empty: return None
    df = compute_indicators(df)
    idxs = list(df.index[-MAX_BARS_TO_SCAN:])
    if not idxs: return None
    latest_idx = idxs[-1]
    score_obj = compute_score_for_bar(df, latest_idx)
    latest = {
        "ticker": ticker,
        "Close": float(df.loc[latest_idx,'Close']),
        "Volume": int(df.loc[latest_idx,'Volume']) if 'Volume' in df.columns else 0,
        "score": score_obj['score'],
        "confidence": score_obj['confidence'],
        "reasons": "; ".join(score_obj['reasons']),
        "interval": interval,
        "timestamp": latest_idx.strftime("%Y-%m-%d %H:%M:%S")
    }
    return latest

def run_scan_once():
    results=[]
    for t in TICKERS:
        try:
            r = evaluate_ticker(t)
            if r: results.append(r)
        except Exception:
            continue
    if not results: return []
    df = pd.DataFrame(results)
    df = df.sort_values(by=['score','confidence'], ascending=[False,False])
    top3 = df.head(3).to_dict(orient='records')
    # also save CSV rotated for Excel fallback
    fname = f"octella_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(fname, index=False)
    return top3

# Flask endpoints
PAGE = """
<!doctype html>
<title>Octella Live Top-3</title>
<h2>Octella Live Top-3 Signals (updates every {{secs}}s)</h2>
<div id="last">loading...</div>
<table id="table" border="1" cellpadding="6" style="border-collapse:collapse;margin-top:10px;">
<thead><tr><th>#</th><th>Ticker</th><th>Score</th><th>Conf%</th><th>Close</th><th>Vol</th><th>Interval</th><th>Reasons</th><th>Time</th></tr></thead>
<tbody></tbody>
</table>
<script>
async function refresh(){
  try{
    let r = await fetch('/top3');
    let j = await r.json();
    document.getElementById('last').innerText = 'Last update: ' + new Date().toLocaleString();
    let tb = document.querySelector('#table tbody'); tb.innerHTML = '';
    if(j.length===0){ tb.innerHTML = '<tr><td colspan=9>No signals</td></tr>'; return; }
    for(let i=0;i<j.length;i++){
      let row = j[i];
      let tr = '<tr><td>'+(i+1)+'</td><td>'+row.ticker+'</td><td>'+row.score+'</td><td>'+row.confidence+'</td><td>'+row.Close.toFixed(2)+'</td><td>'+row.Volume+'</td><td>'+row.interval+'</td><td>'+row.reasons+'</td><td>'+row.timestamp+'</td></tr>';
      tb.innerHTML += tr;
    }
  }catch(e){ console.log(e); document.getElementById('last').innerText='Error fetching data'; }
}
setInterval(refresh, {{secs}}*1000);
refresh();
</script>
"""

@app.route('/')
def page():
    return render_template_string(PAGE, secs=REFRESH_SECS)

@app.route('/top3')
def top3():
    top = run_scan_once()
    return jsonify(top)

if __name__ == '__main__':
    print("Starting Octella live UI - open http://127.0.0.1:8050 in your browser")
    app.run(port=8050, debug=False)
