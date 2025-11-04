"""
Octella Live Fixed – Volume-safe, 15m-first, green/red Top-3
"""

from flask import Flask, jsonify, render_template_string
import yfinance as yf
import pandas as pd, numpy as np, math
from datetime import datetime

# === SETTINGS ===
TICKERS = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
           "KOTAKBANK.NS","LT.NS","AXISBANK.NS","SBIN.NS"]  # removed HDFC.NS
PERIOD = "30d"
INTERVALS = ["15m","5m","60m","1d"]
REFRESH_SECS = 10
MAX_BARS = 300
HIGH_ROLL, VOL_ROLL = 20, 20
EMA_FAST, EMA_SLOW = 50, 200
# ================

app = Flask(__name__)
def now(): return datetime.now().strftime("%H:%M:%S")

def fetch_data(ticker):
    """Try multiple intervals until usable Close found."""
    for iv in INTERVALS:
        try:
            df = yf.download(tickers=ticker, period=PERIOD, interval=iv,
                             progress=False, threads=False, auto_adjust=False)
        except Exception:
            df = None
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(map(str,c)).strip() for c in df.columns.values]
        cols = [c.lower() for c in df.columns]
        # choose Close
        close_col = None
        for opt in ["close","adj close","adj_close"]:
            if opt in cols: close_col = df.columns[cols.index(opt)]; break
        if close_col is None:
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if numeric_cols: close_col = numeric_cols[0]
        if close_col != "Close": df.rename(columns={close_col:"Close"}, inplace=True)
        # rename others
        for k in ["open","high","low","volume"]:
            if k in cols:
                df.rename(columns={df.columns[cols.index(k)]:k.capitalize()}, inplace=True)
        try: df.index = df.index.tz_convert(None)
        except Exception: pass
        if df.empty: continue
        print(f"[{now()}] {ticker} OK interval={iv} bars={len(df)} "
              f"hasVol={'Volume' in df.columns}")
        return df, iv
    print(f"[{now()}] {ticker} failed all intervals.")
    return pd.DataFrame(), None

def compute_indicators(df):
    df = df.copy()
    df["ema_fast"] = df["Close"].ewm(span=EMA_FAST).mean()
    df["ema_slow"] = df["Close"].ewm(span=EMA_SLOW).mean()
    df["roll_high"] = df["High"].rolling(HIGH_ROLL,1).max() if "High" in df else df["Close"].rolling(HIGH_ROLL,1).max()
    df["vol_avg"] = df["Volume"].rolling(VOL_ROLL,1).mean() if "Volume" in df else 1
    df["pct_change_1"] = df["Close"].pct_change().fillna(0)
    df["true_range"] = np.maximum(df.get("High",df["Close"])-df.get("Low",df["Close"]),
                                  np.maximum(abs(df.get("High",df["Close"])-df["Close"].shift(1)),
                                             abs(df.get("Low",df["Close"])-df["Close"].shift(1))))
    df["atr"] = df["true_range"].rolling(14,1).mean()
    return df

def score_bar(df, idx):
    r=df.loc[idx]; s=0; reasons=[]
    if r["ema_fast"]>r["ema_slow"]:
        rel=(r["ema_fast"]-r["ema_slow"])/(r["ema_slow"]+1e-9)
        val=min(30,rel*1000); s+=val; reasons.append(f"Trend bullish (+{val:.1f})")
    else:
        rel=(r["ema_slow"]-r["ema_fast"])/(r["ema_slow"]+1e-9)
        val=min(20,rel*500); s-=val; reasons.append(f"Trend bearish (-{val:.1f})")
    if r["Close"]>df.loc[:idx]["roll_high"].iloc[-1]*0.999:
        val=25*(1+min(0.5,(r["Close"]-df.loc[:idx]["roll_high"].iloc[-1])/(df.loc[:idx]["roll_high"].iloc[-1]+1e-9)))
        val=max(15,val); s+=val; reasons.append(f"Breakout (+{val:.1f})")
    if r["pct_change_1"]>0:
        val=min(10,r["pct_change_1"]*200); s+=val; reasons.append(f"Momentum (+{val:.1f})")
    else:
        val=min(8,abs(r["pct_change_1"])*150); s-=val; reasons.append(f"Negative momentum (-{val:.1f})")
    if "Volume" in df.columns:
        vol_ratio = (r["Volume"]/(r.get("vol_avg",1)+1e-9)) if r.get("vol_avg",1)>0 else 1
        if vol_ratio>=1.5:
            val=min(15,(vol_ratio-1)*10); s+=val; reasons.append(f"Volume surge x{vol_ratio:.2f} (+{val:.1f})")
    atr_ratio = r["atr"]/(r["Close"]+1e-9)
    if atr_ratio>0.02:
        val=min(10,(atr_ratio-0.02)*1000); s-=val; reasons.append(f"High ATR (-{val:.1f})")
    raw=s; normalized=max(0,min(100,50+raw))
    conf=min(100,int(normalized*0.6)+8*sum('+' in rr for rr in reasons))
    sentiment = "bull" if "bullish" in " ".join(reasons).lower() or "breakout" in " ".join(reasons).lower() else "bear" if "bearish" in " ".join(reasons).lower() else "neutral"
    return {"score":round(normalized,1),"confidence":conf,"reasons":reasons,"sentiment":sentiment}

def evaluate(ticker):
    df,iv=fetch_data(ticker)
    if df.empty: return {"ticker":ticker,"error":"no data"}
    df=compute_indicators(df)
    idx=df.index[-1]
    s=score_bar(df,idx)
    return {"ticker":ticker,"score":s["score"],"confidence":s["confidence"],
            "sentiment":s["sentiment"],"reasons":s["reasons"],
            "Close":float(df.loc[idx,"Close"]),
            "Volume":int(df.loc[idx,"Volume"]) if "Volume" in df else 0,
            "interval":iv,"time":idx.strftime("%Y-%m-%d %H:%M")}

def scan_all():
    out=[]
    for t in TICKERS:
        try: out.append(evaluate(t))
        except Exception as e: out.append({"ticker":t,"error":str(e)})
    df=pd.DataFrame(out)
    if "score" not in df: return []
    df=df.sort_values(by=["score","confidence"],ascending=[False,False])
    top3=df.head(3)["ticker"].tolist()
    df["rank"]=range(1,len(df)+1)
    df["is_top3"]=df["ticker"].isin(top3)
    return df.to_dict(orient="records")

# ===== Web UI =====
HTML="""
<!doctype html><html><head><meta charset="utf-8"/>
<title>Octella Live Top-3</title>
<style>
body{font-family:Segoe UI,Arial;background:#f5f6fa;margin:20px}
table{width:100%;border-collapse:collapse;background:#fff;box-shadow:0 2px 8px rgba(0,0,0,0.05)}
th,td{padding:10px 12px;border-bottom:1px solid #eee;font-size:13px}
th{background:#fafafa;color:#334155;text-align:left}
tr.bull{background:#ecfdf5}
tr.bear{background:#fef2f2}
tr.top3 td{font-weight:600;border-left:4px solid #16a34a}
.badge{padding:2px 6px;border-radius:6px;font-size:11px;font-weight:600}
.badge.bull{background:#bbf7d0;color:#14532d}
.badge.bear{background:#fecaca;color:#7f1d1d}
.badge.neutral{background:#e2e8f0;color:#0f172a}
.reasons{color:#475569;font-size:12px}
</style></head><body>
<h2>Octella Live Top-3 (auto-refresh {{r}}s)</h2>
<table id="tbl"><thead><tr><th>#</th><th>Ticker</th><th>Score</th><th>Conf%</th><th>Close</th><th>Vol</th><th>Sentiment</th><th>Interval</th><th>Reasons</th></tr></thead><tbody></tbody></table>
<script>
const REFRESH={{r}};
async function load(){
 let res=await fetch('/data'); let j=await res.json();
 let tb=document.querySelector('#tbl tbody'); tb.innerHTML='';
 j.forEach(r=>{
  let tr=document.createElement('tr');
  tr.className=(r.sentiment||'')+(r.is_top3?' top3':'');
  let badge='<span class="badge '+(r.sentiment||'neutral')+'">'+(r.sentiment||'neutral')+'</span>';
  tr.innerHTML=`<td>${r.rank||''}</td><td>${r.ticker}</td><td>${r.score}</td><td>${r.confidence}</td><td>${r.Close?.toFixed(2)||''}</td><td>${r.Volume||''}</td><td>${badge}</td><td>${r.interval||''}</td><td class='reasons'>${(r.reasons||[]).join('; ')}</td>`;
  tb.appendChild(tr);
 });
}
load(); setInterval(load,REFRESH*1000);
</script></body></html>
"""

@app.route("/")
def home(): return render_template_string(HTML,r=REFRESH_SECS)

@app.route("/data")
def data(): return jsonify(scan_all())

if __name__ == "__main__":
    app.run_server(host="0.0.0.0", port=8050, debug=False)

