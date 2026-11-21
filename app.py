"""
Verity Signals web app: type a company name, get a calibrated, honest signal.
Run locally:  streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st
import yfinance as yf

from calibrated_signals import base_models, buy_or_not, decide, fit_and_score, has_edge
from ledger import HashChainLedger
from stock_prediction import build_features

st.set_page_config(page_title="Verity Signals", page_icon="📈", layout="centered")
LEDGER_PATH = "live_ledger.jsonl"


@st.cache_data(ttl=3600, show_spinner=False)
def search(query):
    """Company name -> list of matching tickers (Yahoo Finance search)."""
    out = []
    try:
        for q in yf.Search(query, max_results=8).quotes:
            if q.get("quoteType") in ("EQUITY", "ETF"):
                out.append({"symbol": q["symbol"], "exch": q.get("exchDisp", ""),
                            "name": q.get("shortname") or q.get("longname") or q["symbol"]})
    except Exception:
        pass
    if not out and " " not in query.strip() and len(query.strip()) <= 12:
        out = [{"symbol": query.strip().upper(), "name": query.strip().upper(), "exch": "typed as ticker"}]
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def get_prices(ticker):
    try:
        df = yf.download(ticker, start="2012-01-01", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def analyse(ticker, model_name, cost):
    df = get_prices(ticker)
    if len(df) < 800:  # about 3+ years of trading days
        return None
    res = fit_and_score(df, model_name, "sigmoid", cost, refit_for_live=True)
    X_last = build_features(df).dropna().iloc[[-1]]
    p = float(res["live_model"].predict_proba(X_last)[:, 1][0])
    return {"df": df, "res": res, "p_up": p, "as_of": X_last.index[0],
            "decision": str(decide([p], res["margin"])[0])}


st.title("📈 Verity Signals")
st.caption("An honest AI stock signal: calibrated probabilities, the freedom to abstain, "
           "and a tamper-evident log. Educational project, not financial advice.")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(base_models()))
    cost = st.slider("Trading cost per trade (%)", 0.0, 0.5, 0.1, 0.05) / 100
    st.caption("Costs are subtracted in the backtest. Real trading costs matter.")

query = st.text_input("Company name or ticker", placeholder="e.g. Apple, Tesla, Reliance, MSFT")
if not query.strip():
    st.info("Type a company name above and press Enter.")
    st.stop()

matches = search(query.strip())
if not matches:
    st.error("No match found. Try the exact ticker (Indian stocks need a suffix, e.g. TCS.NS).")
    st.stop()
labels = [f"{m['name']} ({m['symbol']}, {m['exch']})" for m in matches]
pick = matches[labels.index(st.selectbox("Did you mean:", labels))]
ticker = pick["symbol"]

with st.spinner(f"Downloading prices and fitting the {model_name} model..."):
    out = analyse(ticker, model_name, cost)
if out is None:
    st.error("Not enough price history (about 3+ years needed), or the download failed. Try another ticker.")
    st.stop()
df, res, p_up, decision = out["df"], out["res"], out["p_up"], out["decision"]
edge = has_edge(res)
verdict, why = buy_or_not(decision, edge)

st.subheader(f"{pick['name']} ({ticker})")
st.caption(f"Price data through {out['as_of'].date()} | {len(df):,} trading days")
c1, c2, c3 = st.columns(3)
c1.metric("P(up next session)", f"{p_up:.1%}")
c2.metric("Signal", decision)
c3.metric("Abstention margin", f"±{res['margin'] * 100:.0f} pts")
(st.success if verdict == "BUY" else st.warning)(f"**{verdict}**: {why}")
st.caption("Horizon: the next trading session only. “Don’t buy” means no reason to buy, not a call to sell. "
           "Educational project, not financial advice.")
st.write({"LONG": "The model is confident enough that the stock will rise to say LONG.",
          "DOWN": "The model is confident enough that the stock will fall to say DOWN.",
          "ABSTAIN": "The model is not confident enough either way, so it abstains. "
                     "Staying quiet is a feature, not a bug."}[decision])

st.header("Does this model deserve trust?")
m, s = res["metrics_cal"], res["selective"]
st.table(pd.DataFrame({
    "Measure": ["Brier score (lower is better)", "Brier of 'always predict base rate'",
                "Calibration error (ECE)", "AUC (0.5 = coin flip)", "Accuracy when it speaks",
                "Share of days it speaks", "p-value vs coin flip"],
    "Value": [f"{m['Brier']:.4f}", f"{res['brier_prior']:.4f}", f"{m['ECE']:.4f}", f"{m['AUC']:.3f}",
              "n/a" if s["n"] == 0 else f"{s['accuracy']:.1%}", f"{s['coverage']:.0%}",
              "n/a" if s["n"] == 0 else f"{s['p_value']:.3f}"]}).set_index("Measure"))
if edge:
    st.success("Some evidence of edge on the held-out test period. That is still not proof of future performance.")
else:
    st.warning("No demonstrated edge on the held-out test period. Treat today's signal as noise. "
               "Markets are hard to predict, and saying so is the point.")
st.caption("Test period: the most recent 20% of history, never used for training or for picking the margin.")

st.header("Backtest on the test period")
st.line_chart(pd.DataFrame({"Buy & hold": (1 + res["buyhold"]).cumprod(),
                            "Model + abstention": (1 + res["strategy"]).cumprod()}))
st.line_chart(df["Close"].rename("Closing price"))

with st.expander("Proof ledger: log this prediction"):
    st.write("Adds this prediction to a hash-chained log. Editing any past entry breaks the chain.")
    if st.button("Log prediction"):
        led = HashChainLedger(LEDGER_PATH)
        dup = any(e["record"].get("ticker") == ticker and e["record"].get("as_of") == str(out["as_of"].date())
                  and e["record"].get("model") == model_name for e in led.entries())
        if dup:
            st.info("Already logged for this date.")
        else:
            led.append({"type": "prediction", "source": "live", "ticker": ticker, "model": model_name,
                        "as_of": str(out["as_of"].date()), "last_close": float(df["Close"].iloc[-1]),
                        "p_up": round(p_up, 6), "margin": res["margin"], "decision": decision, "verdict": verdict})
            st.success(f"Logged. Anchor hash: {led.head()}")
    led = HashChainLedger(LEDGER_PATH)
    ok, msg = led.verify()
    st.write(f"Ledger check: {'OK' if ok else 'FAILED'}: {msg}")
    st.caption("On free hosting the file may reset when the app restarts. Publish the anchor hash elsewhere.")
