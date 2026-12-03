import io
import os
import pandas as pd
import streamlit as st
import yfinance as yf
import pretrained as pt
from calibrated_signals import buy_or_not
from ledger import HashChainLedger
st.set_page_config(page_title="Verity Signals", page_icon="📈", layout="centered")
LEDGER_PATH = "live_ledger.jsonl"

@st.cache_resource(show_spinner=False)
def get_model(tag):
    return pt.load(tag)

@st.cache_data(ttl=3600, show_spinner=False)
def search(query):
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
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df[df["Close"] > 0]
    except Exception:
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def get_csv(raw):
    return pt.longest_clean_run(pt.read_csv(io.BytesIO(raw)))


st.title("📈 Verity Signals")
st.caption("An honest AI stock signal: calibrated probabilities, the freedom to abstain, "
           "and a tamper-evident log. Educational project, not financial advice.")
tags = pt.list_models()
if not tags:
    st.error("No trained models found in the trained/ folder. Run: python train_on_csv.py <your csv>")
    st.stop()
labels = {t: get_model(t)[1]["label"] for t in tags}
with st.sidebar:
    st.header("Settings")
    tag = st.selectbox("Trained model", tags, format_func=lambda t: labels[t])
    model, meta = get_model(tag)
    tr = meta["trained_on"]
    st.caption(f"Trained once on {tr['rows']:,} days of synthetic data ({tr['start']} to {tr['end']}). "
               f"Trading cost in its backtest: {meta['cost_per_trade']:.1%} per trade.")

needs_csv = meta["uses_csv_columns"]
if needs_csv:
    source = "CSV file"
    st.info("This model uses the CSV's own RSI, MACD and Sentiment columns, so it needs a CSV with those columns.")
else:
    source = st.radio("Price data", ["Search a ticker (Yahoo Finance)", "CSV file"], horizontal=True)

if source == "CSV file":
    up = st.file_uploader("Price CSV (Date, Open, High, Low, Close, Volume, plus RSI, MACD, Sentiment for this model)"
                          if needs_csv else "Price CSV (Date, Open, High, Low, Close, Volume)", type="csv")
    if up is not None:
        raw, name = up.getvalue(), up.name
    elif os.path.exists(pt.DEFAULT_CSV):
        with open(pt.DEFAULT_CSV, "rb") as f:
            raw = f.read()
        name = os.path.basename(pt.DEFAULT_CSV)
        st.caption(f"No file uploaded, using {name} next to the app.")
    else:
        st.info("Upload a CSV to continue.")
        st.stop()
    try:
        df = get_csv(raw)
    except Exception as e:
        st.error(f"Could not read the CSV: {e}")
        st.stop()
    ticker, title = name, name
else:
    query = st.text_input("Company name or ticker", placeholder="e.g. Apple, Tesla, Reliance, MSFT")
    if not query.strip():
        st.info("Type a company name above and press Enter.")
        st.stop()
    matches = search(query.strip())
    if not matches:
        st.error("No match found. Try the exact ticker (Indian stocks need a suffix, e.g. TCS.NS).")
        st.stop()
    names = [f"{m['name']} ({m['symbol']}, {m['exch']})" for m in matches]
    pick = matches[names.index(st.selectbox("Did you mean:", names))]
    ticker, title = pick["symbol"], f"{pick['name']} ({pick['symbol']})"
    with st.spinner("Downloading prices..."):
        df = get_prices(ticker)

if len(df) < 300:
    st.error("Not enough price history (about 300 trading days needed), or the download failed.")
    st.stop()
try:
    p_up, as_of, decision = pt.predict_latest(model, meta, df)
except ValueError as e:
    st.error(str(e))
    st.stop()
edge = meta["has_edge"]
verdict, why = buy_or_not(decision, edge)
st.subheader(title)
st.caption(f"Price data through {as_of.date()} | {len(df):,} trading days")
c1, c2, c3 = st.columns(3)
c1.metric("P(up next session)", f"{p_up:.1%}")
c2.metric("Signal", decision)
c3.metric("Abstention margin", f"±{meta['margin'] * 100:.0f} pts")
(st.success if verdict == "BUY" else st.warning)(f"**{verdict}**: {why}")
st.caption("Horizon: the next trading session only. “Don’t buy” means no reason to buy, not a call to sell. "
           "Educational project, not financial advice.")
st.write({"LONG": "The model is confident enough that the stock will rise to say LONG.",
          "DOWN": "The model is confident enough that the stock will fall to say DOWN.",
          "ABSTAIN": "The model is not confident enough either way, so it abstains. "
                     "Staying quiet is a feature, not a bug."}[decision])

st.header("Does this model deserve trust?")
st.warning(f"These figures were measured once, when the model was trained, on its own held-out test period "
           f"({meta['test_period']['days']:,} days from {meta['test_period']['start']}) of synthetic data. "
           f"They do not describe {ticker}.")
m = meta["metrics"]
na = lambda v, f: "n/a" if v is None else f.format(v)
st.table(pd.DataFrame({
    "Measure": ["Brier score (lower is better)", "Brier of 'always predict base rate'",
                "Calibration error (ECE)", "AUC (0.5 = coin flip)", "Accuracy when it speaks",
                "Share of days it speaks", "p-value vs coin flip"],
    "Value": [f"{m['brier']:.4f}", f"{m['brier_base_rate']:.4f}", f"{m['ece_cal']:.4f}", f"{m['auc']:.3f}",
              na(m["acc_when_spoke"], "{:.1%}"), f"{m['coverage']:.0%}",
              na(m["p_value"], "{:.3f}")]}).set_index("Measure"))
if edge:
    st.success("Some evidence of edge on the held-out test period. That is still not proof of future performance.")
else:
    st.warning("No demonstrated edge on the held-out test period. Treat today's signal as noise. "
               "Markets are hard to predict, and saying so is the point.")
st.caption("Test period: the most recent 20% of the training data, never used for training or for picking the margin.")

st.header("Backtest on the training test period")
cv = meta["curves"]
st.line_chart(pd.DataFrame({"Buy & hold": cv["buy_and_hold"], "Model + abstention": cv["model_plus_abstention"]},
                           index=pd.to_datetime(cv["dates"])))
st.line_chart(df["Close"].rename("Closing price"))

with st.expander("Proof ledger: log this prediction"):
    st.write("Adds this prediction to a hash-chained log. Editing any past entry breaks the chain.")
    if st.button("Log prediction"):
        led = HashChainLedger(LEDGER_PATH)
        dup = any(e["record"].get("ticker") == ticker and e["record"].get("as_of") == str(as_of.date())
                  and e["record"].get("model") == tag for e in led.entries())
        if dup:
            st.info("Already logged for this date.")
        else:
            led.append({"type": "prediction", "source": "live", "ticker": ticker, "model": tag,
                        "as_of": str(as_of.date()), "last_close": float(df["Close"].loc[as_of]),
                        "p_up": round(p_up, 6), "margin": meta["margin"], "decision": decision, "verdict": verdict})
            st.success(f"Logged. Anchor hash: {led.head()}")
    led = HashChainLedger(LEDGER_PATH)
    ok, msg = led.verify()
    st.write(f"Ledger check: {'OK' if ok else 'FAILED'}: {msg}")
    st.caption("On free hosting the file may reset when the app restarts. Publish the anchor hash elsewhere.")
