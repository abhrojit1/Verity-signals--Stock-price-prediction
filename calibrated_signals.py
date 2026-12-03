import argparse
import os
import shutil
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ledger import HashChainLedger
from stock_prediction import build_features, load_data, make_features
warnings.filterwarnings("ignore")
MARGINS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10]   # candidate abstention margins
MIN_COVERAGE = 0.05                                          # must speak on >=5% of days
def base_models():
    return {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=0, n_jobs=-1),
    }
def calibrated(est, method="sigmoid"):
    """Wrap a classifier so predict_proba is calibrated, using time-ordered folds."""
    return CalibratedClassifierCV(clone(est), method=method, cv=TimeSeriesSplit(n_splits=5))
def expected_calibration_error(y, p, bins=10):
    """Average gap between predicted probability and observed frequency, weighted by bin size."""
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)
def prob_metrics(y, p):
    return {
        "Brier": brier_score_loss(y, p),
        "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "ECE": expected_calibration_error(np.asarray(y), np.asarray(p)),
        "AUC": roc_auc_score(y, p),
        "Accuracy": float(np.mean((p > 0.5) == (np.asarray(y) == 1))),
    }
def decide(p_up, margin):
    p = np.asarray(p_up)
    return np.where(p >= 0.5 + margin, "LONG", np.where(p <= 0.5 - margin, "DOWN", "ABSTAIN"))
def strategy_returns(decision, ret, cost):
    pos = pd.Series((np.asarray(decision) == "LONG").astype(float), index=ret.index)
    trades = pos.diff().abs().fillna(0.0)
    return pos * ret - trades * cost
def sharpe(r):
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0
def selective_stats(decision, ret):
    decision = np.asarray(decision)
    spoke = decision != "ABSTAIN"
    n = int(spoke.sum())
    if n == 0:
        return {"coverage": 0.0, "n": 0, "accuracy": np.nan, "p_value": np.nan}
    correct = ((ret.values > 0) == (decision == "LONG"))[spoke]
    k = int(correct.sum())
    return {"coverage": n / len(decision), "n": n, "accuracy": k / n,
            "p_value": binomtest(k, n, 0.5, alternative="greater").pvalue}
def has_edge(res):
    m = res["metrics_cal"]
    return bool(m["Brier"] < res["brier_prior"] and m["AUC"] >= 0.53)
def buy_or_not(decision, edge):
    if decision == "LONG" and edge:
        return "BUY", "The model is confident the stock rises next session, and it showed evidence of edge on held-out data."
    if decision == "LONG":
        return "DON'T BUY", "The model leans up, but it showed no demonstrated edge on held-out data, so there is no reliable reason to act."
    if decision == "DOWN":
        return "DON'T BUY", "The model is confident the stock falls next session."
    return "DON'T BUY", "The model abstained: it has no confident call either way."
def choose_margin(p_valid, ret_valid, cost):
    best, best_sh = MARGINS[-1], -np.inf
    for m in MARGINS:
        d = decide(p_valid, m)
        if selective_stats(d, ret_valid)["coverage"] < MIN_COVERAGE:
            continue
        sh = sharpe(strategy_returns(d, ret_valid, cost))
        if sh > best_sh:
            best, best_sh = m, sh
    return best, best_sh
def fit_and_score(df, model_name="Logistic", method="sigmoid", cost=0.001, refit_for_live=False):
    X, ret = make_features(df)
    up = (ret > 0).astype(int)
    n = len(X)
    i1, i2 = int(n * 0.6), int(n * 0.8)
    Xf, Xv, Xt = X.iloc[:i1], X.iloc[i1:i2], X.iloc[i2:]
    uf, uv, ut = up.iloc[:i1], up.iloc[i1:i2], up.iloc[i2:]
    rv, rt = ret.iloc[i1:i2], ret.iloc[i2:]
    base = base_models()[model_name]
    raw = clone(base).fit(Xf, uf)
    cal = calibrated(base, method).fit(Xf, uf)
    p_raw_t = raw.predict_proba(Xt)[:, 1]
    p_cal_t = cal.predict_proba(Xt)[:, 1]
    p_cal_v = cal.predict_proba(Xv)[:, 1]
    margin, val_sharpe = choose_margin(p_cal_v, rv, cost)
    dec_t = decide(p_cal_t, margin)
    strat = strategy_returns(dec_t, rt, cost)
    prior = float(uf.mean())
    out = {
        "model": model_name, "margin": margin, "val_sharpe": val_sharpe,
        "metrics_raw": prob_metrics(ut, p_raw_t),
        "metrics_cal": prob_metrics(ut, p_cal_t),
        "brier_prior": brier_score_loss(ut, np.full(len(ut), prior)),
        "selective": selective_stats(dec_t, rt),
        "strategy": strat, "buyhold": rt, "decision": dec_t,
        "p_raw": p_raw_t, "p_cal": p_cal_t, "y_test": ut, "ret_test": rt,
        "X_test_index": Xt.index, "split_dates": (Xt.index[0], Xv.index[0]),
    }
    if refit_for_live:  # final model uses fit+validation data, same margin
        out["live_model"] = calibrated(base, method).fit(pd.concat([Xf, Xv]), pd.concat([uf, uv]))
    return out
def make_synthetic(seed, n=2500):
    """Pure random walk: by construction there is NO edge to find."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2024-12-31", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.003, n)),
        "High": close * (1 + np.abs(rng.normal(0, 0.005, n))),
        "Low": close * (1 - np.abs(rng.normal(0, 0.005, n))),
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float)}, index=idx)
def replay_into_ledger(res, df, ticker, path, cost):
    if os.path.exists(path):
        os.remove(path)
    led = HashChainLedger(path)
    close = df["Close"]
    for t, p, d, r in zip(res["X_test_index"], res["p_cal"], res["decision"], res["ret_test"]):
        pred = led.append({
            "type": "prediction", "source": "replay", "ticker": ticker, "model": res["model"],
            "as_of": str(t.date()), "last_close": float(close.loc[t]),
            "p_up": round(float(p), 6), "margin": res["margin"], "decision": str(d)}, fsync=False)
        led.append({
            "type": "outcome", "source": "replay", "pred_seq": pred["seq"], "ticker": ticker,
            "as_of": str(t.date()), "realized_return": float(r), "decision": str(d),
            "correct": None if d == "ABSTAIN" else bool((r > 0) == (d == "LONG")),
            "position_return": float(r) if d == "LONG" else 0.0}, fsync=False)
    return led
def tamper_demo(path):
    bad = path.replace(".jsonl", "_tampered.jsonl")
    shutil.copy(path, bad)
    import json
    with open(bad, encoding="utf-8") as f:
        lines = f.readlines()
    k = len(lines) // 2
    e = json.loads(lines[k])
    if e["record"].get("type") == "outcome":
        e["record"]["realized_return"] = 0.05
    else:
        e["record"]["p_up"] = 0.99
    lines[k] = json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n"
    with open(bad, "w", encoding="utf-8") as f:
        f.writelines(lines)
    ok, msg = HashChainLedger(bad).verify()
    print(f"  Tampered copy ({os.path.basename(bad)}): verify -> {'OK' if ok else 'FAILED'}: {msg}")
def print_scoreboard(led):
    recs = [e["record"] for e in led.entries()]
    preds = [r for r in recs if r["type"] == "prediction" and r.get("source") == "live"]
    outs = [r for r in recs if r["type"] == "outcome" and r.get("source") == "live"]
    print(f"\nLive scoreboard: {len(preds)} predictions, {len(outs)} settled")
    spoke = [o for o in outs if o["correct"] is not None]
    if spoke:
        k = sum(o["correct"] for o in spoke)
        print(f"  Spoke on {len(spoke)}/{len(outs)} settled days; correct {k} ({k / len(spoke):.1%}); "
              f"abstained {len(outs) - len(spoke)}")
        strat = np.prod([1 + o["position_return"] for o in outs]) - 1
        bh = np.prod([1 + o["realized_return"] for o in outs]) - 1
        print(f"  Cumulative return (before costs): strategy {strat:.2%} | buy-and-hold {bh:.2%}")
    print("  Keep in mind: a short record says almost nothing. Wait for hundreds of settled days.")
def run_backtest(args):
    os.makedirs(args.out, exist_ok=True)
    df = load_data(args.ticker, args.start, None, args.offline)
    rows, results = [], {}
    for name in base_models():
        res = fit_and_score(df, name, args.method, args.cost)
        results[name] = res
        s = res["selective"]
        strat_ret = (1 + res["strategy"]).prod() - 1
        rows.append({
            "model": name,
            "Brier raw": res["metrics_raw"]["Brier"], "Brier cal": res["metrics_cal"]["Brier"],
            "ECE raw": res["metrics_raw"]["ECE"], "ECE cal": res["metrics_cal"]["ECE"],
            "AUC cal": res["metrics_cal"]["AUC"], "margin": res["margin"],
            "coverage": s["coverage"], "acc when spoke": s["accuracy"], "p-value": s["p_value"],
            "net return": strat_ret, "Sharpe": sharpe(res["strategy"])})
    table = pd.DataFrame(rows).set_index("model")
    first = next(iter(results.values()))
    bh = (1 + first["buyhold"]).prod() - 1
    print(f"\nTest period starts {first['split_dates'][0].date()} | method: {args.method} calibration")
    print("Brier score of the 'always predict the base rate' baseline: "
          f"{first['brier_prior']:.4f}  (a useful model must beat this)")
    print("\n=== Calibration, abstention and net-of-cost results (test set) ===")
    print(table.round(4).to_string())
    print(f"\nBuy-and-hold over the test period: {bh:.2%} (Sharpe {sharpe(first['buyhold']):.2f})")
    print("p-value: chance of seeing this accuracy on spoken days if the model had no skill (50%).")
    print("Caution: we tried several models and margins, so treat p-values as optimistic.")
    table.to_csv(os.path.join(args.out, "calibrated_metrics.csv"))
    best = table["Brier cal"].idxmin()
    r = results[best]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    for label, p in (("raw", r["p_raw"]), ("calibrated", r["p_cal"])):
        bins = pd.cut(p, np.linspace(0.3, 0.7, 9))
        g = pd.DataFrame({"p": p, "y": r["y_test"].values}).groupby(bins, observed=True).mean()
        ax.plot(g["p"], g["y"], marker="o", label=label)
    ax.plot([0.3, 0.7], [0.3, 0.7], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted P(up)"); ax.set_ylabel("Observed frequency of up days")
    ax.set_title(f"Reliability diagram: {best}"); ax.legend()
    # Selective accuracy vs coverage (diagnostic on test set only)
    ax = axes[1]
    cov, acc = [], []
    for m in MARGINS:
        st = selective_stats(decide(r["p_cal"], m), r["ret_test"])
        if st["n"] >= 20:
            cov.append(st["coverage"]); acc.append(st["accuracy"])
    ax.plot(cov, acc, marker="o"); ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("Coverage (share of days the model speaks)"); ax.set_ylabel("Accuracy on those days")
    ax.set_title("Abstention trade-off (test set, diagnostic)")
    # Equity curves
    ax = axes[2]
    ax.plot((1 + r["buyhold"]).cumprod(), color="black", lw=2, label="Buy & hold")
    ax.plot((1 + r["strategy"]).cumprod(), label=f"{best} + abstention")
    ax.set_title(f"Growth of 1 unit (cost {args.cost:.2%}/trade)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "05_calibration_abstention.png"), dpi=130)
    plt.close(fig)
    path = os.path.join(args.out, "replay_ledger.jsonl")
    led = replay_into_ledger(r, df, args.ticker, path, args.cost)
    ok, msg = led.verify()
    print(f"\nLedger replay ({best}): verify -> {'OK' if ok else 'FAILED'}: {msg}")
    tamper_demo(path)
    print(f"Saved metrics, figure and ledger to {args.out}/")
def run_placebo(args):
    print(f"Placebo test: {args.runs} random-walk series, Logistic model, {args.method} calibration")
    hits, tested = 0, 0
    for seed in range(args.runs):
        res = fit_and_score(make_synthetic(seed), "Logistic", args.method, args.cost)
        s = res["selective"]
        if s["n"] >= 30:
            tested += 1
            hits += s["p_value"] < 0.05
    rate = hits / max(tested, 1)
    print(f"  Series where the method claimed a 'significant' edge (p<0.05): {hits}/{tested} = {rate:.0%}")
    print("  Expected for a leak-free method with no real edge: about 5% (some noise is normal).")
    verdict = "PASS" if rate <= 0.20 else "FAIL (look for look-ahead leakage or a broken split)"
    print(f"  Verdict: {verdict}")
def run_live_trained(args):
    """Predict with a model saved by train_on_csv.py instead of fitting a new one."""
    import pretrained
    model, meta = pretrained.load(args.trained)
    if args.csv:
        df = pretrained.longest_clean_run(pretrained.read_csv(args.csv))
        ticker = os.path.basename(args.csv)
    elif meta["uses_csv_columns"]:
        raise SystemExit("This model needs --csv with RSI, MACD and Sentiment columns.")
    else:
        df, ticker = load_data(args.ticker, args.start, None, args.offline), args.ticker
    if args.as_of:
        df = df.loc[:args.as_of]
    led = HashChainLedger(args.ledger)
    ok, msg = led.verify()
    if not ok:
        raise SystemExit(f"Ledger failed verification, refusing to append: {msg}")
    p_up, as_of, decision = pretrained.predict_latest(model, meta, df)
    for e in led.entries():
        r = e["record"]
        if (r["type"] == "prediction" and r.get("source") == "live" and r["ticker"] == ticker
                and r["as_of"] == str(as_of.date()) and r["model"] == args.trained):
            raise SystemExit(f"Already logged a prediction for {ticker} as of {as_of.date()}.")
    verdict, why = buy_or_not(decision, meta["has_edge"])
    entry = led.append({
        "type": "prediction", "source": "live", "ticker": ticker, "model": args.trained,
        "as_of": str(as_of.date()), "last_close": float(df["Close"].loc[as_of]),
        "p_up": round(p_up, 6), "margin": meta["margin"], "decision": decision, "verdict": verdict})
    print(f"{ticker} as of {as_of.date()}: P(up tomorrow) = {p_up:.3f} -> {decision} "
          f"(abstention margin {meta['margin']:.2f}, trained model {args.trained})")
    print(f"Verdict: {verdict}. {why}")
    print("(Next session only. Educational project, not financial advice.)")
    print(f"Logged as ledger entry #{entry['seq']}. Publish this anchor hash: {led.head()}")
def run_live(args):
    if args.trained:
        return run_live_trained(args)
    df = load_data(args.ticker, args.start, None, args.offline)
    if args.as_of:
        df = df.loc[:args.as_of]
    led = HashChainLedger(args.ledger)
    ok, msg = led.verify()
    if not ok:
        raise SystemExit(f"Ledger failed verification, refusing to append: {msg}")
    model_name = args.model
    res = fit_and_score(df, model_name, args.method, args.cost, refit_for_live=True)
    X_last = build_features(df).dropna().iloc[[-1]]
    as_of = X_last.index[0]
    for e in led.entries():
        r = e["record"]
        if (r["type"] == "prediction" and r.get("source") == "live" and r["ticker"] == args.ticker
                and r["as_of"] == str(as_of.date()) and r["model"] == model_name):
            raise SystemExit(f"Already logged a prediction for {args.ticker} as of {as_of.date()}.")
    p_up = float(res["live_model"].predict_proba(X_last)[:, 1][0])
    decision = str(decide([p_up], res["margin"])[0])
    verdict, why = buy_or_not(decision, has_edge(res))
    entry = led.append({
        "type": "prediction", "source": "live", "ticker": args.ticker, "model": model_name,
        "as_of": str(as_of.date()), "last_close": float(df["Close"].loc[as_of]),
        "p_up": round(p_up, 6), "margin": res["margin"], "decision": decision, "verdict": verdict})
    print(f"{args.ticker} as of {as_of.date()}: P(up tomorrow) = {p_up:.3f} -> {decision} "
          f"(abstention margin {res['margin']:.2f})")
    print(f"Verdict: {verdict}. {why}")
    print("(Next session only. Educational project, not financial advice.)")
    print(f"Logged as ledger entry #{entry['seq']}. Publish this anchor hash: {led.head()}")
def run_settle(args):
    led = HashChainLedger(args.ledger)
    ok, msg = led.verify()
    if not ok:
        raise SystemExit(f"Ledger failed verification: {msg}")
    recs = [e for e in led.entries()]
    settled = {e["record"]["pred_seq"] for e in recs if e["record"]["type"] == "outcome"
               and e["record"].get("source") == "live"}
    cache, n_new = {}, 0
    for e in recs:
        r = e["record"]
        if r["type"] != "prediction" or r.get("source") != "live" or e["seq"] in settled:
            continue
        tk = r["ticker"]
        if tk not in cache:
            cache[tk] = load_data(tk, args.start, None, args.offline)
        df = cache[tk]
        as_of = pd.Timestamp(r["as_of"])
        after = df.loc[df.index > as_of]
        if as_of not in df.index or after.empty:
            continue
        ret = float(after["Close"].iloc[0] / df["Close"].loc[as_of] - 1)  # same price basis
        d = r["decision"]
        led.append({
            "type": "outcome", "source": "live", "pred_seq": e["seq"], "ticker": tk,
            "as_of": r["as_of"], "next_date": str(after.index[0].date()),
            "realized_return": ret, "decision": d,
            "correct": None if d == "ABSTAIN" else bool((ret > 0) == (d == "LONG")),
            "position_return": ret if d == "LONG" else 0.0})
        n_new += 1
    print(f"Settled {n_new} prediction(s). New anchor hash: {led.head()}")
    print_scoreboard(led)
def run_verify(args):
    led = HashChainLedger(args.ledger)
    ok, msg = led.verify(expected_head=args.anchor)
    print(f"{'OK' if ok else 'FAILED'}: {msg}")
    if ok:
        print_scoreboard(led)
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", nargs="?", default="backtest",
                   choices=["backtest", "placebo", "live", "settle", "verify"])
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--model", default="Logistic", choices=list(base_models()))
    p.add_argument("--method", default="sigmoid", choices=["sigmoid", "isotonic"])
    p.add_argument("--cost", type=float, default=0.001)
    p.add_argument("--offline", action="store_true", help="use synthetic data")
    p.add_argument("--runs", type=int, default=20, help="placebo: number of random-walk series")
    p.add_argument("--ledger", default="live_ledger.jsonl")
    p.add_argument("--anchor", default=None, help="verify: published head hash to compare against")
    p.add_argument("--as-of", default=None, help="live: cut the data at this date (testing only)")
    p.add_argument("--trained", default=None, help="live: tag of a model saved in trained/ (see train_on_csv.py)")
    p.add_argument("--csv", default=None, help="live with --trained: price CSV to predict from")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    {"backtest": run_backtest, "placebo": run_placebo, "live": run_live,
     "settle": run_settle, "verify": run_verify}[args.mode](args)
if __name__ == "__main__":
    main()
