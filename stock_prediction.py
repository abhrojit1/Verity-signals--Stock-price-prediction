import argparse
import os
import warnings
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
def load_data(ticker, start, end=None, offline=False):
    if not offline:
        try:
            import yfinance as yf

            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df) > 500:
                print(f"Loaded {len(df)} rows of {ticker} ({df.index[0].date()} to {df.index[-1].date()})")
                return df
            print("Downloaded data too short, using synthetic data instead.")
        except Exception as e:  
            print(f"Could not download data ({e}). Using synthetic data instead.")
    rng = np.random.default_rng(42)
    n = 2500
    idx = pd.bdate_range(end="2024-12-31", periods=n)
    ret = rng.normal(0.0004, 0.015, n)
    close = 100 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    print("Using SYNTHETIC random-walk data (expect ~50% directional accuracy).")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx
    )
def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)
def build_features(df):

    close = df["Close"]
    ret = close.pct_change()
    X = pd.DataFrame(index=df.index)
    for k in range(5):                                   
        X[f"ret_lag{k}"] = ret.shift(k)
    for w in (5, 10, 20):                                
        X[f"mom_{w}"] = close.pct_change(w)
    for w in (10, 20, 50):                               
        X[f"sma_ratio_{w}"] = close / close.rolling(w).mean() - 1
    X["vol_10"] = ret.rolling(10).std()
    X["vol_30"] = ret.rolling(30).std()
    X["rsi_14"] = rsi(close)
    macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
    X["macd"] = macd / close
    X["volume_ratio"] = np.log1p(df["Volume"]) - np.log1p(df["Volume"].rolling(20).mean())  
    X["hl_range"] = (df["High"] - df["Low"]) / close
    return X.replace([np.inf, -np.inf], np.nan)  
def make_features(df):
    X = build_features(df)
    y = df["Close"].pct_change().shift(-1).rename("target")
    data = pd.concat([X, y], axis=1).dropna()
    return data.drop(columns="target"), data["target"]
def directional_accuracy(y_true, y_pred):
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))
def backtest(pred, actual_ret, cost=0.001):
    signal = (pred > 0).astype(int)
    trades = signal.diff().abs().fillna(0)
    return signal * actual_ret - trades * cost

def sharpe(r):
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2012-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--test-size", type=float, default=0.2, help="fraction of data (most recent) for testing")
    p.add_argument("--cost", type=float, default=0.001, help="transaction cost per trade (0.001 = 0.1%%)")
    p.add_argument("--offline", action="store_true", help="use synthetic data")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_data(args.ticker, args.start, args.end, args.offline)
    X, y = make_features(df)
    split = int(len(X) * (1 - args.test_size))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(f"Train: {len(X_train)} days | Test: {len(X_test)} days "
          f"({X_test.index[0].date()} to {X_test.index[-1].date()})")
    close = df["Close"]
    next_close = close.shift(-1).loc[X_test.index]
    r2_level = r2_score(next_close, close.loc[X_test.index])
    print(f"\n[Trap] R^2 of 'tomorrow's price = today's price': {r2_level:.4f}  <- looks amazing, teaches nothing")
    models = {
        "Baseline (mean return)": DummyRegressor(strategy="mean"),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=0, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0),
    }
    tscv = TimeSeriesSplit(n_splits=5)
    rows, preds = [], {}
    for name, model in models.items():
        cv_rmse = -cross_val_score(model, X_train, y_train, cv=tscv,
                                   scoring="neg_root_mean_squared_error").mean()
        model.fit(X_train, y_train)
        pred = pd.Series(model.predict(X_test), index=X_test.index)
        preds[name] = pred
        strat = backtest(pred, y_test, args.cost)
        rows.append({
            "model": name,
            "CV RMSE (train)": cv_rmse,
            "Test RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "Test MAE": mean_absolute_error(y_test, pred),
            "Test R2": r2_score(y_test, pred),
            "Directional acc.": directional_accuracy(y_test, pred),
            "Strategy return": (1 + strat).prod() - 1,
            "Sharpe": sharpe(strat),
        })
    results = pd.DataFrame(rows).set_index("model")
    bh = (1 + y_test).prod() - 1
    print("\n=== Test-set results (next-day return prediction) ===")
    print(results.round(4).to_string())
    print(f"\nBuy-and-hold return over test period: {bh:.2%}   (Sharpe {sharpe(y_test):.2f})")
    print("Share of 'up' days in test set (always-up baseline accuracy): "
          f"{(y_test > 0).mean():.3f}")
    results.to_csv(os.path.join(args.out, "metrics.csv"))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(close.index, close.values, lw=1)
    ax.axvline(X_test.index[0], color="red", ls="--", label="train | test split")
    ax.set_title(f"{args.ticker} closing price"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "01_price_split.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot((1 + y_test).cumprod(), label="Buy & hold", color="black", lw=2)
    for name, pred in preds.items():
        ax.plot((1 + backtest(pred, y_test, args.cost)).cumprod(), label=name, lw=1)
    ax.set_title(f"Backtest on test period (cost = {args.cost:.2%} per trade)")
    ax.set_ylabel("Growth of 1 unit"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "02_equity_curves.png"), dpi=130); plt.close(fig)
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.plot.barh(ax=ax); ax.set_title("Random Forest feature importance")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "03_feature_importance.png"), dpi=130); plt.close(fig)
    best = results["Test RMSE"].idxmin()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, preds[best], s=6, alpha=0.5)
    ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("Actual next-day return"); ax.set_ylabel("Predicted"); ax.set_title(f"{best}")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "04_pred_vs_actual.png"), dpi=130); plt.close(fig)
    print(f"\nSaved metrics and figures to {args.out}/")


if __name__ == "__main__":
    main()
