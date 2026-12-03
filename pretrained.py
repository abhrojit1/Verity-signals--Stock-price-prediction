"""Load and use the models trained by train_on_csv.py.

Each trained model lives in trained/<tag>.joblib with a trained/<tag>.json file
holding its feature list, abstention margin and the metrics measured on the
held-out test period of the training data.
"""
import glob
import json
import os

import joblib
import pandas as pd

from calibrated_signals import decide
from stock_prediction import build_features

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINED_DIR = os.path.join(HERE, "trained")
DEFAULT_CSV = os.path.join(HERE, "stock_market_data_large.csv")
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
EXTRA = ["RSI", "MACD", "Sentiment"]


def list_models():
    """Tags of every trained model, sorted."""
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(TRAINED_DIR, "*.json")))


def load(tag):
    model = joblib.load(os.path.join(TRAINED_DIR, tag + ".joblib"))
    with open(os.path.join(TRAINED_DIR, tag + ".json"), encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def read_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer, parse_dates=["Date"]).set_index("Date").sort_index()
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    return df


def longest_clean_run(df, floor=10.0):
    """Percent returns break when Close is zero or negative (the training CSV has 2,218 such
    days). Keep the longest unbroken stretch where Close stays at or above `floor`."""
    ok = (df["Close"] >= floor) & (df["Low"] > 0)
    grp = (ok != ok.shift()).cumsum()
    sizes = df[ok].groupby(grp[ok]).size()
    return df[ok & (grp == sizes.idxmax())]


def feature_frame(df, extra):
    """Project features, plus the CSV's own RSI/MACD/Sentiment columns when `extra` is True."""
    X = build_features(df[OHLCV])
    if extra:
        absent = [c for c in EXTRA if c not in df.columns]
        if absent:
            raise ValueError(f"This model needs CSV columns {absent}. Yahoo Finance data does not have them.")
        for c in EXTRA:
            X["csv_" + c] = df[c]
    return X


def predict_latest(model, meta, df):
    """P(up next session), the date it is as of, and the LONG/DOWN/ABSTAIN decision."""
    X = feature_frame(df, meta["uses_csv_columns"])[meta["feature_names"]].dropna().iloc[[-1]]
    p = float(model.predict_proba(X)[:, 1][0])
    return p, X.index[0], str(decide([p], meta["margin"])[0])
