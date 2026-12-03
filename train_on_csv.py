"""Train the Verity Signals models on a CSV of daily prices and save them to trained/.

    python train_on_csv.py stock_market_data_large.csv

Four models are trained (Logistic and Random Forest, each with and without the CSV's own
RSI, MACD and Sentiment columns). The label is the project's definition: does the next
day's close rise? Each model is saved as trained/<tag>.joblib plus trained/<tag>.json
(feature list, abstention margin, held-out test metrics and the test-period equity curves).
"""
import json
import os
import sys

import joblib
import pandas as pd

import calibrated_signals as cs
import pretrained as pt
from stock_prediction import make_features as make_features_orig

COST = 0.001


def csv_make_features(csv_df):
    def mf(d):
        X = pt.feature_frame(csv_df.loc[d.index], extra=True)
        y = d["Close"].pct_change().shift(-1).rename("target")
        data = pd.concat([X, y], axis=1).dropna()
        return data.drop(columns="target"), data["target"]
    return mf


def train_one(csv_df, name, use_extra):
    ohlcv = csv_df[pt.OHLCV]
    cs.make_features = csv_make_features(csv_df) if use_extra else make_features_orig
    res = cs.fit_and_score(ohlcv, name, "sigmoid", COST, refit_for_live=True)
    cols = list(cs.make_features(ohlcv)[0].columns)
    m, s = res["metrics_cal"], res["selective"]
    tag = ("with_csv_cols_" if use_extra else "price_only_") + name.replace(" ", "_").lower()
    meta = {
        "tag": tag,
        "label": f"{name}, " + ("price features + CSV RSI/MACD/Sentiment" if use_extra else "price features only"),
        "model": name,
        "uses_csv_columns": use_extra,
        "feature_names": cols,
        "margin": res["margin"],
        "trained_on": {"rows": int(len(ohlcv)), "start": str(ohlcv.index.min().date()),
                       "end": str(ohlcv.index.max().date()), "note": "synthetic data; longest run with Close >= 10"},
        "test_period": {"start": str(res["split_dates"][0].date()), "days": int(len(res["y_test"]))},
        "cost_per_trade": COST,
        "metrics": {
            "brier": m["Brier"], "brier_base_rate": res["brier_prior"], "auc": m["AUC"],
            "ece_raw": res["metrics_raw"]["ECE"], "ece_cal": m["ECE"], "accuracy": m["Accuracy"],
            "coverage": s["coverage"], "acc_when_spoke": None if s["n"] == 0 else s["accuracy"],
            "p_value": None if s["n"] == 0 else float(s["p_value"]),
            "net_return": float((1 + res["strategy"]).prod() - 1),
            "buy_and_hold": float((1 + res["buyhold"]).prod() - 1),
            "sharpe": cs.sharpe(res["strategy"]),
        },
        "has_edge": cs.has_edge(res),
        "curves": {
            "dates": [str(d.date()) for d in res["strategy"].index],
            "buy_and_hold": [round(float(v), 5) for v in (1 + res["buyhold"]).cumprod()],
            "model_plus_abstention": [round(float(v), 5) for v in (1 + res["strategy"]).cumprod()],
        },
    }
    return tag, res["live_model"], meta


if __name__ == "__main__":
    csv_df = pt.longest_clean_run(pt.read_csv(sys.argv[1]))
    print(f"Training on {len(csv_df)} rows, {csv_df.index.min().date()} to {csv_df.index.max().date()}")
    os.makedirs(pt.TRAINED_DIR, exist_ok=True)
    rows = []
    for use_extra in (False, True):
        for name in cs.base_models():
            tag, model, meta = train_one(csv_df, name, use_extra)
            joblib.dump(model, os.path.join(pt.TRAINED_DIR, tag + ".joblib"))
            with open(os.path.join(pt.TRAINED_DIR, tag + ".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f)
            rows.append({"tag": tag, "margin": meta["margin"], "has_edge": meta["has_edge"], **meta["metrics"]})
            print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta["metrics"].items()})
    pd.DataFrame(rows).to_csv("csv_training_results.csv", index=False)
