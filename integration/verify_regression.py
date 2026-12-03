"""Reproduce frozen-model predictions on the already evaluated FMA Test split.

This is a regression-artifact parity check, not training, model selection, or a
new independent performance estimate. No 30-song evaluation inputs are used.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import predict as p


def read_csv(archive, member, expected):
    with ZipFile(archive) as z:
        raw = z.read(member)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Original input hash mismatch: {member}")
    return pd.read_csv(io.BytesIO(raw))


def verify(eda_zip, model_zip, model_dir):
    d = read_csv(eda_zip, "EDA_Analysis/input/modeling_dataset_15.csv", "8fdebc2bfd2d596789cf43b89b671e17d498fcabb7a3a51d80d69a567c5cd6d3")
    splits = read_csv(eda_zip, "EDA_Analysis/input/splits.csv", "bc260fe4c207e47bb89848a3dc2905c7d16dd977e33b809f363caaa4d21744c3")
    stored = read_csv(model_zip, "Repo_02_modeling_regression/local_only/test_predictions.csv", "e47771b3fadd35a06f78c743c3b9a5220f636751f201de56af314523297564ff")
    ids = set(splits.loc[splits["split"] == "test", "track_id"])
    if len(stored) != 783 or len(ids) != 783 or set(stored["track_id"]) != ids:
        raise ValueError("Fixed FMA test IDs mismatch")
    test = stored[["track_id"]].merge(d, on="track_id", validate="one_to_one")
    if not np.array_equal(test["track_id"], stored["track_id"]) or not np.allclose(test["danceability"], stored["danceability"], atol=1e-12, rtol=0):
        raise ValueError("Stored Test order/target mismatch")
    for flag, source in p.FLAGS.items():
        test[flag] = test[source].isna().astype(int)
    models = p.load_models(model_dir)
    results = {}
    for name, model in models.items():
        actual = model.predict(test[p.FEATURES])
        previous = stored[f"pred_{name}"].to_numpy()
        error = float(np.max(np.abs(actual - previous)))
        disagreement = int(np.count_nonzero((actual > 0.50) != (previous > 0.50)))
        if error > 1e-6 or disagreement:
            raise ValueError(f"Frozen prediction parity failed: {name}")
        results[name] = {"max_absolute_prediction_difference": error, "threshold_decision_disagreements": disagreement}
    return {"rows": len(test), "models": results, "tolerance": 1e-6, "check": "saved_FMA_test_prediction_parity", "retrained": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--eda-zip", required=True, type=Path)
    cli.add_argument("--model-zip", required=True, type=Path)
    cli.add_argument("--model-dir", type=Path, default=p.DEFAULT_MODEL_DIR)
    args = cli.parse_args()
    print(json.dumps(verify(args.eda_zip, args.model_zip, args.model_dir), indent=2))
