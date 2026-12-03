"""Run a frozen checkpoint on Test or External tracks, without tuning it."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from model import ARCHITECTURE_ID, BeginnerCNN
from training_utils import (binary_metrics, canonical_hash, code_hashes, environment,
                            expected_shape, load_array, read_index, reserve_output_dir,
                            require_frozen_test_index, seed_everything, sha256_file, write_json)


def validate_exposure(rows, checkpoint, split):
    exposed = checkpoint["exposure"]["train"] + checkpoint["exposure"]["validation"]
    for field in ("track_id", "source_sha256", "pcm_sha256"):
        values = {row[field] for row in exposed}
        if any(row[field] in values for row in rows):
            raise ValueError(f"Evaluation overlaps development data: {field}")
    artist_ids = {row["artist_id"] for row in exposed}
    if any(row["artist_id"] and row["artist_id"] in artist_ids for row in rows):
        raise ValueError("Evaluation artist overlaps Train/Validation")
    if split == "test":
        expected = {row["track_id"]: row for row in checkpoint["exposure"]["test"]}
        if {row["track_id"] for row in rows} != set(expected):
            raise ValueError("Test IDs differ from the training run's fixed index")
        for row in rows:
            if any(row[field] != expected[row["track_id"]][field]
                   for field in ("artist_id", "source_sha256", "pcm_sha256")):
                raise ValueError("Test metadata or audio differs from frozen index")


def predict(index_path, checkpoint_path, split, output_dir, device="cpu"):
    index_path, checkpoint_path = Path(index_path), Path(checkpoint_path)
    # weights_only avoids executing arbitrary pickle classes in externally supplied checkpoints.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != "team3_cnn_v1":
        raise ValueError("Unsupported checkpoint format")
    if checkpoint.get("model_architecture") != ARCHITECTURE_ID:
        raise ValueError("Checkpoint architecture differs from this implementation")
    if checkpoint.get("code_sha256", {}).get("model.py") != code_hashes()["model.py"]:
        raise ValueError("model.py changed after this checkpoint was trained")
    if split == "test":
        require_frozen_test_index(index_path, checkpoint["index_sha256"])
    config = checkpoint["config"]
    shape = expected_shape(config)
    expected_preprocessing = canonical_hash(config["spectrogram"])
    if checkpoint["preprocessing_sha256"] != expected_preprocessing or tuple(checkpoint["input_shape"]) != shape:
        raise ValueError("Checkpoint preprocessing metadata is inconsistent")
    rows = [row for row in read_index(index_path, expected_preprocessing) if row["split"] == split]
    if not rows:
        raise ValueError(f"No {split} rows")
    validate_exposure(rows, checkpoint, split)
    if split == "test":
        for row in rows:
            for field, value in checkpoint["label_provenance"].items():
                if row[field] != value:
                    raise ValueError("Test label provenance differs from training")
    mean = checkpoint["normalisation_mean"].numpy()
    std = checkpoint["normalisation_std"].numpy()
    if mean.shape != (shape[0], 1) or std.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid saved normalisation")
    for row in rows:
        load_array(row, index_path.parent, shape)
    seed_everything(torch, config["training"]["seed"], config["training"]["num_threads"])
    torch_device = torch.device(device)
    model = BeginnerCNN().to(torch_device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    model_hash = sha256_file(checkpoint_path)
    threshold = float(checkpoint["threshold"])
    if threshold != 0.5:
        raise ValueError("This baseline requires checkpoint threshold 0.5")
    destination = reserve_output_dir(output_dir)
    predictions = []
    with torch.no_grad():
        for row in rows:
            values = load_array(row, index_path.parent, shape, verify_hash=False)
            features = torch.from_numpy(((values - mean) / std)[None, None].astype(np.float32)).to(torch_device)
            probability = float(torch.sigmoid(model(features)).cpu().item())
            if not np.isfinite(probability):
                raise ValueError("Non-finite prediction")
            predictions.append({"track_id": row["track_id"], "p_beginner": probability,
                                "predicted_beginner": int(probability >= threshold),
                                "decision_status": "predicted", "model_sha256": model_hash,
                                "source_sha256": row["source_sha256"], "pcm_sha256": row["pcm_sha256"]})
    with (destination / "predictions.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    summary = {"status": "completed", "split": split, "n_predicted": len(predictions),
               "checkpoint_sha256": model_hash, "index_sha256": sha256_file(index_path),
               "preprocessing_sha256": expected_preprocessing, "threshold": threshold,
               "environment": environment(torch), "code_sha256": code_hashes(),
               "device": str(torch_device), "command": sys.argv,
               "training_or_tuning_performed": False, "human_difficulty_validated": False}
    if split == "test":
        summary["rule_label_metrics"] = binary_metrics(
            [int(row["beginner_binary"]) for row in rows],
            [row["p_beginner"] for row in predictions], threshold)
    else:
        summary["external_evaluation"] = "Compare predictions separately with frozen external cohort labels; no automatic model selection."
    write_json(destination / "prediction_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "external"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    try:
        result = predict(args.index, args.checkpoint, args.split, args.output_dir, args.device)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"CNN prediction stopped: {exc}\n")
    print(f"Predicted {result['n_predicted']} {args.split} tracks with a frozen checkpoint.")


if __name__ == "__main__":
    main()
