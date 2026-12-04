"""Validation, train-only normalisation and track-level metrics for the CNN."""

import csv
import hashlib
import json
import math
import os
import platform
import random
import re
from pathlib import Path

import numpy as np


REQUIRED_INDEX_COLUMNS = {
    "track_id", "artist_id", "split", "beginner_binary", "decision_status",
    "spectrogram_path", "spectrogram_sha256", "preprocessing_sha256",
    "source_sha256", "pcm_sha256", "rule_version", "label_version", "reference_sha256",
}
HASH_FIELDS = ("spectrogram_sha256", "preprocessing_sha256", "source_sha256", "pcm_sha256")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def normalise_id(value):
    value = str(value).strip()
    if not value:
        raise ValueError("Empty track/artist ID")
    return str(int(value)) if value.isdecimal() else value


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("spectrogram"), dict):
        raise ValueError("config needs a spectrogram object")
    spec = config["spectrogram"]
    for key in ("sample_rate", "n_fft", "hop_length", "n_mels"):
        value = spec.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid spectrogram setting: {key}")
    seconds = spec.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid spectrogram seconds")
    if spec.get("center") is not False:
        raise ValueError("This version requires center=False")
    expected_shape(config)
    training = dict(config.get("training", {}))
    defaults = {"seed": 42, "epochs": 30, "batch_size": 16, "learning_rate": 0.001,
                "patience": 5, "threshold": 0.5, "num_threads": 2}
    for key, value in defaults.items():
        training.setdefault(key, value)
    for key in ("epochs", "batch_size", "patience", "num_threads"):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f"Invalid training setting: {key}")
    if type(training["seed"]) is not int or training["seed"] != 42:
        raise ValueError("The shared experiment fixes seed=42")
    lr = training["learning_rate"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if training["threshold"] != 0.5:
        raise ValueError("This baseline fixes the binary threshold at 0.5")
    config["training"] = training
    return config


def expected_shape(config):
    spec = config["spectrogram"]
    samples = round(spec["sample_rate"] * spec["seconds"])
    frames = 1 + (samples - spec["n_fft"]) // spec["hop_length"]
    shape = (spec["n_mels"], frames)
    if min(shape) < 16:
        raise ValueError("Spectrogram is too small for three pooling blocks")
    return shape


def read_index(path, expected_preprocessing=None):
    """Read metadata only. This function never opens a spectrogram array."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Index header is empty or has duplicate columns")
        missing = REQUIRED_INDEX_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError("Index columns missing: " + ", ".join(sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("Index has no rows")
    seen = set()
    artist_splits = {}
    hash_splits = {key: {} for key in ("source_sha256", "pcm_sha256")}
    for line, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row {line}")
        row["track_id"] = normalise_id(row["track_id"])
        if row["track_id"] in seen:
            raise ValueError(f"Duplicate track_id: {row['track_id']}")
        seen.add(row["track_id"])
        split = row["split"]
        if split not in {"train", "validation", "test", "external"}:
            raise ValueError(f"Unknown split in row {line}: {split}")
        if split != "external":
            row["artist_id"] = normalise_id(row["artist_id"])
            if row["decision_status"] != "labeled" or row["beginner_binary"] not in {"0", "1"}:
                raise ValueError(f"Non-labelled row cannot enter training index: {row['track_id']}")
            for field in ("rule_version", "label_version", "reference_sha256"):
                if not row[field].strip():
                    raise ValueError(f"Missing {field} for {row['track_id']}")
            if not re.fullmatch(r"[0-9a-f]{64}", row["reference_sha256"]):
                raise ValueError("Invalid reference_sha256")
            previous = artist_splits.setdefault(row["artist_id"], split)
            if previous != split:
                raise ValueError(f"Artist crosses fixed splits: {row['artist_id']}")
        elif row["decision_status"] != "external":
            raise ValueError("External inference rows require decision_status=external")
        for field in HASH_FIELDS:
            if not re.fullmatch(r"[0-9a-f]{64}", row[field]):
                raise ValueError(f"Invalid {field} for {row['track_id']}")
        if expected_preprocessing is not None and row["preprocessing_sha256"] != expected_preprocessing:
            raise ValueError(f"Preprocessing hash differs for {row['track_id']}")
        if not row["spectrogram_path"].strip():
            raise ValueError("Empty spectrogram_path")
        for field, mapping in hash_splits.items():
            previous = mapping.setdefault(row[field], split)
            if previous != split:
                raise ValueError(f"Duplicate audio crosses splits ({field})")
    labeled = [row for row in rows if row["split"] != "external"]
    for field in ("rule_version", "label_version", "reference_sha256"):
        if len({row[field] for row in labeled}) > 1:
            raise ValueError(f"Mixed label provenance: {field}")
    return rows


def select_training_rows(rows):
    selected = {name: [row for row in rows if row["split"] == name]
                for name in ("train", "validation")}
    for name, subset in selected.items():
        if not subset:
            raise ValueError(f"No {name} rows")
        if any(row["decision_status"] != "labeled" or row["beginner_binary"] not in {"0", "1"}
               for row in subset):
            raise ValueError("hold/not_selected rows must be excluded with a recorded reason before training")
        if {row["beginner_binary"] for row in subset} != {"0", "1"}:
            raise ValueError(f"Both classes are required in {name}")
    return selected["train"], selected["validation"]


def array_path(row, index_parent):
    path = Path(row["spectrogram_path"])
    return path if path.is_absolute() else Path(index_parent) / path


def load_array(row, index_parent, shape, verify_hash=True):
    path = array_path(row, index_parent)
    if verify_hash and sha256_file(path) != row["spectrogram_sha256"]:
        raise ValueError(f"Spectrogram hash mismatch for {row['track_id']}")
    array = np.load(path, allow_pickle=False)
    if array.dtype != np.dtype("float32") or array.shape != tuple(shape):
        raise ValueError(f"Expected float32 spectrogram {tuple(shape)} for {row['track_id']}, got {array.dtype} {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite spectrogram for {row['track_id']}")
    return array


def fit_normalisation(train_rows, index_parent, shape):
    """Per-mel population moments, fit strictly on Train rows."""
    if not train_rows or any(row["split"] != "train" for row in train_rows):
        raise ValueError("Normalisation can only be fit on nonempty Train rows")
    total = np.zeros(shape[0], dtype=np.float64)
    squared = np.zeros(shape[0], dtype=np.float64)
    count = 0
    for row in train_rows:
        values = load_array(row, index_parent, shape).astype(np.float64)
        total += values.sum(axis=1)
        squared += np.square(values).sum(axis=1)
        count += values.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(squared / count - np.square(mean), 0))
    # Constant bins should remain finite; no validation/test values are used.
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32)[:, None], std.astype(np.float32)[:, None]


def binary_metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(labels) == 0 or labels.shape != probabilities.shape:
        raise ValueError("Metrics need equal, nonempty label/probability arrays")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Invalid binary labels or probabilities")
    labels = labels.astype(np.int64)
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = np.zeros((2, 2), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    recall, precision, f1 = [], [], []
    for label in (0, 1):
        tp = int(matrix[label, label])
        actual = int(matrix[label].sum())
        predicted = int(matrix[:, label].sum())
        recall.append(tp / actual if actual else None)
        precision.append(tp / predicted if predicted else 0.0)
        denominator = actual + predicted
        f1.append(2 * tp / denominator if denominator else 0.0)
    return {
        "n": len(labels), "threshold": threshold,
        "accuracy": float(np.mean(labels == predictions)),
        "balanced_accuracy": float(sum(recall) / 2) if all(v is not None for v in recall) else None,
        "macro_f1": float(sum(f1) / 2),
        "recall_X": recall[0], "recall_O": recall[1],
        "precision_X": precision[0], "precision_O": precision[1],
        "confusion_matrix_true_rows_X_O_predicted_columns_X_O": matrix.tolist(),
    }


def seed_everything(torch, seed, num_threads):
    # Set before CUDA context/BLAS initialisation; CPU behaviour is unchanged.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def require_frozen_test_index(index_path, expected_sha256):
    """Freeze Test labels and all metadata, not only IDs and audio hashes."""
    if sha256_file(index_path) != expected_sha256:
        raise ValueError("Test index changed after training; use the exact original index.csv")


def environment(torch):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "torch": str(torch.__version__)}


def code_hashes():
    here = Path(__file__).resolve().parent
    return {name: sha256_file(here / name)
            for name in ("model.py", "training_utils.py", "train.py", "predict.py")}


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def reserve_output_dir(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output directory already exists: {path}; use a new run name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    return path
