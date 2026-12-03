"""Fit the CNN on existing Train labels; choose epochs on Validation only."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import ARCHITECTURE_ID, BeginnerCNN
from training_utils import (binary_metrics, canonical_hash, code_hashes, environment,
                            expected_shape, fit_normalisation, load_array, load_config,
                            read_index, reserve_output_dir, seed_everything,
                            select_training_rows, sha256_file, write_json)


class TrackDataset(Dataset):
    def __init__(self, rows, index_parent, shape, mean, std):
        self.rows, self.index_parent, self.shape = rows, index_parent, shape
        self.mean, self.std = mean, std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        values = load_array(row, self.index_parent, self.shape, verify_hash=False)
        values = (values - self.mean) / self.std
        label = float(row["beginner_binary"])
        return torch.from_numpy(values[None].astype(np.float32)), torch.tensor(label, dtype=torch.float32)


def evaluate(model, loader, criterion, device, threshold):
    model.eval()
    total_loss = 0.0
    labels, probabilities = [], []
    with torch.no_grad():
        for features, truth in loader:
            features, truth = features.to(device), truth.to(device)
            logits = model(features)
            loss = criterion(logits, truth)
            total_loss += loss.item() * len(truth)
            labels.extend(truth.cpu().numpy().tolist())
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    result = binary_metrics(labels, probabilities, threshold)
    result["weighted_bce_loss"] = total_loss / len(labels)
    return result


def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set(title="Weighted BCE loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], color="#3366cc")
    axes[1].set(title="Validation macro F1", xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def train(index_path, config_path, output_dir, device="cpu"):
    index_path, config_path = Path(index_path), Path(config_path)
    config = load_config(config_path)
    settings = config["training"]
    shape = expected_shape(config)
    preprocessing_sha = canonical_hash(config["spectrogram"])
    rows = read_index(index_path, preprocessing_sha)
    train_rows, validation_rows = select_training_rows(rows)
    # Never load Test/External arrays here, including during preflight or normalisation.
    mean, std = fit_normalisation(train_rows, index_path.parent, shape)
    for row in validation_rows:
        load_array(row, index_path.parent, shape)
    seed_everything(torch, settings["seed"], settings["num_threads"])
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    torch_device = torch.device(device)
    model = BeginnerCNN().to(torch_device)
    positives = sum(int(row["beginner_binary"]) for row in train_rows)
    positive_weight = (len(train_rows) - positives) / positives
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=torch_device))
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    generator = torch.Generator().manual_seed(settings["seed"])
    train_loader = DataLoader(TrackDataset(train_rows, index_path.parent, shape, mean, std),
                              batch_size=settings["batch_size"], shuffle=True, generator=generator,
                              num_workers=0)
    validation_loader = DataLoader(TrackDataset(validation_rows, index_path.parent, shape, mean, std),
                                   batch_size=settings["batch_size"], shuffle=False, num_workers=0)
    destination = reserve_output_dir(output_dir)
    history, best = [], None
    stale_epochs = 0
    started = datetime.now(timezone.utc).isoformat()
    exposure = {split: [{key: row[key] for key in ("track_id", "artist_id", "source_sha256", "pcm_sha256")}
                        for row in rows if row["split"] == split]
                for split in ("train", "validation", "test")}
    label_provenance = {key: train_rows[0][key] for key in ("rule_version", "label_version", "reference_sha256")}
    try:
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            training_loss = 0.0
            for features, truth in train_loader:
                features, truth = features.to(torch_device), truth.to(torch_device)
                optimiser.zero_grad(set_to_none=True)
                logits = model(features)
                loss = criterion(logits, truth)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                optimiser.step()
                training_loss += loss.item() * len(truth)
            validation = evaluate(model, validation_loader, criterion, torch_device, settings["threshold"])
            row = {"epoch": epoch, "train_loss": training_loss / len(train_rows),
                   "validation_loss": validation["weighted_bce_loss"],
                   "validation_macro_f1": validation["macro_f1"],
                   "validation_balanced_accuracy": validation["balanced_accuracy"]}
            history.append(row)
            print(f"epoch={epoch} train_loss={row['train_loss']:.5f} validation_macro_f1={row['validation_macro_f1']:.5f}", flush=True)
            key = (validation["macro_f1"], -validation["weighted_bce_loss"])
            if best is None or key > best["key"]:
                best = {"key": key, "epoch": epoch, "validation": validation}
                stale_epochs = 0
                checkpoint = {
                    "format_version": "team3_cnn_v1", "model_architecture": ARCHITECTURE_ID,
                    "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    "normalisation_mean": torch.from_numpy(mean.copy()),
                    "normalisation_std": torch.from_numpy(std.copy()),
                    "config": config, "input_shape": list(shape), "preprocessing_sha256": preprocessing_sha,
                    "index_sha256": sha256_file(index_path), "label_provenance": label_provenance,
                    "exposure": exposure, "best_epoch": epoch, "selection_metric": "validation_macro_f1",
                    "threshold": settings["threshold"], "positive_weight_train_only": positive_weight,
                    "environment": environment(torch), "code_sha256": code_hashes(),
                }
                # Only the new run's own checkpoint is replaced as best epoch improves.
                torch.save(checkpoint, destination / "best.pt")
            else:
                stale_epochs += 1
            if stale_epochs >= settings["patience"]:
                break
        with (destination / "history.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        plot_history(history, destination / "learning_curve.png")
        summary = {
            "status": "completed", "task": "S-rule weak-label binary prediction",
            "human_difficulty_validated": False,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(torch_device), "environment": environment(torch), "config": config,
            "input_shape": list(shape), "index_sha256": sha256_file(index_path),
            "config_file_sha256": sha256_file(config_path), "preprocessing_sha256": preprocessing_sha,
            "code_sha256": code_hashes(), "label_provenance": label_provenance,
            "n_train": len(train_rows), "n_validation": len(validation_rows),
            "n_test_metadata_only": sum(row["split"] == "test" for row in rows),
            "class_counts_train": {"X": len(train_rows) - positives, "O": positives},
            "positive_weight_train_only": positive_weight,
            "normalisation_fit_split": "train", "model_architecture": ARCHITECTURE_ID,
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "epochs_executed": len(history), "best_epoch": best["epoch"],
            "selection": "highest validation macro F1; tie -> lowest weighted BCE loss; threshold fixed 0.5",
            "best_validation": best["validation"], "test_evaluated": False,
            "checkpoint_sha256": sha256_file(destination / "best.pt"),
            "command": sys.argv,
        }
        write_json(destination / "training_summary.json", summary)
        return summary
    except Exception as exc:
        write_json(destination / "failure.json", {"status": "failed", "error_type": type(exc).__name__,
                   "message": str(exc), "epochs_completed": len(history), "test_evaluated": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    try:
        result = train(args.index, args.config, args.output_dir, args.device)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"CNN training stopped: {exc}\n")
    print(f"Training completed; best epoch {result['best_epoch']}; Test was not evaluated.")


if __name__ == "__main__":
    main()
