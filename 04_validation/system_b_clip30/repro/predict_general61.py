import csv
import sys
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
BASE = ROOT / "02_modeling/cnn/local_only/clip30"
INDEX = BASE / "general61_spectrogram_run/index.csv"
CNN = BASE / "general61_cnn_prediction_v1/predictions.csv"
TRAIN = BASE / "gru_mlp_experiment_v1"
SOURCE = ROOT.parent / "team3_gru_mlp_experiment_20261203/run_experiment.py"
OUT = BASE / "general61_three_model_comparison_v1"

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

for path in [INDEX, CNN, SOURCE, TRAIN / "gru/best.pt", TRAIN / "mlp/best.pt"]:
    if not path.is_file():
        raise SystemExit(f"필수 파일 없음: {path}")

if OUT.exists():
    raise SystemExit(f"기존 결과 보존을 위해 중단: {OUT}\n새 실행명으로 변경하세요.")

rows = read_csv(INDEX)
cnn_rows = read_csv(CNN)

assert len(rows) == len(cnn_rows) == 61
assert all(r["split"] == "external" for r in rows)

by_id = {r["track_id"]: r for r in cnn_rows}
assert len(by_id) == 61
assert {r["track_id"] for r in rows} == set(by_id)

for row in rows:
    c = by_id[row["track_id"]]
    assert c["source_sha256"] == row["source_sha256"]
    assert c["pcm_sha256"] == row["pcm_sha256"]

spec = importlib.util.spec_from_file_location("team3_extra_models", SOURCE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

torch.set_num_threads(2)

models = {}

for name, cls in [
    ("gru", module.GRUBaseline),
    ("mlp", module.MLPBaseline),
]:
    path = TRAIN / name / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    assert checkpoint["threshold"] == 0.5
    assert str(checkpoint["model"]).lower().find(name) >= 0, (
        name, checkpoint["model"]
    )

    mean = np.asarray(checkpoint["train_only_normalisation_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["train_only_normalisation_std"], dtype=np.float32)

    assert mean.shape == std.shape == (128, 1)
    assert np.isfinite(mean).all()
    assert np.isfinite(std).all() and (std > 0).all()

    model = cls()
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval()

    models[name] = {
        "model": model,
        "mean": mean,
        "std": std,
        "sha256": sha256(path),
    }
    print(f"PASS: {name.upper()} 동결 가중치 로딩")

results = []

with torch.inference_mode():
    for i, row in enumerate(rows, 1):
        track_id = row["track_id"]
        arr_path = Path(row["spectrogram_path"])

        if not arr_path.is_absolute():
            arr_path = INDEX.parent / arr_path

        assert sha256(arr_path) == row["spectrogram_sha256"]
        arr = np.load(arr_path, allow_pickle=False)

        assert arr.dtype == np.float32
        assert arr.shape == (128, 1288)
        assert np.isfinite(arr).all()

        rec = {
            "track_id": track_id,
            "source_sha256": row["source_sha256"],
            "pcm_sha256": row["pcm_sha256"],
        }

        p_cnn = float(by_id[track_id]["p_beginner"])
        assert 0 <= p_cnn <= 1
        rec["cnn_p_O"] = p_cnn
        rec["cnn_label"] = "O" if p_cnn >= 0.5 else "X"

        for name, cfg in models.items():
            normalized = (arr - cfg["mean"]) / cfg["std"]
            x = torch.from_numpy(
                np.ascontiguousarray(normalized[None], dtype=np.float32)
            )
            logits = cfg["model"](x)
            probability = float(torch.sigmoid(logits).reshape(-1)[0].item())

            assert np.isfinite(probability) and 0 <= probability <= 1

            rec[f"{name}_p_O"] = probability
            rec[f"{name}_label"] = "O" if probability >= 0.5 else "X"

        rec["all_agree"] = len({
            rec["cnn_label"], rec["gru_label"], rec["mlp_label"]
        }) == 1

        results.append(rec)
        print(
            f"{i:02d}/61 "
            f"CNN={rec['cnn_label']}({p_cnn:.3f}) "
            f"GRU={rec['gru_label']}({rec['gru_p_O']:.3f}) "
            f"MLP={rec['mlp_label']}({rec['mlp_p_O']:.3f})"
        )

OUT.mkdir(parents=True)
columns = list(results[0])

with (OUT / "predictions_61.csv").open(
    "x", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(results)

counts = {}
for name in ["cnn", "gru", "mlp"]:
    o = sum(r[f"{name}_label"] == "O" for r in results)
    counts[name] = {"O": o, "X": 61 - o}

agree = sum(r["all_agree"] for r in results)

with (OUT / "summary.txt").open("x", encoding="utf-8") as f:
    f.write("Frozen CNN/GRU/MLP — 61-song unlabeled evaluation\n")
    f.write("Threshold: 0.5, O=1, X=0\n")
    f.write("No training, tuning, or ground-truth accuracy\n")
    f.write(f"Three-model agreement: {agree}/61\n")
    for name, values in counts.items():
        f.write(f"{name.upper()}: O={values['O']}, X={values['X']}\n")
    for name, cfg in models.items():
        f.write(f"{name.upper()} checkpoint SHA256: {cfg['sha256']}\n")

# Song-by-song visualization; anonymous IDs only.
fig, ax = plt.subplots(figsize=(11, 17))
y = np.arange(61)

for name, offset, color, marker in [
    ("cnn", -0.20, "#3478c0", "o"),
    ("gru", 0.00, "#db853a", "D"),
    ("mlp", 0.20, "#309c79", "s"),
]:
    values = [r[f"{name}_p_O"] for r in results]
    ax.scatter(values, y + offset, s=27, color=color, marker=marker, label=name.upper())

ax.axvline(0.5, color="#222222", ls="--", lw=1.2)
ax.set_yticks(y, [f"V{i:02d}" for i in range(1, 62)])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Predicted P(O) — threshold 0.5")
ax.set_title("61 songs | Frozen CNN vs GRU vs MLP\nNo human difficulty ground truth")
ax.grid(axis="x", alpha=0.2)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "three_model_61_probabilities.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
names = ["CNN", "GRU", "MLP"]
ovals = [counts[n.lower()]["O"] for n in names]
xvals = [counts[n.lower()]["X"] for n in names]
ax.barh(names, ovals, label="O", color="#3478c0")
ax.barh(names, xvals, left=ovals, label="X", color="#a4a4a4")

for i, (o, x) in enumerate(zip(ovals, xvals)):
    if o:
        ax.text(o / 2, i, str(o), ha="center", va="center", color="white")
    if x:
        ax.text(o + x / 2, i, str(x), ha="center", va="center")

ax.set_xlim(0, 61)
ax.set_xlabel("Number of songs")
ax.set_title("61 songs | Predicted O / X counts")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "three_model_61_counts.png", dpi=180)
plt.close(fig)

print("\nEXPERIMENT COMPLETE")
print("Three-model agreement:", agree, "/61")
for name, values in counts.items():
    print(name.upper(), values)
print("Results:", OUT)
