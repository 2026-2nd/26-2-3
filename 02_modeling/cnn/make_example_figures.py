"""Recreate the two reviewed CC0 EDA Train illustrations from local audio.

No labels are inferred. Source and decoded PCM hashes must match the published
example provenance. Audio and model tensors are not copied into the figures.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spectrograms import compute_log_mel, decode_audio, preprocessing_hash, sha256_file


def make_figures(audio_dir, config_path, provenance_path, output_dir):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    spec = config["spectrogram"]
    if preprocessing_hash(config) != provenance["preprocessing_sha256"]:
        raise ValueError("The transform differs from the reviewed example figures")
    prepared = []
    for item in provenance["examples"]:
        if item["license"] != "CC0 1.0 Universal" or item["split"] != "train":
            raise ValueError("Only the reviewed CC0 Train examples are supported")
        path = Path(audio_dir) / f"{item['track_id']:06d}.mp3"
        if sha256_file(path) != item["source_sha256"]:
            raise ValueError("Example source hash differs from the reviewed source")
        y, metadata = decode_audio(path, "fma_clip", config)
        if metadata["pcm_sha256"] != item["expected_pcm_sha256"]:
            raise ValueError("Example decoded PCM differs from the original EDA input")
        prepared.append((item, y, compute_log_mel(y, config)))
    if len(prepared) != 2:
        raise ValueError("This figure layout requires exactly two reviewed examples")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError("Choose a new output directory")
    destination.mkdir(parents=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.8), constrained_layout=True)
    lower = min(float(row[2].min()) for row in prepared)
    upper = max(float(row[2].max()) for row in prepared)
    for ax, (item, y, tensor) in zip(axes, prepared):
        image = librosa.display.specshow(tensor, sr=spec["sample_rate"], hop_length=spec["hop_length"],
            n_fft=spec["n_fft"], x_axis="time", y_axis="mel", htk=False, fmin=0,
            fmax=spec["fmax"], vmin=lower, vmax=upper, cmap="magma", ax=ax)
        ax.set(title=f"FMA {item['track_id']}  |  EDA Train  |  CC0", xlabel="Time (seconds)", ylabel="Frequency (Hz, mel scale)")
        ax.set_xlim(0, 30)
    fig.colorbar(image, ax=axes, label="Log-mel power (dB, reference = 1)", shrink=.85)
    fig.suptitle("Actual audio → CNN input\n128 mel bands × 1,288 time frames · no O/X labels assigned", fontsize=16, fontweight="bold")
    fig.savefig(destination / "fma_train_logmel_examples.png", dpi=160)
    plt.close(fig)

    item, y, tensor = prepared[0]
    transform = librosa.stft(y, n_fft=spec["n_fft"], hop_length=spec["hop_length"],
                            win_length=spec["n_fft"], window="hann", center=False)
    stft_db = librosa.power_to_db(np.abs(transform)**2, ref=1.0, amin=1e-10, top_db=80)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    step = 100
    axes[0].plot(np.arange(0, len(y), step)/spec["sample_rate"], y[::step], color="#2a6b9b", linewidth=.6)
    axes[0].set(title="1. Decode audio: mono, 22,050 Hz, 30 seconds", ylabel="Amplitude", xlabel="Time (seconds)")
    axes[0].set_xlim(0,30); axes[0].grid(alpha=.15)
    image = librosa.display.specshow(stft_db, sr=spec["sample_rate"], hop_length=spec["hop_length"],
        n_fft=spec["n_fft"], x_axis="time", y_axis="linear", cmap="magma", ax=axes[1])
    axes[1].set(title="2. STFT power: Hann window 2,048 · hop 512 · center = False", xlabel="Time (seconds)", ylabel="Frequency (Hz)")
    fig.colorbar(image, ax=axes[1], label="Power (dB, ref = 1)")
    image = librosa.display.specshow(tensor, sr=spec["sample_rate"], hop_length=spec["hop_length"],
        n_fft=spec["n_fft"], x_axis="time", y_axis="mel", htk=False, fmin=0, fmax=spec["fmax"], cmap="magma", ax=axes[2])
    axes[2].set(title="3. Slaney mel filterbank (128 bands) + log power → float32 tensor", xlabel="Time (seconds)", ylabel="Frequency (Hz, mel scale)")
    fig.colorbar(image, ax=axes[2], label="Power (dB, ref = 1)")
    fig.suptitle(f"Spectrogram extraction · FMA {item['track_id']} (EDA Train, CC0)\nModel receives 1 × 128 × 1,288 values; plot labels and colors are for display", fontsize=15, fontweight="bold")
    fig.savefig(destination / "audio_to_logmel_pipeline.png", dpi=150)
    plt.close(fig)
    record = {"status": "completed", "purpose": "actual EDA Train extraction illustrations",
              "preprocessing_sha256": preprocessing_hash(config),
              "no_difficulty_labels_assigned": True,
              "source_and_eda_pcm_matches": len(prepared),
              "figures": {p.name: sha256_file(p) for p in sorted(destination.glob("*.png"))}}
    (destination / "figure_validation.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--provenance", type=Path, default=Path(__file__).with_name("docs")/"example_sources.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make_figures(args.audio_dir, args.config, args.provenance, args.output_dir), indent=2))
