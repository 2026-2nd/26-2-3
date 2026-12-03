import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("cnn", "gru", "mlp")
GENRES = {
    "dance": ("Dance (K-pop)", 25),
    "hiphop_rnb": ("Hip-hop / R&B", 15),
    "ballad": ("Ballad", 21),
}

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--genre-map", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    preds = read_csv(args.predictions)
    mapping = read_csv(args.genre_map)

    assert len(preds) == len(mapping) == 61
    assert len({r["original_mp3_sha256"] for r in preds}) == 61
    assert len({r["original_mp3_sha256"] for r in mapping}) == 61

    genre_by_sha = {
        r["original_mp3_sha256"]: r["genre"]
        for r in mapping
    }
    assert set(genre_by_sha) == {
        r["original_mp3_sha256"] for r in preds
    }, "원본 MP3 해시가 정확히 일치하지 않습니다."

    assert Counter(genre_by_sha.values()) == Counter({
        genre: count for genre, (_, count) in GENRES.items()
    }), "System A 장르별 25/15/21곡 조건 불일치"

    summary = {}
    for genre, (label, count) in GENRES.items():
        selected = [
            r for r in preds
            if genre_by_sha[r["original_mp3_sha256"]] == genre
        ]
        assert len(selected) == count

        summary[genre] = {"label": label, "n": count}

        for model in MODELS:
            for r in selected:
                p = float(r[f"{model}_p_O"])
                assert np.isfinite(p) and 0 <= p <= 1
                assert r[f"{model}_label"] == (
                    "O" if p >= 0.5 else "X"
                )

            o = sum(r[f"{model}_label"] == "O" for r in selected)
            summary[genre][model] = {
                "O": o,
                "X": count - o,
                "O_ratio": o / count,
            }

    assert [
        sum(summary[g][m]["O"] for g in GENRES)
        for m in MODELS
    ] == [27, 23, 26], "기존 전체 예측 결과와 불일치"

    out = Path(args.output)
    if out.exists():
        raise SystemExit("출력 폴더가 이미 존재합니다. 덮어쓰기 중단.")
    out.mkdir(parents=True)

    (out / "genre_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    labels = [GENRES[g][0] for g in GENRES]
    y = np.arange(3)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2878cd", "#e38b37", "#309c79"]

    for j, model in enumerate(MODELS):
        values = [summary[g][model]["O_ratio"] * 100 for g in GENRES]
        ax.barh(y + (j-1)*0.23, values, height=0.2,
                color=colors[j], label=model.upper())
        for i, (g, v) in enumerate(zip(GENRES, values)):
            d = summary[g][model]
            ax.text(v + 1, i + (j-1)*0.23,
                    f'{d["O"]}/{d["O"]+d["X"]}',
                    va="center", fontsize=9)

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Predicted O ratio (%)")
    ax.set_title("System B | Genre-level O predictions (61 songs)")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "general61_genre_outcomes.png", dpi=180)
    plt.close(fig)

    print("PASS: 장르별 집계 검증 및 공개 그래프 생성")
    for genre, values in summary.items():
        print(genre, values)

if __name__ == "__main__":
    main()
