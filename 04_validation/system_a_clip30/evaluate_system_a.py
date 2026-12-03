"""System A clip30 일반 음악 61곡 사전 판정 집계.

integration/predict_clip30.py 의 predictions.csv(track_id = V01~V61 비식별 ID)를 받아
곡을 식별할 수 없는 집계표와 그래프만 만든다. 모델·기준은 다시 맞추지 않는다.
정답 라벨이 없으므로 정확도는 계산하지 않는다.

출력
  04_validation/system_a_clip30/results/   general61_summary.json, general61_per_track.csv
  04_validation/system_a_clip30/figures/   01_general_songs.png, 02_general_tempo_vs_s.png

실행 (저장소 루트에서)
  python integration/predict_clip30.py --manifest integration/local_only/eval_v61/manifest.csv \
      --audio-scope full --output-dir integration/local_only/eval_v61/run_full
  python 04_validation/system_a_clip30/evaluate_system_a.py \
      --predictions integration/local_only/eval_v61/run_full/predictions.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
BOUNDARY = 39.89769820971866          # clip30 고정 초급 경계 (재조정 없음)
INK, INK2, LIGHT = "#191919", "#666666", "#c2c2c2"
C_RF, C_XGB, C_O, C_X = "#257de0", "#f47230", "#257de0", "#9c9c9c"
KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans KR", "Noto Sans CJK KR"]


def setup_font(font_path):
    family = None
    if font_path and Path(font_path).exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        family = next((f for f in KOREAN_FONTS if f in installed), None)
    plt.rcParams.update({
        **({"font.family": family} if family else {}),
        "axes.unicode_minus": False, "figure.dpi": 150, "savefig.dpi": 200,
        "axes.edgecolor": LIGHT, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 12, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e7e7e7",
    })


OCTAVE_LOW, OCTAVE_HIGH = 70.0, 155.0   # 이 범위 밖 검출 템포는 배/반 오검출 의심으로 표시만 한다


def general_summary(d: pd.DataFrame) -> dict:
    lab = d[d.decision_status == "labeled"]
    sus = lab[(lab.s_tempo_bpm < OCTAVE_LOW) | (lab.s_tempo_bpm > OCTAVE_HIGH)]
    out = {"system_id": str(d.system_id.iloc[0]), "n_total": int(len(d)),
           "not_selected": int((d.decision_status == "not_selected").sum()),
           "hold": int((d.decision_status == "hold").sum()),
           "n_labeled": int(len(lab)), "coverage_labeled": round(len(lab) / len(d), 4),
           "O": int((lab.binary_beginner == "O").sum()), "X": int((lab.binary_beginner == "X").sum()),
           "same_pcm_labeled": int(lab.s_same_pcm.astype(str).str.lower().eq("true").sum()),
           "median_S_labeled": round(float(lab.difficulty_score.median()), 2),
           "median_tempo_bpm_labeled": round(float(lab.s_tempo_bpm.median()), 1),
           "tempo_octave_suspect": {"rule": f"검출 템포 < {OCTAVE_LOW:.0f} 또는 > {OCTAVE_HIGH:.0f} BPM",
                                    "n": int(len(sus)), "O": int((sus.binary_beginner == "O").sum()),
                                    "X": int((sus.binary_beginner == "X").sum()),
                                    "track_ids": sorted(sus.track_id.tolist())},
           }
    out["note"] = "정답 없는 사전 판정. 미선별은 X가 아니다. 템포 오검출 의심은 표시만 하고 판정을 바꾸지 않았다."
    return out


def general_table(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["track_id", "pred_RandomForest", "pred_XGBoost", "decision_status", "binary_beginner",
            "difficulty_score", "s_tempo_bpm", "tempo_percentile", "pulse_clarity_percentile", "deficit_percentile"]
    t = d[cols].copy()
    t["tempo_octave_suspect"] = (t.decision_status == "labeled") & (
        (t.s_tempo_bpm < OCTAVE_LOW) | (t.s_tempo_bpm > OCTAVE_HIGH))
    return t.sort_values("track_id").round(4)


def suptitle(fig, t):
    fig.suptitle(t, x=0.01, ha="left", fontsize=13, color=INK)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_general(g):
    lab = g[g.decision_status == "labeled"]
    order = pd.concat([lab[lab.binary_beginner == "O"].sort_values("difficulty_score"),
                       lab[lab.binary_beginner == "X"].sort_values("difficulty_score"),
                       g[g.decision_status != "labeled"].sort_values("pred_XGBoost", ascending=False)])
    n = len(order); y = np.arange(n); h = 0.24 * n + 1.8
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, h), sharey=True, gridspec_kw={"width_ratios": [1, 1.3]})
    a1.scatter(order.pred_RandomForest, y, color=C_RF, s=20, label="RandomForest", zorder=3)
    a1.scatter(order.pred_XGBoost, y, color=C_XGB, s=20, marker="D", label="XGBoost", zorder=3)
    a1.axvline(0.5, color=INK, ls="--", lw=1); a1.set_xlim(0.33, 0.82)
    a1.set_yticks(y, order.track_id); a1.set_ylim(n - 0.4, -0.6)
    a1.set_title("1차 (두 예측 모두 > 0.50)", loc="left"); a1.grid(axis="x"); a1.set_axisbelow(True)
    a1.legend(frameon=False, loc="lower right")
    for yi, r in zip(y, order.itertuples()):
        if r.decision_status == "labeled":
            sus = r.s_tempo_bpm < OCTAVE_LOW or r.s_tempo_bpm > OCTAVE_HIGH
            a2.barh(yi, r.difficulty_score, color=C_O if r.binary_beginner == "O" else C_X, height=0.7)
            a2.text(r.difficulty_score + 1, yi, f"{r.difficulty_score:.1f} 초급 {r.binary_beginner} · {r.s_tempo_bpm:.0f} BPM"
                    + (" ⚠" if sus else ""), va="center", fontsize=8, color=INK)
        else:
            a2.text(1, yi, "1차 미선별" if r.decision_status == "not_selected" else "보류", va="center", fontsize=8, color=INK2)
    a2.axvline(BOUNDARY, color=INK, ls="--", lw=1); a2.set_xlim(0, 105)
    a2.set_title("2차 S (≤ 39.90이면 초급 O)  ⚠ 템포 배/반 오검출 의심", loc="left"); a2.grid(axis="x"); a2.set_axisbelow(True)
    nO, nX = (lab.binary_beginner == "O").sum(), (lab.binary_beginner == "X").sum()
    suptitle(fig, f"일반 음악 {n}곡 사전 판정 (정답 없음) — 초급 O {nO} · X {nX} · 1차 미선별 {n - len(lab)}")
    fig.tight_layout(); fig.subplots_adjust(top=1 - 0.9 / h)
    fig.savefig(FIG / "01_general_songs.png", bbox_inches="tight"); plt.close(fig)
    print("saved 01_general_songs.png")


def fig_general_components(g):
    lab = g[g.decision_status == "labeled"].copy()
    lab["sus"] = (lab.s_tempo_bpm < OCTAVE_LOW) | (lab.s_tempo_bpm > OCTAVE_HIGH)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for sus, mk, nm in [(False, "o", "템포 정상 범위"), (True, "X", "템포 배/반 오검출 의심")]:
        t = lab[lab.sus == sus]
        ax.scatter(t.s_tempo_bpm, t.difficulty_score, c=[C_O if b == "O" else C_X for b in t.binary_beginner],
                   marker=mk, s=60 if sus else 45, edgecolors="white", linewidths=1, label=nm, zorder=3)
    ax.axhline(BOUNDARY, color=INK, ls="--", lw=1)
    ax.text(lab.s_tempo_bpm.max(), BOUNDARY - 1.5, "초급 경계 39.90", ha="right", va="top", fontsize=8.5, color=INK)
    for v in (OCTAVE_LOW, OCTAVE_HIGH):
        ax.axvline(v, color=LIGHT, lw=1)
    ax.set_xlabel("검출 템포 (BPM)"); ax.set_ylabel("S"); ax.grid(True); ax.set_axisbelow(True)
    leg = ax.legend(frameon=False, loc="upper left")
    for hdl in leg.legend_handles:
        hdl.set_color(INK2)
    suptitle(fig, "판정된 일반 곡의 템포와 S — 색: 파랑 초급 O, 회색 X")
    save(fig, "02_general_tempo_vs_s.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True, help="predict_clip30.py 출력 predictions.csv")
    ap.add_argument("--font", type=Path)
    a = ap.parse_args()
    setup_font(a.font)
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    g = pd.read_csv(a.predictions, dtype={"track_id": str})
    gs = general_summary(g)
    (RES / "general61_summary.json").write_text(json.dumps(gs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    general_table(g).to_csv(RES / "general61_per_track.csv", index=False)
    fig_general(g); fig_general_components(g)
    print(json.dumps({k: gs[k] for k in ("n_total", "n_labeled", "O", "X", "not_selected")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
