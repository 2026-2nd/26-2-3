"""remix_experiment.py 결과(05_remix/results/)로 그래프 4개 생성 → 05_remix/figures/

실행 (저장소 루트에서)
  python 05_remix/plot_remix.py
  python 05_remix/plot_remix.py --font path/to/NotoSansKR-Regular.ttf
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
INK, INK2, LIGHT = "#191919", "#666666", "#c2c2c2"
C_A, C_B = "#257de0", "#f47230"
C_RF, C_XGB = "#257de0", "#f47230"
KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans KR", "Noto Sans CJK KR"]
KICK_ORDER = ["none", "-18.0", "-12.0", "-6.0"]
KICK_LABEL = {"none": "없음", "-18.0": "−18 dB", "-12.0": "−12 dB", "-6.0": "−6 dB"}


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
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, color=INK)


def fig01_heatmap(t, boundary):
    """타악기 강조 없음(g=1.0) 단면에서 템포 × 박 보강별 S."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("RdBu_r")
    for ax, c in zip(axes, ["A", "B"]):
        s = t[(t.candidate == c) & (t.perc_gain == 1.0)]
        rates = sorted(t.tempo_rate.unique(), reverse=True)
        grid = (s.pivot_table(index="tempo_rate", columns="kick_db", values="difficulty_score", dropna=False)
                .reindex(index=rates, columns=KICK_ORDER))
        ok = (s.pivot_table(index="tempo_rate", columns="kick_db", values="stage1_pass", aggfunc="first")
              .reindex(index=rates, columns=KICK_ORDER).fillna(False))
        im = ax.imshow(grid.values, cmap=cmap, vmin=boundary - 30, vmax=boundary + 30, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v, passed = grid.values[i, j], bool(ok.values[i, j])
                if not passed:
                    txt, col = "1차\n탈락", INK2
                else:
                    txt = f"{v:.1f}\n{'O' if v <= boundary else 'X'}"
                    col = "white" if abs(v - boundary) > 18 else INK
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=col)
        ax.set_xticks(range(len(KICK_ORDER)), [KICK_LABEL[k] for k in KICK_ORDER])
        ax.set_yticks(range(grid.shape[0]), [f"{r:.2f}×" for r in grid.index])
        ax.set_xlabel("T2 박 보강 (곡 RMS 대비)")
        ax.set_ylabel("T1 템포 배율")
        ax.set_title(f"후보 {c}  ·  원곡 S = {s[(s.tempo_rate == 1) & (s.kick_db == 'none')].difficulty_score.iloc[0]:.2f}", loc="left")
        ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label(f"S (경계 {boundary:.2f}, 파랑 = 초급 쪽)")
    suptitle(fig, "변환 조합별 S — 타악기 강조 없음(g = 1.0) 단면")
    fig.savefig(FIG / "01_s_heatmap_tempo_kick.png", bbox_inches="tight")
    plt.close(fig)
    print("saved 01_s_heatmap_tempo_kick.png")


def fig02_stage1(t):
    """템포 배율별 1차 예측 (박 보강·타악기 강조 전체의 범위를 띠로)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, c in zip(axes, ["A", "B"]):
        s = t[t.candidate == c]
        for name, col in [("pred_RandomForest", C_RF), ("pred_XGBoost", C_XGB)]:
            g = s.groupby("tempo_rate")[name]
            x = g.mean().index
            ax.fill_between(x, g.min(), g.max(), color=col, alpha=0.15, lw=0)
            base = s[(s.kick_db == "none") & (s.perc_gain == 1.0)].sort_values("tempo_rate")
            ax.plot(base.tempo_rate, base[name], color=col, lw=2, marker="o", ms=4,
                    label=f"{name.replace('pred_', '')} (템포만 변경)")
        ax.axhline(0.50, color=INK, lw=1, ls="--")
        ax.text(0.801, 0.505, "1차 기준 0.50", fontsize=8.5, color=INK, va="bottom")
        ax.set_xlabel("T1 템포 배율 (1.00 = 원곡)")
        ax.invert_xaxis()
        ax.set_title(f"후보 {c}", loc="left")
        ax.grid(True); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0].set_ylabel("예측 Danceability")
    axes[0].set_ylim(0.40, 0.80)
    suptitle(fig, "느리게 할수록 1차 예측이 내려감 — 띠는 T2·T3 조합 전체의 범위")
    save(fig, "02_stage1_predictions_by_tempo.png")


def fig03_features(t):
    """템포 배율에 따른 세 특성 (템포만 변경한 변형). 템포는 기대값과 비교."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for c, col in [("A", C_A), ("B", C_B)]:
        s = t[(t.candidate == c) & (t.kick_db == "none") & (t.perc_gain == 1.0)].sort_values("tempo_rate")
        orig = s[s.tempo_rate == 1.0].iloc[0]
        axes[0].plot(s.tempo_rate, s.tempo_bpm, color=col, lw=2, marker="o", ms=4, label=f"후보 {c} 추정값")
        axes[0].plot(s.tempo_rate, orig.tempo_bpm * s.tempo_rate, color=col, lw=1, ls=":",
                     label=f"후보 {c} 기대값 (원곡 × 배율)")
        axes[1].plot(s.tempo_rate, s.pulse_clarity, color=col, lw=2, marker="o", ms=4, label=f"후보 {c}")
        axes[2].plot(s.tempo_rate, s.onbeat_support_deficit, color=col, lw=2, marker="o", ms=4, label=f"후보 {c}")
    titles = ["tempo_bpm (낮을수록 초급 쪽)", "pulse_clarity (높을수록 초급 쪽)",
              "onbeat_support_deficit (낮을수록 초급 쪽)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left")
        ax.set_xlabel("T1 템포 배율")
        ax.invert_xaxis()
        ax.grid(True); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("BPM")
    suptitle(fig, "템포만 바꿨을 때 세 특성 변화 — 후보 B는 템포 추정이 절반·두 배로 튐")
    save(fig, "03_features_by_tempo.png")


def fig04_before_after(summary, t, boundary):
    c = "A"
    sel = summary["candidates"][c]["selected"]
    s = t[t.candidate == c]
    o = s[(s.tempo_rate == 1.0) & (s.kick_db == "none") & (s.perc_gain == 1.0)].iloc[0]
    r = s[(s.tempo_rate == sel["tempo_rate"]) & (s.kick_db.astype(str) == str(sel["kick_db"]))
          & (s.perc_gain == sel["perc_gain"])].iloc[0]
    labels = ["P_tempo", "100 − P_pulse", "P_deficit", "S"]
    before = [o.tempo_percentile, 100 - o.pulse_clarity_percentile, o.deficit_percentile, o.difficulty_score]
    after = [r.tempo_percentile, 100 - r.pulse_clarity_percentile, r.deficit_percentile, r.difficulty_score]
    x = np.arange(len(labels)); w = 0.36
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    b1 = ax.bar(x - w / 2 - 0.01, before, w, color=LIGHT, label="원곡")
    b2 = ax.bar(x + w / 2 + 0.01, after, w, color=C_A, label=f"선택 변형 ({sel['tempo_rate']:.2f}×)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}",
                    ha="center", fontsize=8.5, color=INK)
    ax.axhline(boundary, xmin=0.76, xmax=0.99, color=INK, lw=1, ls="--", label=f"초급 경계 {boundary:.2f}")
    ax.set_xticks(x, labels); ax.set_ylabel("백분위 / S (0–100)"); ax.set_ylim(0, 100)
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left")
    ax.set_title("S 구성 요소 (S = 세 항의 평균)", loc="left")
    preds = ["RandomForest", "XGBoost"]
    vb = [o[f"pred_{p}"] for p in preds]; va = [r[f"pred_{p}"] for p in preds]
    x2 = np.arange(2)
    c1 = ax2.bar(x2 - w / 2 - 0.01, vb, w, color=LIGHT, label="원곡")
    c2 = ax2.bar(x2 + w / 2 + 0.01, va, w, color=C_A, label="선택 변형")
    for bars in (c1, c2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}",
                     ha="center", fontsize=8.5, color=INK)
    ax2.axhline(0.5, color=INK, lw=1, ls="--")
    ax2.set_xticks(x2, preds); ax2.set_ylim(0, 1); ax2.set_ylabel("예측 Danceability")
    ax2.grid(axis="y"); ax2.set_axisbelow(True)
    ax2.set_title("1차 예측 (기준 0.50)", loc="left")
    suptitle(fig, f"후보 A 원곡 vs 선택 변형 — 초급 X({o.difficulty_score:.2f}) → 초급 O({r.difficulty_score:.2f})")
    save(fig, "04_candidate_a_before_after.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", type=Path, default=None)
    a = ap.parse_args()
    setup_font(a.font)
    FIG.mkdir(exist_ok=True)
    t = pd.read_csv(RES / "variant_results.csv")
    t["kick_db"] = t["kick_db"].astype(str)
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    boundary = summary["boundary"]
    fig01_heatmap(t, boundary)
    fig02_stage1(t)
    fig03_features(t)
    if summary["candidates"]["A"]["selected"]:
        fig04_before_after(summary, t, boundary)


if __name__ == "__main__":
    main()
