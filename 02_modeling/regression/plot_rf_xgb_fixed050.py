"""train_rf_xgb_fixed050.py 결과로 그래프 8개 생성 → 02_modeling/regression/figures/

02번(실제 vs 예측 산점도)만 로컬 곡별 예측(results/modeling_rf_xgb_fixed050_v1/test_predictions.csv)을
읽고, 나머지는 공개 집계표(02_modeling/regression/results/)만 사용한다.

실행 (저장소 루트에서)
  python 02_modeling/regression/plot_rf_xgb_fixed050.py
  python 02_modeling/regression/plot_rf_xgb_fixed050.py --font path/to/NotoSansKR-Regular.ttf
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

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
LOCAL = ROOT / "results" / "modeling_rf_xgb_fixed050_v1"

C_RF, C_XGB, C_GRAY, C_LIGHT = "#257de0", "#f47230", "#9c9c9c", "#c2c2c2"
INK, INK2 = "#191919", "#666666"
MODEL_COLORS = {"Median(기준선)": C_LIGHT, "Ridge(선형 기준선)": C_GRAY, "RandomForest": C_RF, "XGBoost": C_XGB}
KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans KR", "Noto Sans CJK KR"]


def setup_font(font_path: Path | None) -> None:
    family = None
    if font_path and font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        family = next((f for f in KOREAN_FONTS if f in installed), None)
        if family is None:
            print("경고: 한글 글꼴을 찾지 못했습니다. --font 로 .ttf 경로를 지정하세요.")
    plt.rcParams.update({
        **({"font.family": family} if family else {}),
        "axes.unicode_minus": False, "figure.dpi": 150, "savefig.dpi": 200,
        "axes.edgecolor": C_LIGHT, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 12, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    })


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def suptitle(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, color=INK)


def fig01_performance(test_m):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, note in zip(axes, ["MAE", "RMSE", "R2"], ["낮을수록 좋음", "낮을수록 좋음", "높을수록 좋음"]):
        d = test_m.set_index("model")[metric]
        bars = ax.barh(d.index, d.values, color=[MODEL_COLORS[m] for m in d.index], height=0.6)
        for b, v in zip(bars, d.values):
            ax.text(max(v, 0) + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=INK)
        ax.set_title(f"{metric} ({note})", loc="left")
        ax.axvline(0, color=C_LIGHT, lw=1)
        ax.grid(axis="x"); ax.set_axisbelow(True); ax.invert_yaxis()
        if ax is not axes[0]:
            ax.set_yticklabels([])
    axes[2].set_xlim(min(0, test_m.R2.min()) - 0.05, 0.8)
    suptitle(fig, f"Test 성능 비교 ({int(test_m.n.iloc[0])}곡, 아티스트 분리 고정 분할)")
    save(fig, "01_model_performance_test.png")


def fig02_scatter(test_m):
    path = LOCAL / "test_predictions.csv"
    if not path.exists():
        print("skip 02: 로컬 곡별 예측 파일 없음 →", path.relative_to(ROOT))
        return
    tp = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, name, col in zip(axes, ["RandomForest", "XGBoost"], [C_RF, C_XGB]):
        r2 = test_m.set_index("model").loc[name, "R2"]
        ax.scatter(tp["danceability"], tp[f"pred_{name}"], s=10, alpha=0.45, color=col, edgecolors="none")
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="y = x (완벽 예측)")
        ax.set_title(f"{name}  ·  R² = {r2:.3f}", loc="left")
        ax.set_xlabel("실제 Danceability (Echo Nest)"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal"); ax.grid(True); ax.set_axisbelow(True)
    axes[0].set_ylabel("예측 Danceability"); axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    suptitle(fig, "Test 실제값 vs 예측값")
    save(fig, "02_actual_vs_pred_test.png")


def fig03_importance(imp):
    s = imp.sort_values("XGBoost", ascending=True)
    yy = np.arange(len(s)); h = 0.38
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(yy + h / 2 + 0.01, s["RandomForest"], height=h, color=C_RF, label="RandomForest")
    ax.barh(yy - h / 2 - 0.01, s["XGBoost"], height=h, color=C_XGB, label="XGBoost")
    ax.set_yticks(yy); ax.set_yticklabels(s["feature"])
    for i, (rf, xg) in enumerate(zip(s["RandomForest"], s["XGBoost"])):
        if i >= len(s) - 3:
            ax.text(rf + 0.005, i + h / 2, f"{rf:.2f}", va="center", fontsize=8, color=INK)
            ax.text(xg + 0.005, i - h / 2, f"{xg:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("불순도 기반 중요도 (모델 내 합 = 1)"); ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("피처 중요도 (Train+Validation 재학습 모델)", loc="left")
    save(fig, "03_feature_importance.png")


def fig04_distribution(hist, summary):
    thr = summary["threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    width = hist.bin_right - hist.bin_left
    ymax = max(hist.count_RandomForest.max(), hist.count_XGBoost.max()) * 1.4
    for ax, name, col in zip(axes, ["RandomForest", "XGBoost"], [C_RF, C_XGB]):
        above = hist.bin_left >= thr - 1e-9
        ax.bar(hist.bin_left[~above], hist[f"count_{name}"][~above], width=width[~above], align="edge",
               color=C_GRAY, alpha=0.6, label=f"{thr:.2f} 이하")
        ax.bar(hist.bin_left[above], hist[f"count_{name}"][above], width=width[above], align="edge",
               color=col, label=f"{thr:.2f} 초과 (춤추기 좋은 곡)")
        ax.axvline(thr, color=INK, lw=1.2, ls="--")
        ax.set_ylim(0, ymax)
        n_pass = summary["n_top"][name]
        ax.text(thr + 0.01, ymax * 0.92, f"기준 > {thr:.2f}  ·  {n_pass:,}곡", fontsize=9, color=INK)
        ax.set_title(name, loc="left"); ax.set_xlabel("예측 Danceability (out-of-fold)")
        ax.grid(axis="y"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("곡 수")
    suptitle(fig, f"예측값 분포 — 두 모델 모두 > {thr:.2f}: {summary['n_top_both']:,}곡 / {summary['n_total']:,}곡")
    save(fig, "04_prediction_distribution_threshold.png")


def fig05_genre(genre, summary):
    g = genre.sort_values("top_both_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(g["genre_top"], g["top_both_rate"] * 100, color=C_RF, height=0.6)
    for b, rate, n, k in zip(bars, g["top_both_rate"], g["n"], g["top_both"]):
        ax.text(rate * 100 + 1, b.get_y() + b.get_height() / 2, f"{rate * 100:.0f}%  ({k}/{n})",
                va="center", fontsize=8.5, color=INK)
    overall = summary["n_top_both"] / summary["n_total"] * 100
    ax.axvline(overall, color=INK2, lw=1, ls="--")
    ax.text(overall + 1, len(g) - 0.35, f"전체 평균 {overall:.1f}%", fontsize=8.5, color=INK2)
    ax.set_ylim(-0.6, len(g) - 0.1); ax.set_xlim(0, 105)
    ax.set_xlabel("선정 비율 (%)"); ax.grid(axis="x"); ax.set_axisbelow(True)
    ax.set_title(f"장르별 '춤추기 좋은 곡' 선정 비율 (RF·XGB 모두 예측 > {summary['threshold']:.2f})", loc="left")
    save(fig, "05_genre_selection_rate.png")


def fig06_learning_curves(xgb_lc, rf_lc):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(rf_lc.n_estimators, rf_lc.train_rmse, color=C_RF, lw=2, ls=":", marker="o", ms=4, label="Train")
    ax.plot(rf_lc.n_estimators, rf_lc.validation_rmse, color=C_RF, lw=2, marker="o", ms=4, label="Validation")
    ax.set_title("RandomForest · 트리 수", loc="left"); ax.set_xlabel("n_estimators"); ax.set_ylabel("RMSE")
    ax = axes[1]
    ax.plot(xgb_lc["round"], xgb_lc.train_rmse, color=C_XGB, lw=2, ls=":", label="Train")
    ax.plot(xgb_lc["round"], xgb_lc.validation_rmse, color=C_XGB, lw=2, label="Validation")
    best = xgb_lc.loc[xgb_lc.validation_rmse.idxmin()]
    ax.axvline(best["round"], color=INK2, lw=1, ls="--")
    ax.text(best["round"] - 10, best.validation_rmse + 0.012,
            f"Validation 최소 {best.validation_rmse:.4f}\n(round {int(best['round'])})",
            ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_title("XGBoost · 부스팅 라운드", loc="left"); ax.set_xlabel("round")
    axes[0].legend(frameon=False, loc="center right")
    axes[1].legend(frameon=False, loc="upper center")
    for ax in axes:
        ax.grid(True); ax.set_axisbelow(True)
    suptitle(fig, "학습 곡선 — Train vs Validation RMSE (Train으로 학습)")
    save(fig, "06_learning_curves.png")


def fig07_overfitting(split_m):
    order = ["train", "validation", "test"]
    labels = {"train": "Train", "validation": "Validation", "test": "Test(재학습 후)"}
    shades = {"train": "#c2c2c2", "validation": "#9c9c9c", "test": "#191919"}
    models = ["Ridge(선형 기준선)", "RandomForest", "XGBoost"]
    d = split_m[split_m.split.isin(order) & split_m.model.isin(models)]
    x = np.arange(len(models)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, sp in enumerate(order):
        vals = [d[(d.model == m) & (d.split == sp)].RMSE.iloc[0] for m in models]
        bars = ax.bar(x + (i - 1) * w, vals, width=w - 0.02, color=shades[sp], label=labels[sp])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylabel("RMSE (낮을수록 좋음)")
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_ylim(0, d.RMSE.max() * 1.25)
    ax.set_title("분할별 RMSE — Train과 평가 분할의 차이로 과적합 정도 확인", loc="left")
    save(fig, "07_overfitting_split_rmse.png")


def fig08_hyperparams(search):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    rf = search[search.model == "RandomForest"]; xg = search[search.model == "XGBoost"]
    sc = axes[0].scatter(rf.min_samples_leaf, rf.cv_rmse_mean, c=rf.max_features.astype(float),
                         cmap="Blues", vmin=0, vmax=1.1, s=45, edgecolors=C_RF)
    fig.colorbar(sc, ax=axes[0], label="max_features")
    axes[0].set_xlabel("min_samples_leaf"); axes[0].set_ylabel("CV RMSE (GroupKFold 5, Train)")
    axes[0].set_title("RandomForest 탐색 20회", loc="left")
    sc2 = axes[1].scatter(xg.learning_rate, xg.cv_rmse_mean, c=xg.max_depth, cmap="Oranges",
                          vmin=0, vmax=xg.max_depth.max() + 1, s=45, edgecolors=C_XGB)
    fig.colorbar(sc2, ax=axes[1], label="max_depth")
    axes[1].set_xscale("log"); axes[1].set_xlabel("learning_rate (log)")
    axes[1].set_title("XGBoost 탐색 20회", loc="left")
    for ax, d in zip(axes, [rf, xg]):
        b = d.loc[d.cv_rmse_mean.idxmin()]
        ax.grid(True); ax.set_axisbelow(True)
        ax.annotate("선택", (b.min_samples_leaf if ax is axes[0] else b.learning_rate, b.cv_rmse_mean),
                    xytext=(8, 6), textcoords="offset points", fontsize=8.5, color=INK)
    suptitle(fig, "하이퍼파라미터 변경 효과 (RandomizedSearchCV)")
    save(fig, "08_hyperparameter_search.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", type=Path, default=None, help="한글 .ttf 경로 (없으면 설치된 한글 글꼴 탐색)")
    a = ap.parse_args()
    setup_font(a.font)
    FIG.mkdir(parents=True, exist_ok=True)
    test_m = pd.read_csv(RES / "test_metrics.csv")
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    fig01_performance(test_m)
    fig02_scatter(test_m)
    fig03_importance(pd.read_csv(RES / "feature_importance.csv"))
    fig04_distribution(pd.read_csv(RES / "oof_prediction_histogram.csv"), summary)
    fig05_genre(pd.read_csv(RES / "genre_top_rates.csv"), summary)
    fig06_learning_curves(pd.read_csv(RES / "xgb_learning_curve.csv"), pd.read_csv(RES / "rf_learning_curve.csv"))
    fig07_overfitting(pd.read_csv(RES / "split_metrics_overfitting.csv"))
    fig08_hyperparams(pd.read_csv(RES / "hyperparameter_search.csv"))


if __name__ == "__main__":
    main()
