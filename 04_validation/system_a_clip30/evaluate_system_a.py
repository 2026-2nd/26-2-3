"""System A clip30 일반 음악 61곡 사전 판정 — 장르별 집계.

integration/predict_clip30.py 의 predictions.csv(track_id = V01~V61 비식별 ID)와
로컬 장르표(track_id,genre)를 받아 집계를 만든다. 모델·기준식은 다시 맞추지 않는다.
정답 라벨이 없으므로 정확도는 계산하지 않는다.

공개 출력 (저장소 반영)
  04_validation/system_a_clip30/results/general61_summary.json       전체·장르별 집계
  04_validation/system_a_clip30/figures/01_genre_outcomes.png         장르별 선별·O/X 비율
  04_validation/system_a_clip30/figures/02_genre_s_distribution.png   장르별 S 분포
내부 출력 (04_validation/local_only/system_a_general61/, Git 제외)
  general61_per_track.csv      곡별 판정·장르·입력/분석 PCM 해시 (CNN 짝 비교용 내부 공유)
  general61_per_track.png      곡 ID가 표시된 곡별 그래프

실행 (저장소 루트에서)
  python integration/predict_clip30.py --manifest integration/local_only/eval_v61/manifest.csv \
      --audio-scope full --output-dir integration/local_only/eval_v61/run_full
  python 04_validation/system_a_clip30/evaluate_system_a.py \
      --predictions integration/local_only/eval_v61/run_full/predictions.csv \
      --genre integration/local_only/eval_v61/genre_local.csv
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
INTERNAL = HERE.parent / "local_only" / "system_a_general61"
BOUNDARY = 39.89769820971866          # clip30 고정 초급 경계 (재조정 없음)
OCTAVE_LOW, OCTAVE_HIGH = 70.0, 155.0   # 이 범위 밖 검출 템포는 배/반 오검출 의심으로 표시만 한다
GENRES = [("dance", "댄스(K-pop)"), ("hiphop_rnb", "힙합·R&B"), ("ballad", "발라드")]
INK, INK2, LIGHT = "#191919", "#666666", "#c2c2c2"
C_O, C_X, C_NS = "#257de0", "#9c9c9c", "#e2e2e2"
C_RF, C_XGB = "#257de0", "#f47230"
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
        "axes.titlecolor": INK, "axes.titlesize": 11, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e7e7e7",
    })


def load(pred_path: Path, genre_path: Path) -> pd.DataFrame:
    p = pd.read_csv(pred_path, dtype={"track_id": str})
    g = pd.read_csv(genre_path, dtype={"track_id": str})[["track_id", "genre"]]
    d = g.merge(p, on="track_id", how="outer", validate="one_to_one", indicator=True)
    if not (d["_merge"] == "both").all():
        raise SystemExit("장르표와 예측표의 track_id가 일치하지 않는다")
    unknown = set(d.genre) - {k for k, _ in GENRES}
    if unknown:
        raise SystemExit(f"알 수 없는 장르: {unknown}")
    d = d.drop(columns="_merge")
    d["tempo_octave_suspect"] = (d.decision_status == "labeled") & (
        (d.s_tempo_bpm < OCTAVE_LOW) | (d.s_tempo_bpm > OCTAVE_HIGH))
    return d


def block(t: pd.DataFrame) -> dict:
    lab = t[t.decision_status == "labeled"]
    s = lab.difficulty_score
    n, nl = len(t), len(lab)
    o = int((lab.binary_beginner == "O").sum())
    q = (lambda v: round(float(v), 2)) if nl else (lambda v: None)
    return {
        "n": n,
        "selected": int(t.top_both.astype(str).str.lower().eq("true").sum()),
        "not_selected": int((t.decision_status == "not_selected").sum()),
        "hold": int((t.decision_status == "hold").sum()),
        "labeled": nl,
        "selection_rate": round(nl / n, 4) if n else None,
        "O": o, "X": nl - o,
        "O_ratio_among_labeled": round(o / nl, 4) if nl else None,
        "X_ratio_among_labeled": round((nl - o) / nl, 4) if nl else None,
        "S_labeled": {"min": q(s.min()), "q1": q(s.quantile(.25)), "median": q(s.median()),
                      "q3": q(s.quantile(.75)), "max": q(s.max())},
        "median_tempo_bpm_labeled": round(float(lab.s_tempo_bpm.median()), 1) if nl else None,
        "tempo_octave_suspect": int(t.tempo_octave_suspect.sum()),
    }


def summary(d: pd.DataFrame) -> dict:
    lab = d[d.decision_status == "labeled"]
    return {
        "system_id": str(d.system_id.iloc[0]),
        "label_version": str(d.label_version.iloc[0]),
        "beginner_upper": BOUNDARY,
        "audio_scope": str(d.audio_scope.iloc[0]),
        "same_pcm_labeled": int(lab.s_same_pcm.astype(str).str.lower().eq("true").sum()),
        "overall": block(d),
        "by_genre": {k: {"label": nm, **block(d[d.genre == k])} for k, nm in GENRES},
        "genre_definition": "곡 선정자가 지정한 3개 범주(댄스 K-pop / 힙합·R&B / 발라드). 장르는 추론에 쓰지 않았다.",
        "tempo_octave_suspect_rule": f"판정된 곡 중 검출 템포 < {OCTAVE_LOW:.0f} 또는 > {OCTAVE_HIGH:.0f} BPM (표시만, 판정 수정 없음)",
        "note": "정답 없는 사전 판정. 1차 미선별은 X가 아니다. 모델·참조·경계 재조정 없음.",
    }


def suptitle(fig, t):
    fig.suptitle(t, x=0.01, ha="left", fontsize=13, color=INK)


def fig_outcomes(s):
    rows = [("overall", "전체")] + GENRES
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, (k, nm) in enumerate(rows):
        v = s["overall"] if k == "overall" else s["by_genre"][k]
        left = 0.0
        for key, c, lab in [("O", C_O, "초급 O"), ("X", C_X, "초급 X"), ("not_selected", C_NS, "1차 미선별")]:
            w = v[key] / v["n"] * 100
            ax.barh(i, w, left=left, color=c, height=0.6, edgecolor="white", linewidth=2,
                    label=lab if i == 0 else None)
            if v[key]:
                ax.text(left + w / 2, i, str(v[key]), ha="center", va="center",
                        color="white" if key != "not_selected" else INK, fontsize=9)
            left += w
        ax.text(101, i, f"선별률 {v['selection_rate']*100:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [f"{nm} ({(s['overall'] if k == 'overall' else s['by_genre'][k])['n']}곡)"
                                     for k, nm in rows])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("곡 비율 (%) — 막대 안 숫자는 곡 수")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.17))
    suptitle(fig, "장르별 1차 선별과 초급 O/X 판정 — 일반 음악 61곡 (정답 없음)")
    fig.tight_layout(); fig.subplots_adjust(top=0.78)
    fig.savefig(FIG / "01_genre_outcomes.png", bbox_inches="tight"); plt.close(fig)
    print("saved 01_genre_outcomes.png")


def fig_s(d, s):
    fig, ax = plt.subplots(figsize=(8.5, 3.6)); rng = np.random.default_rng(0)
    for i, (k, nm) in enumerate(GENRES):
        t = d[(d.genre == k) & (d.decision_status == "labeled")]
        if len(t) == 0:
            ax.text(12, i, "판정된 곡 없음", va="center", fontsize=9, color=INK2)
            continue
        b = s["by_genre"][k]["S_labeled"]
        ax.plot([b["q1"], b["q3"]], [i, i], color="#ebebeb", lw=14, solid_capstyle="butt", zorder=1)
        ax.scatter(t.difficulty_score, i + rng.uniform(-0.17, 0.17, len(t)), s=42,
                   c=[C_O if v == "O" else C_X for v in t.binary_beginner], edgecolors="white", linewidths=1.2, zorder=3)
        ax.plot([b["median"]] * 2, [i - 0.27, i + 0.27], color=INK, lw=2, zorder=4)
        ax.text(b["median"], i - 0.33, f"중앙값 {b['median']:.1f} (n={len(t)})", ha="center", fontsize=8.5, color=INK)
    ax.axvline(BOUNDARY, color=INK, ls="--", lw=1)
    ax.text(BOUNDARY - 1, len(GENRES) - 0.45, "초급 경계 39.90 ← 초급 O", ha="right", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(GENRES)), [nm for _, nm in GENRES]); ax.set_ylim(len(GENRES) - 0.4, -0.65)
    ax.set_xlim(10, 80); ax.set_xlabel("S (낮을수록 초급 쪽) — 회색 띠: 사분위 범위, 파랑 O · 회색 X")
    ax.grid(axis="x"); ax.set_axisbelow(True)
    suptitle(fig, "장르별 S 분포 — 1차를 통과해 판정된 곡만")
    fig.tight_layout(); fig.savefig(FIG / "02_genre_s_distribution.png", bbox_inches="tight"); plt.close(fig)
    print("saved 02_genre_s_distribution.png")


def internal_outputs(d):
    INTERNAL.mkdir(parents=True, exist_ok=True)
    cols = ["track_id", "genre", "audio_sha256", "stage1_pcm_sha256", "s_pcm_sha256", "s_same_pcm",
            "audio_scope", "duration_seconds", "stage1_clip_start_seconds", "stage1_clip_duration_seconds",
            "pred_RandomForest", "pred_XGBoost", "top_both", "decision_status", "decision_reason",
            "binary_beginner", "difficulty_score", "s_tempo_bpm", "tempo_percentile",
            "pulse_clarity_percentile", "deficit_percentile", "tempo_octave_suspect",
            "system_id", "label_version", "reference_sha256"]
    d[cols].sort_values("track_id").to_csv(INTERNAL / "general61_per_track.csv", index=False)

    lab = d[d.decision_status == "labeled"]
    order = pd.concat([lab[lab.binary_beginner == "O"].sort_values("difficulty_score"),
                       lab[lab.binary_beginner == "X"].sort_values("difficulty_score"),
                       d[d.decision_status != "labeled"].sort_values("pred_XGBoost", ascending=False)])
    gname = dict(GENRES)
    n = len(order); y = np.arange(n); h = 0.24 * n + 1.8
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, h), sharey=True, gridspec_kw={"width_ratios": [1, 1.3]})
    a1.scatter(order.pred_RandomForest, y, color=C_RF, s=20, label="RandomForest", zorder=3)
    a1.scatter(order.pred_XGBoost, y, color=C_XGB, s=20, marker="D", label="XGBoost", zorder=3)
    a1.axvline(0.5, color=INK, ls="--", lw=1); a1.set_xlim(0.33, 0.82)
    a1.set_yticks(y, [f"{r.track_id} {gname[r.genre]}" for r in order.itertuples()]); a1.set_ylim(n - 0.4, -0.6)
    a1.set_title("1차 (두 예측 모두 > 0.50)", loc="left"); a1.grid(axis="x"); a1.legend(frameon=False, loc="lower right")
    for yi, r in zip(y, order.itertuples()):
        if r.decision_status == "labeled":
            a2.barh(yi, r.difficulty_score, color=C_O if r.binary_beginner == "O" else C_X, height=0.7)
            a2.text(r.difficulty_score + 1, yi, f"{r.difficulty_score:.1f} 초급 {r.binary_beginner} · {r.s_tempo_bpm:.0f} BPM"
                    + (" ⚠" if r.tempo_octave_suspect else ""), va="center", fontsize=8, color=INK)
        else:
            a2.text(1, yi, "1차 미선별", va="center", fontsize=8, color=INK2)
    a2.axvline(BOUNDARY, color=INK, ls="--", lw=1); a2.set_xlim(0, 105)
    a2.set_title("2차 S (≤ 39.90이면 초급 O)  ⚠ 템포 배/반 오검출 의심", loc="left"); a2.grid(axis="x")
    suptitle(fig, f"[내부] 일반 음악 {n}곡 곡별 판정")
    fig.tight_layout(); fig.subplots_adjust(top=1 - 0.9 / h)
    fig.savefig(INTERNAL / "general61_per_track.png", bbox_inches="tight"); plt.close(fig)
    print("saved internal per-track CSV/PNG ->", INTERNAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True, help="predict_clip30.py 출력 predictions.csv")
    ap.add_argument("--genre", type=Path, required=True, help="로컬 장르표 track_id,genre (dance|hiphop_rnb|ballad)")
    ap.add_argument("--font", type=Path)
    a = ap.parse_args()
    setup_font(a.font)
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    d = load(a.predictions, a.genre)
    s = summary(d)
    (RES / "general61_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fig_outcomes(s); fig_s(d, s)
    internal_outputs(d)
    for k, v in [("overall", s["overall"])] + [(k, s["by_genre"][k]) for k, _ in GENRES]:
        print(f"{k:11s} n={v['n']:2d} 선별 {v['labeled']:2d} ({v['selection_rate']:.0%}) O {v['O']:2d} X {v['X']:2d} "
              f"S중앙 {v['S_labeled']['median']} 오검출의심 {v['tempo_octave_suspect']}")


if __name__ == "__main__":
    main()
