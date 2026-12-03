"""REMIX 최종 확인: 원곡과 선택 변형을 팀 공식 판정 시스템(System A clip30, PR #11)으로 재판정.

remix_experiment.py는 System A와 같은 함수(1차 특성·동결 모델, clip30 추출·S)를 직접 불러 쓴다.
이 스크립트는 그 결과가 공식 CLI(integration/predict_clip30.py)의 판정과 같은지 확인한다.

절차
  1. results/summary.json에서 후보별 선택 변형을 읽는다. 선택 변형이 없는 후보는 S가 가장 낮았던
     1차 통과 변형을 '최선 변형'으로 함께 확인한다.
  2. 같은 make_variant()로 분석용 PCM을 다시 만들고, 손실 없는 float WAV로 local_only에 저장한다.
     (청취용 WAV는 피크를 맞춰 음량이 달라지므로 재판정에 쓰지 않는다.)
  3. predict_clip30.py --audio-scope clip 으로 실행하고, 실험 결과와 1차 예측·S·판정을 대조한다.

출력
  results/system_a_clip30_check.csv   후보 A/B 이름만 쓴 대조표 (공개 가능)
  local_only/system_a_check/          float WAV, manifest (Git 제외)
  integration/local_only/remix_check_<시각>/   System A 원본 출력 (Git 제외)

실행 (저장소 루트에서, remix_experiment.py 실행 후)
  python 05_remix/confirm_system_a_clip30.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import remix_experiment as rx  # noqa: E402

TOL_PRED = 1e-9
TOL_S = 1e-9


def variant_key(row) -> str:
    kick = "none" if str(row["kick_db"]) == "none" else f"k{abs(float(row['kick_db'])):g}"
    return f"t{float(row['tempo_rate']):.2f}_{kick}_g{float(row['perc_gain']):.1f}"


def main() -> int:
    table = pd.read_csv(HERE / "results" / "variant_results.csv")
    table["kick_db"] = table["kick_db"].astype(str)
    summary = json.loads((HERE / "results" / "summary.json").read_text(encoding="utf-8"))
    with open(HERE / "local_only" / "candidates.csv", encoding="utf-8-sig", newline="") as f:
        cands = {c["candidate"]: c for c in csv.DictReader(f)}

    # 확인할 변형: 원곡 + (선택 변형 또는 1차 통과 중 S 최저 변형)
    checks = []
    for c, info in summary["candidates"].items():
        sub = table[table.candidate == c]
        checks.append((c, "original", sub[(sub.tempo_rate == 1.0) & (sub.kick_db == "none") & (sub.perc_gain == 1.0)].iloc[0]))
        if info["selected"]:
            sel = info["selected"]
            row = sub[(sub.tempo_rate == sel["tempo_rate"]) & (sub.kick_db == str(sel["kick_db"]))
                      & (sub.perc_gain == sel["perc_gain"])].iloc[0]
            checks.append((c, "selected", row))
        else:
            passed = sub[sub.stage1_pass]
            checks.append((c, "best_failed", passed.loc[passed.difficulty_score.idxmin()]))

    _, c30f, _ = rx._import_pipeline()
    librosa = c30f.legacy._librosa()
    import soundfile as sf
    wav_dir = HERE / "local_only" / "system_a_check"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for c, role, row in checks:
        path = (HERE / "local_only" / cands[c]["audio_path"]).resolve()
        y, _ = c30f.legacy.decode_audio(path)
        if role == "original":
            x = y
        else:
            kick = None if row["kick_db"] == "none" else float(row["kick_db"])
            x, _ = rx.make_variant(y, float(row["tempo_rate"]), kick, float(row["perc_gain"]), librosa)
        name = f"{c}_{role}_{variant_key(row)}"
        sf.write(wav_dir / f"{name}.wav", np.asarray(x, dtype=np.float32), rx.SR, subtype="FLOAT")
        manifest_rows.append((name, f"{name}.wav"))
    manifest = wav_dir / "manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "audio_path"])
        w.writerows(manifest_rows)

    out_dir = ROOT / "integration" / "local_only" / f"remix_check_{datetime.now():%Y%m%d_%H%M%S}"
    cmd = [sys.executable, str(ROOT / "integration" / "predict_clip30.py"), "--manifest", str(manifest),
           "--audio-scope", "clip", "--output-dir", str(out_dir)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode not in (0, 2) or not (out_dir / "predictions.csv").exists():
        print(proc.stdout, proc.stderr, sep="\n")
        raise SystemExit(f"System A clip30 실행 실패 (exit {proc.returncode})")
    official = pd.read_csv(out_dir / "predictions.csv", dtype={"track_id": str}).set_index("track_id")

    rows = []
    for (c, role, row), (name, _) in zip(checks, manifest_rows):
        o = official.loc[name]
        exp_s = row["difficulty_score"] if pd.notna(row["difficulty_score"]) else np.nan
        rows.append({
            "candidate": c, "role": role, "variant": variant_key(row),
            "exp_pred_RandomForest": row["pred_RandomForest"], "sys_pred_RandomForest": o["pred_RandomForest"],
            "exp_pred_XGBoost": row["pred_XGBoost"], "sys_pred_XGBoost": o["pred_XGBoost"],
            "exp_S": exp_s, "sys_S": o["difficulty_score"],
            "exp_label": row["binary_beginner"], "sys_label": o["binary_beginner"],
            "sys_decision_status": o["decision_status"], "sys_same_pcm": o["s_same_pcm"],
            "match": bool(abs(row["pred_RandomForest"] - o["pred_RandomForest"]) <= TOL_PRED
                          and abs(row["pred_XGBoost"] - o["pred_XGBoost"]) <= TOL_PRED
                          and (np.isnan(exp_s) or abs(exp_s - o["difficulty_score"]) <= TOL_S)
                          and str(row["binary_beginner"]) == str(o["binary_beginner"])),
        })
    check = pd.DataFrame(rows)
    check.to_csv(HERE / "results" / "system_a_clip30_check.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    print(check[["candidate", "role", "variant", "sys_pred_RandomForest", "sys_pred_XGBoost",
                 "sys_S", "sys_label", "sys_same_pcm", "match"]].to_string(index=False))
    print("System A 원본 출력 ->", out_dir.relative_to(ROOT))
    return 0 if check["match"].all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
