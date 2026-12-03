"""REMIX 응용 실험: 초급 X 후보 곡을 음향 변환하고 동일 파이프라인으로 전후 판정.

실행 이름: remix_clip30_v1

판정 파이프라인 (변환 전후 동일, 기준 재적합 없음)
  1차  기존 15특성 + 결측 표시 2개 → 동결 RF·XGBoost (rf_xgb_fixed050_v1) → 두 예측 모두 > 0.50
  2차  clip30 3특성 (PR #10) → Train 782곡 고정 참조 S → S ≤ 39.89769820971866 이면 초급 O

변환 격자 (실행 전 고정, 5 × 4 × 3 = 60개)
  T1 템포   time-stretch 속도 배율 1.00 / 0.95 / 0.90 / 0.85 / 0.80 (음높이 유지)
  T2 박 보강 변환 음원에서 검출한 박 위치에 합성 킥 추가, 곡 RMS 대비 없음 / -18 / -12 / -6 dB
  T3 타악기 강조 HPSS 후 harmonic + g × percussive, g = 1.0 / 1.5 / 2.0
  공통: 처음 30초로 자르고 원곡 30초 RMS에 맞춤. 분석은 float PCM이라 클리핑·피크 제한을 하지 않는다
        (피크 제한을 걸면 음량이 줄어 rms 특성이 바뀌고 1차 예측이 함께 떨어지는 교란이 생김).
        청취용 WAV만 저장 단계에서 피크 0.99로 맞춘다.

최종 변형 선택 규칙 (실행 전 고정)
  1차 통과 AND 2차 품질 ok AND 초급 O 를 만족하는 변형 중
  템포 변화가 가장 작은 것 → 같으면 박 보강이 약한 것 → 같으면 타악기 강조가 약한 것.
  없으면 '이 범위에서는 초급화 실패'로 보고한다.

입력 (저장소 루트 기준, Git 미포함)
  05_remix/local_only/candidates.csv                  candidate,track_id,audio_path,license (상대경로는 이 CSV 기준)
  models/rf_xgb_fixed050_v1/{RandomForest,XGBoost}_final.joblib
  03_classification/difficulty_rules/clip30/local_only/reference_30s.csv

출력
  05_remix/results/     후보 A/B 이름만 쓴 변형별 집계 (track_id·음원 없음)
  05_remix/local_only/  곡 식별 매핑, 선택 변형 WAV, 감사 기록 (Git 제외)

실행 (저장소 루트에서)
  python 05_remix/remix_experiment.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import itertools
import json
import multiprocessing
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RUN_NAME = "remix_clip30_v1"
SR = 22050
CLIP_SECONDS = 30
STAGE1_THRESHOLD = 0.50

TEMPO_RATES = (1.00, 0.95, 0.90, 0.85, 0.80)
KICK_DB = (None, -18.0, -12.0, -6.0)          # None = 박 보강 없음
PERC_GAINS = (1.0, 1.5, 2.0)
WAV_PEAK = 0.99   # 청취용 WAV 저장에만 사용

MODEL_DIR = ROOT / "models" / "rf_xgb_fixed050_v1"
MODEL_SHA256 = {  # integration/system_a_contract.json 과 같은 값
    "RandomForest": "405a602d2244f26fd4ff44a32c298589617b86583472c2d616d4a08fcd2409ef",
    "XGBoost": "9fceedc944b60b045368fad425be84be14b2ab250e192046492d662073ee3a8a",
}
REFERENCE_30S = ROOT / "03_classification/difficulty_rules/clip30/local_only/reference_30s.csv"

warnings.filterwarnings("ignore", category=UserWarning)


def _import_pipeline():
    """System A의 1차 특성 함수와 PR #10 clip30 추출·판정을 그대로 불러온다."""
    for p in (ROOT / "integration", ROOT / "03_classification/difficulty_rules/clip30",
              ROOT / "03_classification/difficulty_rules"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import predict as system_a          # 원본 코드 해시 검증 포함
    import features as clip30_features
    import scoring as clip30_scoring
    return system_a, clip30_features, clip30_scoring


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pcm_sha256(y: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(y, dtype="<f4").tobytes()).hexdigest()


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def synth_kick(sr: int = SR) -> np.ndarray:
    """120→50 Hz 하강 사인 + 5 ms 클릭, 150 ms, 지수 감쇠. 고정 seed로 재현."""
    n = int(0.15 * sr)
    t = np.arange(n) / sr
    freq = 50 + 70 * np.exp(-t / 0.03)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t / 0.06)
    click = np.zeros(n)
    m = int(0.005 * sr)
    click[:m] = np.random.default_rng(0).standard_normal(m) * np.linspace(1, 0, m) * 0.3
    kick = body + click
    return (kick / rms(kick)).astype(np.float64)   # 이벤트 RMS = 1


def make_variant(y: np.ndarray, rate: float, kick_db, perc_gain: float, librosa) -> tuple[np.ndarray, dict]:
    """원곡 30초 PCM → 변환 → 처음 30초 → 원곡 RMS 맞춤."""
    target_rms = rms(y)
    x = y.astype(np.float64)
    if rate != 1.0:
        x = librosa.effects.time_stretch(x, rate=rate)
    if perc_gain != 1.0:
        harm, perc = librosa.effects.hpss(x)
        x = harm + perc_gain * perc
    n_kicks = 0
    if kick_db is not None:
        _, beat_frames = librosa.beat.beat_track(y=x.astype(np.float32), sr=SR)
        kick = synth_kick() * rms(x) * 10 ** (kick_db / 20)
        for start in librosa.frames_to_samples(beat_frames):
            end = min(len(x), start + len(kick))
            x[start:end] += kick[:end - start]
            n_kicks += 1
    x = x[:CLIP_SECONDS * SR]
    gain = target_rms / max(rms(x), 1e-12)
    x = x * gain
    info = {"n_kicks": n_kicks, "rms_gain": gain, "peak": float(np.max(np.abs(x))),
            "final_rms_ratio": rms(x) / target_rms, "duration_seconds": len(x) / SR}
    return x.astype(np.float32), info


def evaluate(y: np.ndarray, models, reference, system_a, c30f, c30s) -> dict:
    """변환 전후에 똑같이 쓰는 2단계 판정."""
    out = {}
    try:
        feats, meta = system_a.stage1_features(y)
        preds = system_a.predict_features(feats, models)
        out.update(preds)
        out["stage1_status"] = "ok"
    except ValueError as exc:
        out.update(pred_RandomForest=None, pred_XGBoost=None, stage1_status=str(exc))
    f = c30f.extract_array(y, audio_scope="clip")
    original = {"track_id": "x", "pred_RandomForest": out.get("pred_RandomForest"),
                "pred_XGBoost": out.get("pred_XGBoost")}
    d = c30s.classify_track(f, original, reference)
    keep = ("tempo_bpm", "pulse_clarity", "onbeat_support_deficit", "n_beats",
            "regular_fraction", "abnormal_gap_fraction", "grid_status")
    out.update({k: f.get(k) for k in keep})
    out.update({k: d.get(k) for k in ("tempo_percentile", "pulse_clarity_percentile",
                                      "deficit_percentile", "difficulty_score",
                                      "binary_beginner", "decision_status", "decision_reason")})
    out["stage1_pass"] = bool(out.get("pred_RandomForest") is not None
                              and out["pred_RandomForest"] > STAGE1_THRESHOLD
                              and out["pred_XGBoost"] > STAGE1_THRESHOLD)
    out["success"] = bool(out["stage1_pass"] and out["decision_status"] == "labeled"
                          and out["binary_beginner"] == "O")
    return out


_W = {}


def _init_worker():
    import joblib
    system_a, c30f, c30s = _import_pipeline()
    _W["mods"] = (system_a, c30f, c30s)
    _W["models"] = {n: joblib.load(MODEL_DIR / f"{n}_final.joblib")["model"] for n in MODEL_SHA256}
    _W["reference"] = c30s.load_reference(REFERENCE_30S)
    _W["librosa"] = c30f.legacy._librosa()


def _run_one(task):
    candidate, y, rate, kick_db, perc = task
    system_a, c30f, c30s = _W["mods"]
    t0 = time.time()
    if rate == 1.0 and kick_db is None and perc == 1.0:
        x, info = y, {"n_kicks": 0, "rms_gain": 1.0, "peak": float(np.max(np.abs(y))),
                      "final_rms_ratio": 1.0, "duration_seconds": len(y) / SR}
    else:
        x, info = make_variant(y, rate, kick_db, perc, _W["librosa"])
    row = {"candidate": candidate, "tempo_rate": rate,
           "kick_db": "none" if kick_db is None else kick_db, "perc_gain": perc, **info}
    row.update(evaluate(x, _W["models"], _W["reference"], system_a, c30f, c30s))
    row["variant_pcm_sha256"] = pcm_sha256(x)
    row["seconds"] = round(time.time() - t0, 2)
    return row


def change_rank(row) -> tuple:
    """'가장 적게 바꾼 것' 순서: 템포 변화 → 박 보강 → 타악기 강조."""
    kick_order = {"none": 0, -18.0: 1, -12.0: 2, -6.0: 3}
    return (round(1 - row["tempo_rate"], 4), kick_order[row["kick_db"]], row["perc_gain"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=HERE / "local_only" / "candidates.csv")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save-audio", action="store_true", help="원곡·선택 변형 WAV를 local_only에 저장")
    a = ap.parse_args()
    res_dir, local_dir = HERE / "results", HERE / "local_only"
    res_dir.mkdir(exist_ok=True)
    local_dir.mkdir(exist_ok=True)
    t_start = time.time()

    # 동결 산출물 해시 확인
    for n, h in MODEL_SHA256.items():
        if sha256_file(MODEL_DIR / f"{n}_final.joblib") != h:
            raise SystemExit(f"동결 모델 해시 불일치: {n}")
    system_a, c30f, c30s = _import_pipeline()
    c30s.load_reference(REFERENCE_30S)        # 참조·교정 해시 검증

    with open(a.candidates, encoding="utf-8-sig", newline="") as f:
        cands = list(csv.DictReader(f))
    if any("NoDerivatives" in c["license"] or "No Derivative" in c["license"] for c in cands):
        raise SystemExit("변경 금지(ND) 라이선스 곡은 remix 대상에서 제외한다")

    audio, audit_inputs = {}, []
    for c in cands:
        path = (a.candidates.parent / c["audio_path"]).resolve()
        y, _ = c30f.legacy.decode_audio(path)
        if len(y) / SR > 31:
            raise SystemExit("30초 클립만 사용한다 (clip30 계약)")
        audio[c["candidate"]] = y
        audit_inputs.append({"candidate": c["candidate"], "file_sha256": sha256_file(path),
                             "pcm_sha256": pcm_sha256(y), "license": c["license"]})

    grid = list(itertools.product(TEMPO_RATES, KICK_DB, PERC_GAINS))
    tasks = [(c, audio[c], r, k, g) for c in audio for (r, k, g) in grid]
    print(f"variants: {len(tasks)} ({len(audio)} songs × {len(grid)})", flush=True)
    # numba(librosa) JIT 캐시를 여러 프로세스가 동시에 처음 쓰면 캐시가 깨져 segfault가 날 수 있다.
    # 병렬 실행 전에 메인 프로세스에서 모든 경로(time-stretch, HPSS, 박 추적, 두 추출기)를 한 번 실행해 둔다.
    _init_worker()
    first = next(iter(audio))
    _run_one((first, audio[first], TEMPO_RATES[-1], KICK_DB[-1], PERC_GAINS[-1]))
    rows = []
    # fork는 메인 프로세스의 OpenMP 스레드 상태를 복사해 멈출 수 있으므로 spawn으로 새 프로세스를 띄운다.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker, mp_context=ctx) as ex:
        for i, row in enumerate(ex.map(_run_one, tasks), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    cols = ["candidate", "tempo_rate", "kick_db", "perc_gain", "pred_RandomForest", "pred_XGBoost",
            "stage1_pass", "tempo_bpm", "pulse_clarity", "onbeat_support_deficit", "n_beats",
            "regular_fraction", "abnormal_gap_fraction", "grid_status", "tempo_percentile",
            "pulse_clarity_percentile", "deficit_percentile", "difficulty_score", "binary_beginner",
            "decision_status", "decision_reason", "success", "n_kicks", "rms_gain",
            "peak", "final_rms_ratio", "duration_seconds", "seconds"]
    import pandas as pd
    table = pd.DataFrame(rows)[cols]
    table.to_csv(res_dir / "variant_results.csv", index=False, encoding="utf-8-sig", float_format="%.12g")

    summary = {"run": RUN_NAME, "boundary": c30s.load_reference(REFERENCE_30S).beginner_upper,
               "grid": {"tempo_rate": TEMPO_RATES, "kick_db": ["none", *KICK_DB[1:]],
                        "perc_gain": PERC_GAINS}, "candidates": {}}
    chosen = {}
    for c in audio:
        sub = [r for r in rows if r["candidate"] == c]
        base = next(r for r in sub if r["tempo_rate"] == 1.0 and r["kick_db"] == "none" and r["perc_gain"] == 1.0)
        ok = sorted([r for r in sub if r["success"]], key=change_rank)
        pick = ok[0] if ok else None
        chosen[c] = pick
        summary["candidates"][c] = {
            "original": {k: base[k] for k in ("pred_RandomForest", "pred_XGBoost", "tempo_bpm",
                                              "pulse_clarity", "onbeat_support_deficit",
                                              "difficulty_score", "binary_beginner", "decision_status")},
            "n_variants": len(sub), "n_success": len(ok),
            "n_stage1_fail": sum(not r["stage1_pass"] for r in sub),
            "n_hold": sum(r["decision_status"] == "hold" for r in sub),
            "selected": None if pick is None else {k: pick[k] for k in (
                "tempo_rate", "kick_db", "perc_gain", "pred_RandomForest", "pred_XGBoost", "tempo_bpm",
                "pulse_clarity", "onbeat_support_deficit", "difficulty_score", "binary_beginner")},
            "result": "초급화 성공" if pick else "이 범위에서는 초급화 실패",
        }
    (res_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n",
                                          encoding="utf-8")

    if a.save_audio:
        import soundfile as sf
        librosa = c30f.legacy._librosa()
        for c, pick in chosen.items():
            sf.write(local_dir / f"{c}_original.wav", audio[c], SR)
            if pick:
                x, _ = make_variant(audio[c], pick["tempo_rate"],
                                    None if pick["kick_db"] == "none" else pick["kick_db"],
                                    pick["perc_gain"], librosa)
                sf.write(local_dir / f"{c}_remix_selected.wav", x * (WAV_PEAK / max(WAV_PEAK, float(np.max(np.abs(x))))), SR)

    kst = timezone(timedelta(hours=9))
    audit = {"run": RUN_NAME, "created_kst": datetime.now(kst).isoformat(timespec="seconds"),
             "python": sys.version.split()[0], "platform": platform.platform(),
             "versions": {p: metadata.version(p) for p in ("numpy", "scipy", "librosa", "numba", "llvmlite",
                                                           "scikit-learn", "xgboost-cpu", "pandas")},
             "model_sha256": MODEL_SHA256, "reference_30s_sha256": sha256_file(REFERENCE_30S),
             "inputs": [{k: v for k, v in i.items() if k != "candidate"} | {"candidate": i["candidate"]}
                        for i in audit_inputs],
             "elapsed_sec": round(time.time() - t_start, 1)}
    (local_dir / "audit_local.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    pub = {k: v for k, v in audit.items() if k != "inputs"}
    pub["inputs"] = [{"candidate": i["candidate"], "license": i["license"]} for i in audit_inputs]
    (res_dir / "run_audit.json").write_text(json.dumps(pub, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["candidates"], ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
