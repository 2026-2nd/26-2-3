"""FMA Danceability 회귀: RandomForest vs XGBoost + 고정 기준(예측 Danceability > 0.50) '춤추기 좋은 곡' 선별.

실행 이름: rf_xgb_fixed050_v1 (기존 동결 모델 XGBoost B15 결과를 덮어쓰지 않는 별도 실행)
주 선별 기준: 두 모델의 out-of-fold 예측값이 모두 0.50 초과 (V2 잠정 고정 기준).
비교 기준(별도 기록): 0.59, 0.60, 모델별 예측 중앙값(이전 방식). 주 기준과 혼동하지 않는다.

입력 (저장소 루트 기준, Git 미포함 로컬 파일)
  data/processed/modeling_dataset_15.csv   track_id + 15개 특성 + danceability
  data/original/data/splits.csv            기존 아티스트 분리 고정 분할
  data/original/data/track_metadata.csv    artist_id, genre_top (모델 입력 금지, 그룹·집계용)

출력
  02_modeling/regression/results/          공개용 집계표 (곡 식별 정보 없음)
  results/modeling_rf_xgb_fixed050_v1/       곡별 예측·선별 목록 (로컬 전용, .gitignore)
  models/rf_xgb_fixed050_v1/                 최종 모델 .joblib (로컬 전용, .gitignore)

실행 (저장소 루트에서)
  python 02_modeling/regression/train_rf_xgb_fixed050.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from scipy.stats import loguniform, randint, spearmanr, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN_NAME = "rf_xgb_fixed050_v1"
THRESHOLD = 0.50                 # 주 선별 기준: 예측 Danceability > 0.50 (연산자 ">")
COMPARE_THRESHOLDS = [0.59, 0.60]  # 민감도 비교 기준 (EDA danceability_threshold_analysis)
SEED = 42
TARGET = "danceability"
# docs/CONTRACTS.md 의 고정 특성 순서
FEATURES_15 = [
    "tempo_bpm", "beat_regularity", "onset_density", "onset_strength_mean", "rms_mean",
    "rms_std", "low_band_power_ratio", "spectral_centroid_mean", "spectral_bandwidth_mean",
    "spectral_rolloff_mean", "zero_crossing_rate_mean", "spectral_flatness_mean",
    "mfcc2_mean", "percussive_energy_ratio", "beat_clarity",
]
# EDA 권고: BPM·규칙성 결측 여부에 정보가 있을 수 있으므로 표시 변수 추가 (0으로 채우지 않음)
MISSING_FLAGS = {"tempo_missing": "tempo_bpm", "regularity_missing": "beat_regularity"}
FEATURES = FEATURES_15 + list(MISSING_FLAGS)
MODEL_NAMES = ["RandomForest", "XGBoost"]
BASELINE_NAMES = ["Median(기준선)", "Ridge(선형 기준선)"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p) -> dict:
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": r2_score(y, p),
        "Spearman": spearmanr(y, p).statistic if np.ptp(np.asarray(p)) > 1e-12 else np.nan,  # 상수 예측(기준선)은 정의 안 됨
    }


def load(dataset: Path, splits: Path, metadata: Path) -> pd.DataFrame:
    d = (pd.read_csv(dataset)
         .merge(pd.read_csv(splits), on="track_id", validate="one_to_one")
         .merge(pd.read_csv(metadata)[["track_id", "artist_id", "genre_top"]],
                on="track_id", how="left", validate="one_to_one"))
    missing_cols = [c for c in FEATURES_15 + [TARGET] if c not in d.columns]
    if missing_cols:
        raise ValueError(f"입력에 없는 열: {missing_cols}")
    for flag, src in MISSING_FLAGS.items():
        d[flag] = d[src].isna().astype(int)
    return d


def build_searches(n_iter: int, jobs: int):
    rf = make_pipeline(SimpleImputer(strategy="median"),            # Train(fold)에서만 중앙값 적합
                       RandomForestRegressor(random_state=SEED, n_jobs=jobs))
    rf_space = {
        "randomforestregressor__n_estimators": randint(200, 500),
        "randomforestregressor__max_depth": [None, 8, 12, 16, 24],
        "randomforestregressor__min_samples_leaf": randint(1, 12),
        "randomforestregressor__max_features": [0.33, 0.5, 0.7, 1.0],
    }
    xgb = XGBRegressor(objective="reg:squarederror", tree_method="hist",   # 결측은 기본 분기
                       random_state=SEED, n_jobs=jobs)
    xgb_space = {
        "n_estimators": randint(200, 1200),
        "learning_rate": loguniform(0.01, 0.15),
        "max_depth": randint(2, 8),
        "min_child_weight": randint(1, 15),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(0.1, 20),
    }
    return {"RandomForest": (rf, rf_space), "XGBoost": (xgb, xgb_space)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/processed/modeling_dataset_15.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "data/original/data/splits.csv")
    ap.add_argument("--metadata", type=Path, default=ROOT / "data/original/data/track_metadata.csv")
    ap.add_argument("--n-iter", type=int, default=20, help="RandomizedSearchCV 시도 수 (모델별)")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()

    res_dir = HERE / "results"
    local_dir = ROOT / "results" / f"modeling_{RUN_NAME}"
    model_dir = ROOT / "models" / RUN_NAME
    for p in (res_dir, local_dir, model_dir):
        p.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---------- 1. 데이터 · 고정 분할 ----------
    data = load(a.dataset, a.splits, a.metadata)
    train = data[data.split == "train"].reset_index(drop=True)
    valid = data[data.split == "validation"].reset_index(drop=True)
    test = data[data.split == "test"].reset_index(drop=True)
    overlap = {
        "train_validation": len(set(train.artist_id) & set(valid.artist_id)),
        "train_test": len(set(train.artist_id) & set(test.artist_id)),
        "validation_test": len(set(valid.artist_id) & set(test.artist_id)),
    }
    print("rows:", len(train), len(valid), len(test), "| artist overlap:", overlap)

    # ---------- 2. Train 내부 GroupKFold(artist) 하이퍼파라미터 탐색 ----------
    gkf = GroupKFold(n_splits=5)
    X_tr, y_tr, g_tr = train[FEATURES], train[TARGET], train["artist_id"]
    searches, search_logs = {}, []
    for name, (est, space) in build_searches(a.n_iter, a.jobs).items():
        t0 = time.time()
        s = RandomizedSearchCV(est, space, n_iter=a.n_iter, cv=gkf, random_state=SEED,
                               scoring="neg_root_mean_squared_error", n_jobs=1, refit=True)
        s.fit(X_tr, y_tr, groups=g_tr)
        searches[name] = s
        cv = pd.DataFrame(s.cv_results_)
        params = cv["params"].apply(pd.Series)
        params.columns = [c.replace("randomforestregressor__", "") for c in params.columns]
        log = pd.concat([params, pd.DataFrame({
            "cv_rmse_mean": -cv["mean_test_score"], "cv_rmse_std": cv["std_test_score"],
            "rank": cv["rank_test_score"]})], axis=1)
        log.insert(0, "model", name)
        search_logs.append(log)
        print(f"{name}: CV RMSE={-s.best_score_:.4f} ({time.time() - t0:.0f}s) best={s.best_params_}")
    pd.concat(search_logs, ignore_index=True).round(6).to_csv(
        res_dir / "hyperparameter_search.csv", index=False, encoding="utf-8-sig")

    baselines = {
        "Median(기준선)": DummyRegressor(strategy="median"),
        "Ridge(선형 기준선)": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         RidgeCV(alphas=np.logspace(-3, 3, 25))),
    }
    for b in baselines.values():
        b.fit(X_tr, y_tr)
    dev_models = {**baselines, **{k: v.best_estimator_ for k, v in searches.items()}}

    # ---------- 3. Train / Validation 성능 (모델 선택·과적합 확인용) ----------
    rows = []
    for name, m in dev_models.items():
        for split_name, df in [("train", train), ("validation", valid)]:
            rows.append({"model": name, "split": split_name, "n": len(df),
                         **metrics(df[TARGET], m.predict(df[FEATURES]))})
    dev_table = pd.DataFrame(rows).round(4)
    dev_table[dev_table.split == "validation"].drop(columns="split").to_csv(
        res_dir / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n[Validation]\n", dev_table[dev_table.split == "validation"].to_string(index=False))

    # XGBoost 학습 곡선: 부스팅 라운드별 Train/Validation RMSE (과적합 확인)
    xgb_curve = clone(searches["XGBoost"].best_estimator_).set_params(eval_metric="rmse")
    xgb_curve.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (valid[FEATURES], valid[TARGET])], verbose=False)
    ev = xgb_curve.evals_result()
    pd.DataFrame({"round": np.arange(1, len(ev["validation_0"]["rmse"]) + 1),
                  "train_rmse": ev["validation_0"]["rmse"],
                  "validation_rmse": ev["validation_1"]["rmse"]}).round(6).to_csv(
        res_dir / "xgb_learning_curve.csv", index=False, encoding="utf-8-sig")

    # RandomForest 트리 수별 Validation RMSE (warm_start)
    rf_best = searches["RandomForest"].best_estimator_
    imp = SimpleImputer(strategy="median").fit(X_tr)
    rf_steps = clone(rf_best.named_steps["randomforestregressor"]).set_params(warm_start=True)
    rf_curve = []
    for n in [25, 50, 100, 200, 300, rf_steps.get_params()["n_estimators"]]:
        rf_steps.set_params(n_estimators=n).fit(imp.transform(X_tr), y_tr)
        rf_curve.append({"n_estimators": n,
                         "train_rmse": np.sqrt(mean_squared_error(y_tr, rf_steps.predict(imp.transform(X_tr)))),
                         "validation_rmse": np.sqrt(mean_squared_error(
                             valid[TARGET], rf_steps.predict(imp.transform(valid[FEATURES]))))})
    pd.DataFrame(rf_curve).drop_duplicates("n_estimators").round(6).to_csv(
        res_dir / "rf_learning_curve.csv", index=False, encoding="utf-8-sig")

    # ---------- 4. Train+Validation 재학습 → Test 1회 평가 ----------
    trval = pd.concat([train, valid], ignore_index=True)
    final, test_rows = {}, []
    test_pred = test[["track_id", "artist_id", "genre_top", TARGET]].copy()
    for name, m in dev_models.items():
        fm = clone(m).fit(trval[FEATURES], trval[TARGET])
        final[name] = fm
        p = fm.predict(test[FEATURES])
        test_pred[f"pred_{name}"] = p
        test_rows.append({"model": name, "n": len(test), **metrics(test[TARGET], p)})
        dev_table = pd.concat([dev_table, pd.DataFrame([{
            "model": name, "split": "train+validation(refit)", "n": len(trval),
            **metrics(trval[TARGET], fm.predict(trval[FEATURES]))}])], ignore_index=True)
    test_table = pd.DataFrame(test_rows).round(4)
    test_table.to_csv(res_dir / "test_metrics.csv", index=False, encoding="utf-8-sig")
    dev_table = pd.concat([dev_table, test_table.assign(split="test")], ignore_index=True).round(4)
    dev_table.to_csv(res_dir / "split_metrics_overfitting.csv", index=False, encoding="utf-8-sig")
    print("\n[Test]\n", test_table.to_string(index=False))

    # Test: '예측 > 0.50' 판정이 실제 'Echo Nest 원점수 > 0.50'과 일치하는 정도
    cls_rows = []
    for name in MODEL_NAMES:
        pred_hi = test_pred[f"pred_{name}"] > THRESHOLD
        true_hi = test[TARGET] > THRESHOLD
        tp = int((pred_hi & true_hi).sum()); fp = int((pred_hi & ~true_hi).sum())
        fn = int((~pred_hi & true_hi).sum()); tn = int((~pred_hi & ~true_hi).sum())
        cls_rows.append({"model": name, "threshold": THRESHOLD,
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                         "accuracy": (tp + tn) / len(test), "precision": tp / (tp + fp),
                         "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
                         "n_pred_pass": int(pred_hi.sum()), "n_true_pass": int(true_hi.sum())})
    cls_table = pd.DataFrame(cls_rows).round(4)
    cls_table.to_csv(res_dir / "test_threshold050_classification.csv", index=False, encoding="utf-8-sig")
    # 0.50 부근 절대오차 (EDA 권고: 기준 부근에서 판정이 뒤집힐 수 있음)
    near = test_pred[(test_pred[TARGET] - THRESHOLD).abs() <= 0.05]
    pd.DataFrame([{"model": n, "n_true_within_0.05": len(near),
                   "MAE_near_threshold": mean_absolute_error(near[TARGET], near[f"pred_{n}"])}
                  for n in MODEL_NAMES]).round(4).to_csv(
        res_dir / "test_near_threshold_error.csv", index=False, encoding="utf-8-sig")
    print("\n[Test > 0.50 판정]\n", cls_table.to_string(index=False))

    # 장르별 Test 오차
    genre_err = []
    for name in MODEL_NAMES:
        e = test_pred.assign(err=test_pred[f"pred_{name}"] - test_pred[TARGET])
        g = e.groupby("genre_top").agg(n=("err", "size"), bias=("err", "mean"),
                                       mae=("err", lambda x: np.abs(x).mean()))
        genre_err.append(g.assign(model=name).reset_index())
    pd.concat(genre_err).round(4).to_csv(res_dir / "test_genre_errors.csv", index=False, encoding="utf-8-sig")

    imp_table = pd.DataFrame({
        "feature": FEATURES,
        "RandomForest": final["RandomForest"].named_steps["randomforestregressor"].feature_importances_,
        "XGBoost": final["XGBoost"].feature_importances_,
    }).sort_values("XGBoost", ascending=False).round(4)
    imp_table.to_csv(res_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")

    # ---------- 5. 전체 5,258곡 OOF 예측 → 두 모델 모두 예측 > 0.50 = '춤추기 좋은 곡' ----------
    # 학습에 사용한 곡을 그대로 예측하지 않도록 artist 기준 5-fold out-of-fold 예측 사용
    allp = data[["track_id", "artist_id", "genre_top", "split", TARGET]].copy()
    for name in MODEL_NAMES:
        allp[f"pred_{name}"] = cross_val_predict(
            clone(searches[name].best_estimator_), data[FEATURES], data[TARGET],
            groups=data["artist_id"], cv=GroupKFold(n_splits=5))
    med = {n: float(allp[f"pred_{n}"].median()) for n in MODEL_NAMES}
    for n in MODEL_NAMES:
        allp[f"top_{n}"] = allp[f"pred_{n}"] > THRESHOLD
    allp["top_both"] = allp["top_RandomForest"] & allp["top_XGBoost"]
    allp["pred_mean"] = allp[[f"pred_{n}" for n in MODEL_NAMES]].mean(axis=1)
    allp["true_top"] = allp[TARGET] > THRESHOLD

    # 기준 민감도 (주 기준 0.50 과 비교 기준을 같은 표에 구분해 기록)
    sens = []
    rules = [("fixed", THRESHOLD, "주 기준")] + [("fixed", t, "비교 기준") for t in COMPARE_THRESHOLDS] \
        + [("model_median", None, "비교 기준(이전 v1 중앙값 방식)")]
    for kind, t, role in rules:
        thr = {n: (t if kind == "fixed" else med[n]) for n in MODEL_NAMES}
        sel = (allp["pred_RandomForest"] > thr["RandomForest"]) & (allp["pred_XGBoost"] > thr["XGBoost"])
        true_thr = t if kind == "fixed" else allp[TARGET].median()
        truth = allp[TARGET] > true_thr
        sens.append({"rule": f"> {t:.2f}" if kind == "fixed" else "> 모델별 예측 중앙값", "role": role,
                     "thr_RF": thr["RandomForest"], "thr_XGB": thr["XGBoost"],
                     "n_selected_both": int(sel.sum()), "share": sel.mean(),
                     "n_true_pass": int(truth.sum()),
                     "precision_vs_true": (sel & truth).sum() / max(sel.sum(), 1),
                     "recall_vs_true": (sel & truth).sum() / max(truth.sum(), 1)})
    pd.DataFrame(sens).round(4).to_csv(res_dir / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")

    oof_table = pd.DataFrame([{"model": n, "n": len(allp), **metrics(allp[TARGET], allp[f"pred_{n}"])}
                              for n in MODEL_NAMES]).round(4)
    oof_table.to_csv(res_dir / "oof_metrics_all.csv", index=False, encoding="utf-8-sig")
    hist_edges = np.linspace(0, 1, 41)
    pd.DataFrame({"bin_left": hist_edges[:-1], "bin_right": hist_edges[1:],
                  **{f"count_{n}": np.histogram(allp[f"pred_{n}"], bins=hist_edges)[0] for n in MODEL_NAMES}}
                 ).round(4).to_csv(res_dir / "oof_prediction_histogram.csv", index=False, encoding="utf-8-sig")
    genre_top = (allp.groupby("genre_top")
                 .agg(n=("track_id", "size"), top_both=("top_both", "sum"), true_top=("true_top", "sum"))
                 .assign(top_both_rate=lambda d: (d.top_both / d.n).round(3),
                         true_top_rate=lambda d: (d.true_top / d.n).round(3))
                 .sort_values("top_both_rate", ascending=False))
    genre_top.to_csv(res_dir / "genre_top_rates.csv", encoding="utf-8-sig")
    cross = pd.crosstab(allp["top_both"], allp["true_top"]).rename_axis(
        index="pred_top_both", columns="true_top")
    cross.to_csv(res_dir / "oof_top_both_vs_true_top.csv", encoding="utf-8-sig")

    # 곡별 자료·모델: 로컬 전용
    allp.to_csv(local_dir / "all_predictions_oof.csv", index=False, encoding="utf-8-sig")
    allp[allp.top_both].sort_values("pred_mean", ascending=False).to_csv(
        local_dir / "danceable_songs_top_both.csv", index=False, encoding="utf-8-sig")
    test_pred.to_csv(local_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    for n in MODEL_NAMES:
        joblib.dump({"model": final[n], "features": FEATURES, "run": RUN_NAME},
                    model_dir / f"{n}_final.joblib", compress=3)

    summary = {
        "run": RUN_NAME, "seed": SEED, "n_total": len(allp),
        "split_rows": {"train": len(train), "validation": len(valid), "test": len(test)},
        "artist_overlap": overlap,
        "features": FEATURES, "target": TARGET,
        "selection_rule": f"RF·XGB 모두 OOF 예측 Danceability > {THRESHOLD:.2f} (top_both)",
        "threshold": THRESHOLD, "compare_thresholds": COMPARE_THRESHOLDS,
        "median_pred_reference_only": med,
        "n_top": {n: int(allp[f"top_{n}"].sum()) for n in MODEL_NAMES},
        "n_top_both": int(allp.top_both.sum()),
        "top_both_true_top_share": round(float(allp.loc[allp.top_both, "true_top"].mean()), 4),
        "n_true_pass": int(allp.true_top.sum()),
        "true_median": round(float(allp[TARGET].median()), 4),
        "cv_rmse_best": {k: round(-s.best_score_, 4) for k, s in searches.items()},
        "best_params": {k: {p.replace("randomforestregressor__", ""): (v.item() if hasattr(v, "item") else v)
                            for p, v in s.best_params_.items()} for k, s in searches.items()},
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    kst = timezone(timedelta(hours=9))
    audit = {
        "run": RUN_NAME, "created_kst": datetime.now(kst).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "joblib": joblib.__version__},
        "inputs_sha256": {"dataset": sha256(a.dataset), "splits": sha256(a.splits), "metadata": sha256(a.metadata)},
        "n_iter": a.n_iter, "cv": "GroupKFold(5, groups=artist_id) on Train",
        "search_scoring": "neg_root_mean_squared_error",
        "imputation_fit": "Train fold only (RF/Ridge pipeline); XGBoost native missing",
        "test_evaluated_once_after_refit_on_train_validation": True,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    (res_dir / "run_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n", json.dumps(summary, ensure_ascii=False, indent=1))
    print("public results ->", res_dir.relative_to(ROOT))
    print("local-only     ->", local_dir.relative_to(ROOT), "|", model_dir.relative_to(ROOT))


if __name__ == "__main__":
    main()
