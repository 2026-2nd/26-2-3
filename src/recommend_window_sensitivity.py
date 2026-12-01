"""One-song excerpt sensitivity of a completed acoustic retrieval case study.

Never fits or selects a Danceability model. Reuses final predictions, canonical
validation SHAP weights, the exact candidate cohort and FMA-train preprocessing.
The main analysis also freezes the center30 distance normalization constants.
A second diagnostic reruns the reference-dependent train-median normalization.
Neither ranking replaces the already saved main center30 recommendations.
"""
from __future__ import annotations
import hashlib, json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recommend import FEATURES, ROOT, SHORT


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    main_out = ROOT / "results/recommendations"
    out = ROOT / "results/recommendation_window_sensitivity"
    required = {
        "final_model": ROOT / "models/final_selected_model.joblib",
        "main_predictions": main_out / "all_candidate_predictions.csv",
        "main_selected20": main_out / "recommended_20.csv",
        "main_summary": main_out / "recommendation_summary.json",
        "main_major_features": main_out / "major_features_for_similarity.csv",
        "canonical_shap_importance": ROOT / "results/modeling/selected_model_shap_importance.csv",
        "canonical_shap_meta": ROOT / "results/modeling/selected_model_shap_meta.json",
        "center30_features": ROOT / "data/processed/linedance_audio/all_audio_features_15.csv",
        "first30_features": ROOT / "data/processed/linedance_audio_first30/all_audio_features_15.csv",
        "modeling_features": ROOT / "data/processed/modeling_dataset_15.csv",
        "splits": ROOT / "data/original/data/splits.csv",
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        raise SystemExit("Run final model selection and src/recommend.py first; missing: " + "; ".join(missing))
    before = {name:digest(path) for name,path in required.items()}
    bundle = joblib.load(required["final_model"])
    main_summary = json.loads(required["main_summary"].read_text())
    assert main_summary["status"] == "exploratory_acoustic_retrieval_complete"
    center = pd.read_csv(required["center30_features"])
    first = pd.read_csv(required["first30_features"])
    center.track_id = center.track_id.astype(str)
    first.track_id = first.track_id.astype(str)
    assert center.track_id.is_unique and first.track_id.is_unique
    assert len(center) == len(first) == 1, "This diagnostic was specified for the one-song reference case"
    assert set(center.track_id) == set(first.track_id), "The two windows must refer to the same recording"
    first = first.set_index("track_id").loc[center.track_id].reset_index()
    candidates = pd.read_csv(required["main_predictions"])
    selected_center = pd.read_csv(required["main_selected20"])
    assert len(candidates) == 498 and candidates.track_id.is_unique
    assert candidates.artist_id.is_unique, "Keep the same one-track-per-artist pool"
    assert len(selected_center) == 20
    fma = pd.read_csv(required["modeling_features"])
    splits = pd.read_csv(required["splits"])
    train = fma.merge(splits,on="track_id",validate="one_to_one").query("split == 'train'")
    assert len(train) == 3678
    # This is preprocessing fitting on Train only, not predictive model training.
    imputer = SimpleImputer(strategy="median").fit(train[FEATURES])
    scaler = RobustScaler().fit(imputer.transform(train[FEATURES]))
    ztrain = scaler.transform(imputer.transform(train[FEATURES]))
    zcandidate = scaler.transform(imputer.transform(candidates[FEATURES]))
    zcenter = scaler.transform(imputer.transform(center[FEATURES]))
    zfirst = scaler.transform(imputer.transform(first[FEATURES]))
    covariance = LedoitWolf().fit(ztrain)
    shap_meta = json.loads(required["canonical_shap_meta"].read_text())
    assert set(shap_meta["features"]) == set(bundle["features"])
    assert shap_meta["family"] == bundle["selection"]["model"]
    importance = pd.read_csv(required["canonical_shap_importance"]).sort_values("mean_absolute_shap",ascending=False)
    importance = importance.loc[importance.feature.isin(bundle["features"])].copy()
    importance["share"] = importance.mean_absolute_shap / importance.mean_absolute_shap.sum()
    k = int(np.searchsorted(importance.share.cumsum(),.8)+1)
    important = importance.iloc[:k].copy()
    major_names = important.feature.tolist()
    assert major_names == pd.read_csv(required["main_major_features"]).feature.tolist()
    assert major_names == main_summary["main_features"]
    cols = [FEATURES.index(f) for f in major_names]
    weights = important.share.to_numpy().copy()
    weights /= weights.sum()

    def distances(z,zref):
        full = cdist(z,zref,metric="mahalanobis",VI=covariance.precision_) / np.sqrt(len(FEATURES))
        major = np.sqrt(np.sum((z[:,None,cols]-zref[None,:,cols])**2 * weights,axis=2))
        return full,major

    full_center_train, major_center_train = distances(ztrain,zcenter)
    full_scale = float(np.median(full_center_train))
    major_scale = float(np.median(major_center_train))
    np.testing.assert_allclose(full_scale,main_summary["all15_distance_training_median"],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(major_scale,main_summary["major_distance_training_median"],rtol=1e-10,atol=1e-12)
    full_center,major_center = distances(zcandidate,zcenter)
    center_scores = .5*full_center/max(full_scale,1e-12) + .5*major_center/max(major_scale,1e-12)
    center_recomputed = np.min(center_scores,axis=1)
    max_center_difference = float(np.max(np.abs(center_recomputed-candidates.acoustic_distance_score.to_numpy())))
    np.testing.assert_allclose(center_recomputed,candidates.acoustic_distance_score,rtol=1e-9,atol=1e-10)
    full_first,major_first = distances(zcandidate,zfirst)
    full_first_train,major_first_train = distances(ztrain,zfirst)
    first_full_scale = float(np.median(full_first_train))
    first_major_scale = float(np.median(major_first_train))
    center_ids = set(selected_center.track_id)
    rows=[]
    out.mkdir(parents=True,exist_ok=True)
    rank_comparison = candidates[["track_id","title","artist","rank","acoustic_distance_score","predicted_echonest_danceability"]].rename(
        columns={"rank":"center30_rank","acoustic_distance_score":"center30_acoustic_distance_score"}).copy()
    method_tables={}
    settings=[
        ("fixed_center30_normalization",full_scale,major_scale),
        ("reference_specific_normalization",first_full_scale,first_major_scale),
    ]
    for method, fs, ms in settings:
        score = np.min(.5*full_first/max(fs,1e-12)+.5*major_first/max(ms,1e-12),axis=1)
        ranked = candidates.copy()
        ranked["center30_rank"] = ranked["rank"]
        ranked["center30_acoustic_distance_score"] = ranked["acoustic_distance_score"]
        ranked["acoustic_distance_score"] = score
        ranked["all15_mahalanobis_distance"] = full_first[:,0]
        ranked["major_feature_weighted_distance"] = major_first[:,0]
        ranked["window"] = "first30"
        ranked["normalization_policy"] = method
        ranked["analysis_role"] = "one_recording_window_sensitivity_only_not_final_recommendation_selection"
        ranked["recommendation_reason_ko"] = "동일 참조 녹음의 첫 30초를 사용한 구간 민감도 진단 후보. 중앙 30초를 사용한 최종 추천 목록을 대체하지 않음."
        ranked = ranked.sort_values(["acoustic_distance_score","track_id"]).reset_index(drop=True)
        ranked["rank"] = np.arange(1,len(ranked)+1)
        top = ranked.drop_duplicates("artist_id").head(20).copy()
        ids = set(top.track_id)
        overlap = len(center_ids & ids)
        joined = candidates[["track_id","rank"]].merge(ranked[["track_id","rank"]],on="track_id",suffixes=("_center","_first"),validate="one_to_one")
        rho = float(spearmanr(joined.rank_center,joined.rank_first).statistic)
        rows.append(dict(method=method,reference_recordings=1,candidate_count=len(ranked),selected_per_window=20,
                         top20_overlap_count=overlap,top20_overlap_fraction=overlap/20,
                         top20_union_count=len(center_ids|ids),top20_jaccard=overlap/len(center_ids|ids),
                         all_candidate_rank_spearman=rho,
                         median_absolute_rank_change=float(np.median(np.abs(joined.rank_first-joined.rank_center))),
                         maximum_absolute_rank_change=int(np.max(np.abs(joined.rank_first-joined.rank_center))),
                         all15_training_distance_normalizer=fs,major_training_distance_normalizer=ms))
        ranked.to_csv(out / f"first30_all_candidates_{method}.csv",index=False)
        top.to_csv(out / f"first30_top20_{method}.csv",index=False)
        rank_comparison = rank_comparison.merge(ranked[["track_id","rank","acoustic_distance_score"]].rename(
            columns={"rank":f"first30_rank_{method}","acoustic_distance_score":f"first30_score_{method}"}),on="track_id",validate="one_to_one")
        method_tables[method] = ranked
    comparison=pd.DataFrame(rows)
    comparison.to_csv(out / "window_ranking_metrics.csv",index=False)
    rank_comparison.to_csv(out / "candidate_rank_comparison.csv",index=False)
    feature_rows=[]
    for i,feature in enumerate(FEATURES):
        center_value=float(center.iloc[0][feature]);first_value=float(first.iloc[0][feature])
        feature_rows.append(dict(reference_id=center.track_id.iloc[0],feature=feature,
                                 center30_value=center_value,first30_value=first_value,
                                 first30_minus_center30=first_value-center_value,
                                 fma_train_median=float(scaler.center_[i]),fma_train_robust_scale=float(scaler.scale_[i]),
                                 first30_minus_center30_in_train_scale=float(zfirst[0,i]-zcenter[0,i]),
                                 in_canonical_major_feature_set=feature in major_names))
    feature_diff=pd.DataFrame(feature_rows)
    feature_diff.to_csv(out / "reference_15_feature_window_differences.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(13,6.8),layout="constrained")
    y=np.arange(len(FEATURES));delta=feature_diff.first30_minus_center30_in_train_scale.to_numpy()
    axes[0].barh(y,delta,color=np.where(delta>=0,"#0d766e","#b45309"),height=.65)
    axes[0].set(yticks=y,yticklabels=[SHORT[f] for f in FEATURES],xlabel="First30 minus center30 / FMA-train robust scale",title="Same recording; two measured excerpts")
    axes[0].axvline(0,color="#94a3b8",lw=1);axes[0].invert_yaxis()
    primary=method_tables["fixed_center30_normalization"]
    plot=candidates[["track_id","rank"]].merge(primary[["track_id","rank"]],on="track_id",suffixes=("_center","_first"))
    common=(plot.rank_center<=20)&(plot.rank_first<=20)
    center_only=(plot.rank_center<=20)&~common
    first_only=(plot.rank_first<=20)&~common
    rest=~(common|center_only|first_only)
    for mask,label,color,size in [(rest,"Other candidates","#cbd5e1",12),(center_only,"Center30 top20 only","#b45309",32),(first_only,"First30 top20 only","#2563eb",32),(common,"Top20 in both windows","#0d766e",36)]:
        if mask.any():axes[1].scatter(plot.loc[mask,"rank_center"],plot.loc[mask,"rank_first"],label=label,color=color,s=size,alpha=.8,linewidths=0)
    axes[1].plot([1,len(plot)],[1,len(plot)],ls="--",lw=.8,color="#64748b")
    primary_metrics=rows[0]
    axes[1].set(xlabel="Center30 rank (lower is closer)",ylabel="First30 rank (lower is closer)",
                title=f"Top20 overlap {primary_metrics['top20_overlap_count']}/20; rank rho {primary_metrics['all_candidate_rank_spearman']:.3f}")
    axes[1].legend(fontsize=8,loc="best")
    fig.suptitle("Reference-window sensitivity diagnostic (one song; no suitability inference)",fontsize=13)
    fig.savefig(ROOT / "figures/recommendation_window_sensitivity.png",dpi=180)
    plt.close(fig)
    after={name:digest(path) for name,path in required.items()}
    assert before == after, "An upstream artifact changed while sensitivity analysis was running"
    state={"status":"completed_one_recording_diagnostic","completed_at_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
           "reference_recordings":1,"reference_ids":center.track_id.tolist(),"candidate_count":len(candidates),
           "primary_method":"fixed_center30_normalization","secondary_method":"reference_specific_normalization",
           "primary_interpretation":"Only reference excerpt changes; center30 train-derived distance constants and all fitted Train preprocessing/covariance/SHAP weights are held fixed",
           "secondary_interpretation":"Same retrieval formula with train-to-first30 median distance normalizers recomputed; no predictive model fitting",
           "model_retrained":False,"model_reselected":False,"model_predictions_recomputed":False,
           "main_recommendation_files_modified":False,"used_to_select_final_recommendations":False,
           "canonical_major_features":major_names,"canonical_major_weights":weights.tolist(),
           "center30_score_reproduction_max_abs_error":max_center_difference,
           "rank_correlation_population":"All same498 candidates; descriptive rank Spearman, no p-value or causal inference",
           "limitation":"One reference recording and two excerpts; cannot estimate population window sensitivity or line-dance recommendation validity",
           "main_center30_top20_track_ids":selected_center.track_id.astype(int).tolist(),
           "metrics":rows,"input_sha256":before}
    (out / "window_sensitivity_summary.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    print(comparison.to_string(index=False))
    print("Center30 score reproduction max absolute error",max_center_difference)


if __name__ == "__main__": main()
