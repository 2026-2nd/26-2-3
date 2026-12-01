"""Acoustic similarity candidates, with Echo Nest predictions kept separate.

Requires real, legally acquired reference clips. This is a retrieval experiment,
not a validated classifier of line-dance suitability. A small reference cohort
is always exposed in the outputs, rather than filled with invented features.
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from extract_features_15 import FEATURES

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SHORT = {
    "tempo_bpm":"Tempo (BPM)", "beat_regularity":"Beat regularity", "onset_density":"Onset density",
    "onset_strength_mean":"Onset strength", "rms_mean":"RMS mean", "rms_std":"RMS SD",
    "low_band_power_ratio":"Low-band power", "spectral_centroid_mean":"Spectral centroid",
    "spectral_bandwidth_mean":"Spectral bandwidth", "spectral_rolloff_mean":"Spectral rolloff",
    "zero_crossing_rate_mean":"Zero-crossing rate", "spectral_flatness_mean":"Spectral flatness",
    "mfcc2_mean":"MFCC2", "percussive_energy_ratio":"Percussive energy", "beat_clarity":"Beat clarity",
}


def main():
    out = ROOT / "results/recommendations"
    out.mkdir(exist_ok=True, parents=True)
    manifest_path = ROOT / "data/external/linedance_audio_manifest.csv"
    features_path = ROOT / "data/processed/linedance_audio/all_audio_features_15.csv"
    if not manifest_path.exists() or not features_path.exists():
        status={"status":"blocked_no_licensed_reference_audio", "selected_count":0,
                "reason":"No real acoustic reference data; do not substitute Spotify descriptors or model predictions for the 15 extracted features"}
        (out / "recommendation_summary.json").write_text(json.dumps(status,indent=2)+"\n")
        raise SystemExit("No licensed reference clips available")
    fma = pd.read_csv(ROOT / "data/processed/modeling_dataset_15.csv")
    splits = pd.read_csv(ROOT / "data/original/data/splits.csv")
    train = fma.merge(splits,on="track_id",validate="one_to_one").query("split == 'train'")
    metadata = pd.read_csv(ROOT / "data/external/fma_candidate_metadata.csv")
    candidate = pd.read_csv(ROOT / "data/processed/candidate_features_15.csv").merge(metadata,on="track_id",validate="one_to_one")
    audit = pd.read_csv(ROOT / "data/processed/feature_extraction_audit.csv")
    candidate = candidate.merge(audit[["track_id","pcm_sha256"]],on="track_id",validate="one_to_one")
    original_meta = pd.read_csv(ROOT / "data/original/data/track_metadata.csv")
    candidate["duplicate_original_pcm"] = candidate.pcm_sha256.isin(original_meta.pcm_sha256)
    candidate["missing_license"] = candidate.license.fillna("").str.strip().eq("")
    candidate["duplicate_candidate_pcm"] = candidate.duplicated("pcm_sha256",keep="first")
    excluded = candidate.loc[candidate[["duplicate_original_pcm","missing_license","duplicate_candidate_pcm"]].any(axis=1)].copy()
    excluded.to_csv(out / "excluded_candidates.csv",index=False)
    candidate = candidate.loc[~candidate.track_id.isin(excluded.track_id)].copy()
    assert not set(candidate.track_id).intersection(fma.track_id)
    assert not set(candidate.artist_id).intersection(original_meta.artist_id)
    refs = pd.read_csv(features_path)
    refs["track_id"] = refs.track_id.astype(str)
    manifest = pd.read_csv(manifest_path)
    manifest["reference_id"] = manifest.reference_id.astype(str)
    refs = refs.merge(manifest,left_on="track_id",right_on="reference_id",validate="one_to_one")
    assert len(refs)>0 and refs[FEATURES].notna().sum(axis=1).ge(13).all()
    bundle = joblib.load(ROOT / "models/final_selected_model.joblib")
    candidate["predicted_echonest_danceability"] = bundle["model"].predict(candidate[bundle["features"]])
    refs["predicted_echonest_danceability"] = bundle["model"].predict(refs[bundle["features"]])
    candidate["prediction_outside_0_1"] = ~candidate.predicted_echonest_danceability.between(0,1)
    refs.to_csv(out / "reference_features_and_predictions.csv",index=False)
    imputer = SimpleImputer(strategy="median").fit(train[FEATURES])
    scaler = RobustScaler().fit(imputer.transform(train[FEATURES]))
    ztrain = scaler.transform(imputer.transform(train[FEATURES]))
    zcand = scaler.transform(imputer.transform(candidate[FEATURES]))
    zref = scaler.transform(imputer.transform(refs[FEATURES]))
    covariance = LedoitWolf().fit(ztrain)
    shap_file = ROOT / "results/modeling/selected_model_shap_importance.csv"
    shap_meta = json.loads((ROOT / "results/modeling/selected_model_shap_meta.json").read_text())
    assert set(shap_meta["features"]) == set(bundle["features"])
    assert shap_meta["family"] == bundle["selection"]["model"]
    importance = pd.read_csv(shap_file).sort_values("mean_absolute_shap",ascending=False)
    importance = importance.loc[importance.feature.isin(bundle["features"])].copy()
    importance["share"] = importance.mean_absolute_shap / importance.mean_absolute_shap.sum()
    k = int(np.searchsorted(importance.share.cumsum(), .8)+1)
    important = importance.iloc[:k].copy()
    cols = [FEATURES.index(f) for f in important.feature]
    weights = important.share.to_numpy(); weights /= weights.sum()
    def distances(z):
        full = cdist(z,zref,metric="mahalanobis",VI=covariance.precision_) / np.sqrt(len(FEATURES))
        major = np.sqrt(np.sum((z[:,None,cols]-zref[None,:,cols])**2 * weights,axis=2))
        return full, major
    ft,mt = distances(ztrain)
    full_scale,major_scale = float(np.median(ft)),float(np.median(mt))
    fc,mc = distances(zcand)
    score = .5*fc/max(full_scale,1e-12)+.5*mc/max(major_scale,1e-12)
    nearest = np.argmin(score,axis=1)
    idx = np.arange(len(candidate))
    candidate["acoustic_distance_score"] = score[idx,nearest]
    candidate["all15_mahalanobis_distance"] = fc[idx,nearest]
    candidate["major_feature_weighted_distance"] = mc[idx,nearest]
    candidate["nearest_reference_id"] = refs.reference_id.iloc[nearest].to_numpy()
    candidate["nearest_reference_song"] = refs.song_title.iloc[nearest].to_numpy()
    candidate["reference_cohort_n"] = len(refs)
    candidate["main_features"] = "|".join(important.feature)
    candidate["recommendation_reason_ko"] = [
        f"후보 집단에서 실제 라인댄스 참조곡 {name}의 중심 30초와 상대적 음향 거리가 작은 편. 15개 음향 특성과 주요 예측 특성을 함께 비교함. 참조 표본 {len(refs)}곡에 한정된 탐색 후보이며 실제 수업 적합도는 미검증."
        for name in candidate.nearest_reference_song]
    candidate["spotify_range_used"] = False
    candidate["score_axis"] = "Echo Nest prediction; not interchangeable with Spotify score"
    candidate["bpm_status"] = np.where(candidate.tempo_bpm.notna(),"measured_automatic_estimate","missing_not_replaced_in_display")
    candidate = candidate.sort_values(["acoustic_distance_score","track_id"]).reset_index(drop=True)
    candidate["rank"] = np.arange(1,len(candidate)+1)
    selected = candidate.drop_duplicates("artist_id").head(20).copy()
    assert len(selected)==20
    selected.to_csv(out / "recommended_20.csv",index=False)
    candidate.to_csv(out / "all_candidate_predictions.csv",index=False)
    important.to_csv(out / "major_features_for_similarity.csv",index=False)
    refs[FEATURES].describe(percentiles=[.1,.25,.5,.75,.9]).T.to_csv(out / "reference_feature_summary.csv")
    train[FEATURES].describe(percentiles=[.1,.25,.5,.75,.9]).T.to_csv(out / "fma_train_feature_summary.csv")
    # Distribution comparisons are deliberately descriptive for small n.
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(11,7.4),layout="constrained")
    y=np.arange(len(FEATURES))
    q=np.quantile(ztrain,[.1,.25,.5,.75,.9],axis=0)
    for i in y:
        ax.plot([q[0,i],q[4,i]],[i,i],color="#cbd5e1",lw=3,solid_capstyle="round")
        ax.plot([q[1,i],q[3,i]],[i,i],color="#64748b",lw=8,solid_capstyle="butt")
    for i,(label,values) in enumerate(zip(refs.song_title,zref)):
        ax.scatter(values,y+(i-(len(refs)-1)/2)*.045,s=27,alpha=.85,label=str(label))
    ax.axvline(0,color="#94a3b8",lw=.8,ls="--")
    ax.set(yticks=y,yticklabels=[SHORT[f] for f in FEATURES],xlabel="Feature minus FMA train median / FMA train IQR",title=f"Measured reference clips (n={len(refs)}); FMA train IQR and 10-90% bars")
    ax.invert_yaxis();ax.legend(fontsize=8,loc="best")
    fig.savefig(ROOT / "figures/12_linedance_acoustic_features.png",dpi=180);plt.close(fig)
    zselected=scaler.transform(imputer.transform(selected[FEATURES]))
    fig,ax=plt.subplots(figsize=(11,7.4),layout="constrained")
    qr=np.quantile(zselected,[.25,.5,.75],axis=0)
    for i in y:ax.plot([qr[0,i],qr[2,i]],[i,i],color="#0d766e",lw=7,alpha=.6)
    ax.scatter(qr[1],y,color="#0d766e",s=25,label="20 candidate medians; bars=IQR")
    for i,(label,values) in enumerate(zip(refs.song_title,zref)):
        ax.scatter(values,y+(i-(len(refs)-1)/2)*.045,s=28,alpha=.85,label=str(label))
    ax.axvline(0,color="#94a3b8",lw=.8,ls="--")
    ax.set(yticks=y,yticklabels=[SHORT[f] for f in FEATURES],xlabel="Feature minus FMA train median / FMA train IQR",title=f"Acoustic retrieval: 20 unseen-artist candidates versus {len(refs)} reference clips")
    ax.invert_yaxis();ax.legend(fontsize=8,loc="best")
    fig.savefig(ROOT / "figures/13_recommendation_acoustic_comparison.png",dpi=180);plt.close(fig)
    state={"status":"exploratory_acoustic_retrieval_complete","selected_count":len(selected),"candidate_count":len(candidate),
           "reference_n":len(refs),"reference_artists":int(refs.artist.nunique()),"reference_songs":refs.song_title.tolist(),
           "prediction_model":bundle["selection"]["model"],"prediction_features":len(bundle["features"]),
           "same_artist_or_track_as_modeling":False,"excluded_total":len(excluded),
           "exact_original_pcm_duplicates_excluded":int(excluded.duplicate_original_pcm.sum()),
           "exact_within_candidate_pcm_duplicates_excluded":int(excluded.duplicate_candidate_pcm.sum()),
           "missing_license_excluded":int(excluded.missing_license.sum()),
           "main_feature_count":k,"main_features":important.feature.tolist(),
           "main_feature_rule":"Smallest cumulative mean absolute validation SHAP set >=80%; salience rule, not a significance test",
           "similarity_rule":"Half train-median-normalized LedoitWolf Mahalanobis distance on all15 robust-scaled features, half train-median-normalized SHAP-weighted RMS distance on majorfeatures; minimum across actual references",
           "all15_distance_training_median":full_scale,"major_distance_training_median":major_scale,
           "spotify_range_applied":False,"danceability_used_for_ranking":False,
           "score_comparability":"Not established. Echo predictions are reported separately and not matched against Spotify IQR.",
           "suitability_validation":"No blinded listening, choreography assessment, or external score calibration; these are audition candidates",
           "cohort_limitation":"Availability-selected acoustic reference cohort is separate from32score-matchedtracks. A tinycohort cannot establish15feature ranges representative of all linedance music.",
           "reference_external_prediction_performance_evaluated":False,
           "reference_external_performance_reason":"No verified paired comparable external scores for the acquired recordings"}
    (out / "recommendation_summary.json").write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(state,ensure_ascii=False,indent=2))
    print(selected[["rank","title","artist","tempo_bpm","predicted_echonest_danceability","acoustic_distance_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
