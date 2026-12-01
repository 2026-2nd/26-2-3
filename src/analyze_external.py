"""Analyse real Spotify scores of independently collected line-dance songs.

The reference collection is not a labelled non-line-dance control population.
No regression predictions enter these distribution tests.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collect_spotify import normalize

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def summary(x):
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, [.1, .25, .5, .75, .9])
    return dict(n=len(x), mean=float(x.mean()), median=float(q[2]), minimum=float(x.min()), maximum=float(x.max()),
                sample_std=float(x.std(ddof=1)), sample_variance=float(x.var(ddof=1)),
                q1=float(q[1]), q3=float(q[3]), iqr=float(q[3]-q[1]), p10=float(q[0]), p90=float(q[4]))


def holm(ps):
    ps = np.array(ps, float)
    order = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(ps[order] * (len(ps)-np.arange(len(ps)))))
    out = np.empty(len(ps))
    out[order] = adjusted
    return out


def compare(a, b, comparison):
    a, b = np.asarray(a, float), np.asarray(b, float)
    levene = stats.levene(a, b, center="median")
    ks = stats.ks_2samp(a, b, alternative="two-sided", method="auto")
    mw = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    tests = [
        dict(test="Brown-Forsythe (median-centered Levene)", statistic=levene.statistic, p_value=levene.pvalue,
             effect_name="variance_ratio_line_over_reference", effect=float(a.var(ddof=1)/b.var(ddof=1))),
        dict(test="Kolmogorov-Smirnov", statistic=ks.statistic, p_value=ks.pvalue,
             effect_name="KS_D", effect=ks.statistic),
        dict(test="Mann-Whitney U", statistic=mw.statistic, p_value=mw.pvalue,
             effect_name="rank_biserial_line_higher_positive", effect=2*mw.statistic/(len(a)*len(b))-1),
    ]
    for t, adjusted in zip(tests, holm([r["p_value"] for r in tests])):
        t.update(comparison=comparison, n_line=len(a), n_reference=len(b), p_holm=float(adjusted),
                 iid_assumption_limitation="Artist and curator dependence; convenience sampling; exploratory inferential evidence")
    return tests


def add_keys(d):
    d = d.copy()
    d["artist_key"] = d.artists.map(normalize)
    d["title_key"] = d.track_name.map(normalize)
    d["recording_key"] = d.artist_key + "|" + d.title_key
    d["primary_artist"] = d.artists.str.split(";").str[0].map(normalize)
    return d


def cluster_intervals(line, reference, repetitions=5000):
    rng = np.random.default_rng(SEED)
    groups = [g.danceability.to_numpy() for _, g in line.groupby("primary_artist", sort=True)]
    refvar = reference.danceability.var(ddof=1)
    rows = []
    for _ in range(repetitions):
        x = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        s = summary(x)
        rows.append([s["mean"], s["median"], s["iqr"], s["sample_variance"]/refvar, s["q1"], s["q3"]])
    vals = np.asarray(rows)
    point = summary(line.danceability)
    estimates = [point["mean"], point["median"], point["iqr"], point["sample_variance"]/refvar, point["q1"], point["q3"]]
    return pd.DataFrame([
        dict(statistic=name, estimate=float(estimate), ci95_low=float(np.quantile(vals[:,i], .025)),
             ci95_high=float(np.quantile(vals[:,i], .975)), method="Primary-artist cluster percentile bootstrap; fixed reference collection", repetitions=repetitions,
             n_artist_clusters=len(groups), note="Conditional on three observed source curators; does not model curator-selection uncertainty")
        for i, (name, estimate) in enumerate(zip(["mean", "median", "iqr", "variance_ratio", "q1", "q3"], estimates))
    ])


def genre_controls(line, reference, count=5):
    # Selection uses recorded genre and popularity only, never danceability.
    rng = np.random.default_rng(SEED)
    used = set()
    rows = []
    excluded_artists = set(line.primary_artist)
    pool = reference.loc[~reference.primary_artist.isin(excluded_artists)].copy()
    for row in line.sort_values("track_id").itertuples():
        genres = set(str(row.all_genres).split(";"))
        available = pool.loc[~pool.track_id.isin(used)].copy()
        eligible = available.loc[available.all_genres.map(lambda x: bool(genres.intersection(str(x).split(";"))))].copy()
        if len(eligible) < count:
            raise ValueError(f"Insufficient same-genre controls for {row.track_id}")
        eligible["pop_distance"] = (eligible.popularity-float(row.popularity)).abs()
        eligible["random_tie"] = rng.random(len(eligible))
        chosen = eligible.sort_values(["pop_distance", "random_tie"]).head(count).copy()
        chosen["matched_line_track_id"] = row.track_id
        chosen["matched_on"] = "any shared dataset genre; nearest popularity; seeded tie break; no line artists"
        used.update(chosen.track_id)
        rows.append(chosen)
    return pd.concat(rows, ignore_index=True)


def main():
    ext = ROOT / "data/external"
    out = ROOT / "results/external"
    figdir = ROOT / "figures"
    out.mkdir(exist_ok=True, parents=True)
    rawids = add_keys(pd.read_csv(ext / "spotify_unique_ids.csv"))
    units = add_keys(pd.read_csv(ext / "spotify_recording_units.csv"))
    line = add_keys(pd.read_csv(ext / "linedance_matches.csv"))
    sensitivity = add_keys(pd.read_csv(ext / "linedance_matches_sensitivity.csv"))
    for d in (line, sensitivity):
        assert d.track_id.is_unique and d.recording_key.is_unique
    known = set(pd.read_csv(ext / "linedance_all_candidate_ids.csv").spotify_track_id)
    excluded_keys = set(rawids.loc[rawids.track_id.isin(known), "recording_key"]) | set(sensitivity.recording_key)
    seeds = pd.read_csv(ext / "linedance_seed_tracks.csv")
    excluded_keys |= set(seeds.artist_raw.fillna("").map(normalize) + "|" + seeds.song_title_raw.fillna("").map(normalize))
    reference = units.loc[~units.recording_key.isin(excluded_keys)].copy()
    # Fetch covariates from exact IDs to avoid ambiguous genre labels.
    attrs = rawids.set_index("track_id")
    for d in (line, sensitivity):
        d["all_genres"] = d.track_id.map(attrs.all_genres)
        d["popularity"] = d.track_id.map(attrs.popularity)
    controls = genre_controls(line, reference)
    line.to_csv(out / "primary_analysis_tracks.csv", index=False)
    reference.to_csv(ext / "spotify_comparison_reference.csv", index=False)
    controls.to_csv(ext / "spotify_genre_popularity_controls.csv", index=False)
    exactid = line.loc[line.match_method.eq("exact_playlist_spotify_id")]
    one_artist = line.sort_values("track_id").drop_duplicates("primary_artist")
    sets = [("Line dance primary", line), ("Spotify reference", reference), ("Genre/popularity controls", controls),
            ("Line dance equivalent-release sensitivity", sensitivity), ("Line dance exact playlist IDs only", exactid),
            ("Line dance one per primary artist", one_artist)]
    sums = [dict(group=n, **summary(d.danceability)) for n,d in sets]
    for source, aliases in [("rocking_horse", {"rocking_horse"}), ("renegades", {"renegades"}), ("loic_curator", {"loic_tracker", "loic_linked_spotify"})]:
        subset = line.loc[line.source_ids.str.split("|").map(lambda s: bool(aliases.intersection(s)))]
        if len(subset) > 1:
            sums.append(dict(group="Source: "+source, **summary(subset.danceability)))
    sums = pd.DataFrame(sums)
    sums.to_csv(out / "danceability_descriptive_statistics.csv", index=False)
    tests = compare(line.danceability, reference.danceability, "primary_vs_reference")
    tests += compare(line.danceability, controls.danceability, "primary_vs_genre_popularity_controls")
    tests += compare(sensitivity.danceability, reference.danceability, "equivalent_release_sensitivity_vs_reference")
    tests += compare(one_artist.danceability, reference.danceability, "one_per_artist_vs_reference")
    if len(exactid)>2:
        tests += compare(exactid.danceability, reference.danceability, "exact_id_only_vs_reference")
    pd.DataFrame(tests).to_csv(out / "distribution_tests.csv", index=False)
    cluster_intervals(line, reference).to_csv(out / "artist_cluster_confidence_intervals.csv", index=False)

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.spines.top":False,
                         "axes.spines.right":False, "figure.dpi":150, "savefig.dpi":180})
    colors = ["#0d766e", "#64748b", "#c66b29"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    bins = np.linspace(0,1,21)
    x = np.linspace(0,1,501)
    for name,d,c in [("Line dance (n=%d)"%len(line),line,colors[0]),
                     ("Spotify reference (n=%s)"%f"{len(reference):,}",reference,colors[1]),
                     ("Genre/popularity matched (n=%d)"%len(controls),controls,colors[2])]:
        axs[0].hist(d.danceability,bins=bins,density=True,histtype="step",lw=2,color=c,label=name)
        axs[1].plot(x,stats.gaussian_kde(d.danceability)(x),color=c,lw=2,label=name)
    q1,q3 = np.quantile(line.danceability,[.25,.75])
    axs[1].axvspan(q1,q3,color=colors[0],alpha=.1,label="Observed line-dance IQR")
    for a in axs:
        a.set(xlim=(0,1),xlabel="Observed Spotify danceability",ylabel="Density")
    axs[0].set_title("Shared score source; independent song selection")
    axs[1].set_title("KDE and the observed middle 50%")
    axs[0].legend(fontsize=8.5)
    fig.savefig(figdir / "10_linedance_distribution.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5),layout="constrained")
    ds=[line.danceability,reference.danceability,controls.danceability]
    bp=ax.boxplot(ds,orientation="horizontal",tick_labels=[f"Line dance (n={len(line)})",f"Spotify reference (n={len(reference):,})",f"Genre/popularity controls (n={len(controls)})"],showfliers=False,patch_artist=True)
    for patch,c in zip(bp["boxes"],colors):patch.set_facecolor(c);patch.set_alpha(.6)
    rng=np.random.default_rng(SEED)
    ax.scatter(line.danceability,1+rng.uniform(-.09,.09,len(line)),s=22,color=colors[0],edgecolors="white",linewidth=.4,zorder=3)
    ax.set(xlim=(0,1),xlabel="Observed Spotify danceability",title="Line-dance tracks span a range of scores")
    fig.savefig(figdir / "11_linedance_boxplot.png")
    plt.close(fig)
    # These provider features are explicitly separate from our 15 extracted audio features.
    featcols=["tempo","energy","acousticness","valence","loudness","speechiness"]
    featurestats=[]
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for col,ax in zip(featcols,axs.flat):
        for name,d in [("Line dance",line),("Spotify reference",reference),("Matched",controls)]:
            featurestats.append(dict(group=name,feature=col,**summary(d[col])))
        bp=ax.boxplot([line[col],reference[col],controls[col]],tick_labels=["Line dance","Reference","Matched"],showfliers=False,patch_artist=True)
        for patch,c in zip(bp["boxes"],colors):patch.set_facecolor(c);patch.set_alpha(.6)
        ax.set_title("Spotify "+col)
        ax.tick_params(axis="x",labelsize=9)
    fig.suptitle("Supplementary provider features; not the project's 15 audio features",fontsize=12)
    fig.savefig(figdir / "external_spotify_features.png")
    plt.close(fig)
    pd.DataFrame(featurestats).to_csv(out / "spotify_feature_descriptive_statistics.csv",index=False)
    info={"primary_n":len(line),"primary_artist_clusters":line.primary_artist.nunique(),"reference_n":len(reference),
          "matched_controls_n":len(controls),"equivalent_release_sensitivity_n":len(sensitivity),"exact_id_n":len(exactid),
          "line_recordings_excluded_from_background":len(units)-len(reference),
          "primary_iqr":[float(q1),float(q3)],"primary_p10_p90":[float(v) for v in np.quantile(line.danceability,[.1,.9])],
          "reference_label":"Other available Spotify recording units; true line-dance status unknown",
          "causal_or_population_claim":False,"spotify_range_applied_to_echo_model":False,
          "recommendation_threshold_validated":False,
          "source_dependence":"Three curators; Loic tracker and linked Spotify playlist are one curator and supply 28 of 32 primary tracks; groups overlap; artist bootstrap does not remove curator bias",
          "matched_tests_limitation":"Classical tests do not account for matched-set dependence or repeated control artists; exploratory sensitivity only",
          "holm_scope":"Three tests within each comparison; not across all sensitivity comparisons",
          "genre_limitation":"Dataset genre labels include curation categories; matching is a sensitivity analysis, not a causal adjustment"}
    (out / "external_analysis_summary.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n")
    print(sums.to_string(index=False))
    print(pd.DataFrame(tests).loc[lambda x:x.comparison.str.startswith("primary"),["comparison","test","p_value","p_holm","effect"]].to_string(index=False))


if __name__ == "__main__":
    main()
