"""Audit overlap without assuming Spotify and Echo Nest are interchangeable."""
from pathlib import Path
import json
import pandas as pd
from collect_spotify import normalize

ROOT = Path(__file__).resolve().parents[1]


def main():
    ext = ROOT / "data/external"
    out = ROOT / "results/external"
    fma = pd.read_csv(ext / "fma_selected_metadata.csv")
    spotify = pd.read_csv(ext / "spotify_unique_ids.csv")
    fma["artist_key"] = fma.artist.map(normalize)
    fma["title_key"] = fma.title.map(normalize)
    fma["recording_key"] = fma.artist_key + "|" + fma.title_key
    fma = fma.loc[fma.artist_key.ne("") & fma.title_key.ne("")]
    pairs = fma.merge(spotify, on="recording_key", suffixes=("_fma", "_spotify"))
    cols = ["track_id_fma", "title", "artist", "audio_role", "track_id_spotify", "track_name", "artists", "danceability"]
    pairs[cols].to_csv(ext / "fma_spotify_overlap_candidates.csv", index=False)
    # Never expose test scores during this exploratory comparability audit.
    labels = pd.read_csv(ROOT / "data/original/data/modeling_dataset.csv", usecols=["track_id", "danceability"])
    split = pd.read_csv(ROOT / "data/original/data/splits.csv")
    permitted = split.loc[split.split.isin(["train", "validation"])]
    labels = permitted.merge(labels, on="track_id", validate="one_to_one").rename(columns={"danceability":"echonest_danceability"})
    paired = pairs[cols].rename(columns={"track_id_fma":"track_id", "danceability":"spotify_danceability"}).merge(labels, on="track_id", validate="many_to_one")
    paired["spotify_minus_echo"] = paired.spotify_danceability - paired.echonest_danceability
    paired["identity_status"] = "Exact normalized artist/title only; ISRC, master and analysis segment not verified"
    paired.to_csv(out / "source_score_overlap_train_validation.csv", index=False)
    rec = {
        "overlap_fma_tracks":int(pairs.track_id_fma.nunique()),
        "train_validation_scored_pairs":len(paired),
        "test_labels_used":False,
        "calibration_fitted":False,
        "interchangeability_established":False,
        "decision":"Do not transfer the Spotify representative interval to the Echo Nest prediction axis",
        "reason":"Very small non-random overlap, incomplete recording identity, potentially different analysis versions and segments",
        "observed_train_validation_absolute_difference_mean":float(paired.spotify_minus_echo.abs().mean()) if len(paired) else None,
    }
    (out / "measurement_comparability.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(rec,ensure_ascii=False,indent=2))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
