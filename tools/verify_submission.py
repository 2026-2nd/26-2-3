"""Public submission audit. No model training, private audio, or network required."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REG = "02_modeling/regression/results/"
RULE = "03_classification/difficulty_rules/clip30/"
A = "04_validation/system_a/summary.json"
PAIRED = "04_validation/system_comparison/summary.json"
GENERAL_A = "04_validation/system_a_clip30/results/general61_summary.json"
GENERAL_B = "04_validation/system_b_clip30/results/general61_genre_summary.json"
REMIX = "05_remix/results/"
MANIFEST = "docs/submission/frozen_manifest.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, tol=1e-10):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


def read_json(root, name):
    return json.loads((root / name).read_text(encoding="utf-8-sig"))


def read_csv(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def git_blob(data):
    return hashlib.sha1(("blob " + str(len(data)) + "\0").encode() + data).hexdigest()


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True
    ).stdout


def frozen_files(root):
    manifest = read_json(root, MANIFEST)
    expected = manifest["protected_files"]
    mismatches = []
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or path.is_symlink() or git_blob(path.read_bytes()) != digest:
            mismatches.append(name)
    require(not mismatches, "Missing/changed protected files: " + ", ".join(mismatches[:20]))
    return {"base_commit": manifest["base_commit"], "protected_files_verified": len(expected)}


def public_scope(root):
    paths = [p for p in git(root, "ls-files", "-z").decode("utf-8").split("\0") if p]
    forbidden_ext = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".mp4",
                     ".zip", ".joblib", ".pkl", ".pickle", ".pt", ".pth", ".pem", ".key"}
    private_dirs = {"local_only", "local_inputs", "private_inputs", "private_data", "audio_cache"}
    forbidden = []
    for name in paths:
        p = Path(name)
        if (p.suffix.lower() in forbidden_ext or private_dirs.intersection(p.parts)
                or p.name in {".env", "secrets.toml", "private_mapping.csv"}):
            forbidden.append(name)
    require(not forbidden, "Restricted tracked paths: " + ", ".join(forbidden))
    probes = [
        "local_inputs/EDA_Analysis.zip",
        "local_only/clip30/labels_901.csv",
        "integration/local_only/predictions.csv",
        "03_classification/difficulty_rules/clip30/local_only/reference_30s.csv",
        "models/rf_xgb_fixed050_v1/RandomForest_final.joblib",
        "data/processed/modeling_dataset_15.csv",
        "data/original/data/splits.csv",
        "01_eda/input/modeling_dataset_15.csv",
    ]
    for name in probes:
        require(subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--no-index", name]).returncode == 0,
                "Private input is not gitignored: " + name)
    return {"tracked_paths": len(paths), "restricted_path_matches": 0, "ignore_probes": len(probes),
            "scope": "Current tracked filenames and ignore rules only; not a full license/content/history audit."}


def relative_links(root):
    docs = ["README.md", "README_v2.md", "docs/SUBMISSION.md", "docs/SETUP_GUIDE.md",
            "docs/PROJECT_STATUS.md", "ARCHITECTURE.md", "docs/EXPERIMENT_LOG.md",
            "docs/RESEARCH_HISTORY.md"]
    pattern = re.compile(r'\]\(([^)\n]+)\)|(?:href|src)="([^"]+)"')
    checked, failures = 0, []
    for name in docs:
        file = root / name
        # Check the active documentation paths; external URLs and anchors are not network-tested.
        for m in pattern.finditer(file.read_text(encoding="utf-8-sig")):
            raw = m.group(1) or m.group(2)
            u = urlsplit(raw.strip().strip("<>"))
            if u.scheme or u.netloc or not u.path or u.path.startswith("/"):
                continue
            target = (file.parent / unquote(u.path)).resolve()
            checked += 1
            if not target.is_relative_to(root.resolve()) or not target.exists():
                failures.append(f"{name}: {raw}")
    require(not failures, "Missing local links: " + "; ".join(failures[:20]))
    return {"documents": len(docs), "local_links_checked": checked, "external_links_checked": False}


def regression(root):
    s = read_json(root, REG + "summary.json")
    require(s["n_total"] == sum(s["split_rows"].values()) == 5258, "FMA total/split count")
    require(s["split_rows"] == {"train": 3678, "validation": 797, "test": 783}, "Fixed splits")
    require(len(s["features"]) == len(set(s["features"])) == 17, "15 features + 2 flags")
    require(s["seed"] == 42 and s["threshold"] == 0.5, "Seed or gate changed")
    require(all(v == 0 for v in s["artist_overlap"].values()), "Recorded artist overlap")
    overlap = read_csv(root, "01_eda/results/split_overlap.csv")
    expected = {(k, a, b) for k in ("track_id", "artist_id", "pcm_sha256")
                for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    require({(r["key"], r["split_a"], r["split_b"]) for r in overlap} == expected
            and len(overlap) == 9 and all(int(r["shared"]) == 0 for r in overlap),
            "Saved overlap audit differs")
    test = read_csv(root, REG + "test_metrics.csv")
    require(len(test) == 4 and all(int(r["n"]) == 783 for r in test), "Comparable test counts")
    best = min(test, key=lambda r: float(r["RMSE"]))
    require(best["model"] == "XGBoost", "Saved regression RMSE ordering")
    require(all(float(best["MAE"]) <= float(r["MAE"]) and float(best["R2"]) >= float(r["R2"])
                for r in test), "Saved metric ordering")
    cross = {r["pred_top_both"]: r for r in read_csv(root, REG + "oof_top_both_vs_true_top.csv")}
    tn, fn = int(cross["False"]["False"]), int(cross["False"]["True"])
    fp, tp = int(cross["True"]["False"]), int(cross["True"]["True"])
    require(tn + fn + fp + tp == s["n_total"], "OOF cross-tab total")
    require(tp + fp == s["n_top_both"] == 2270 and tp + fn == s["n_true_pass"], "OOF candidate counts")
    require(s["n_top_both"] <= min(s["n_top"].values()), "Intersection cannot exceed marginal")
    precision, recall, share = tp / (tp + fp), tp / (tp + fn), (tp + fp) / s["n_total"]
    sensitivity = read_csv(root, REG + "threshold_sensitivity.csv")
    main = sensitivity[0]
    require(main["rule"] == "> 0.50" and int(main["n_selected_both"]) == 2270, "Strict gate")
    for value, key in [(precision, "precision_vs_true"), (recall, "recall_vs_true"), (share, "share")]:
        require(close(value, main[key], 0.00006), "OOF rounding mismatch: " + key)
    require([int(x["n_selected_both"]) for x in sensitivity[:3]] == [2270, 1366, 1273],
            "Threshold sensitivity counts")
    return {"test_rows": 783, "best_saved_model": best["model"], "mae": float(best["MAE"]),
            "rmse": float(best["RMSE"]), "r2": float(best["R2"]), "oof_candidates": tp + fp,
            "oof_precision": precision, "oof_recall": recall, "oof_share": share,
            "scope": "Public aggregate arithmetic and recorded split audit; not a raw-data leakage check."}


def clip30(root):
    v = read_json(root, RULE + "docs/validation_summary.json")
    cfg = read_json(root, RULE + "config_30s.json")
    cal = read_json(root, RULE + "calibration_30s.json")
    con = read_json(root, "integration/system_a_clip30_contract.json")
    stage1 = read_json(root, "integration/system_a_contract.json")
    cover, c, s2 = v["coverage"], v["calibration"], con["stage2"]
    require(v["sample"]["input_audio"] == cover["eligible_new"] + cover["hold"] == 901, "Rule sample total")
    require(cover["O"] + cover["X"] == cover["eligible_new"] == 899, "Rule label total")
    require(close(cover["coverage_fraction"], 899/901), "Rule coverage")
    require(c["reference_rows"] == cal["reference_rows"] == s2["reference_rows"] == 782, "Reference rows")
    require(c["fit_split"] == cal["fit_split"] == "train" and c["validation_rows_used"] == c["test_rows_used"] == 0,
            "Recorded calibration fit split")
    require(cal["counts"]["validation_rows_used"] == cal["counts"]["test_rows_used"] == 0,
            "Calibration metadata leakage")
    require(cfg["min_beat_marks"] == s2["minimum_detected_beats"] == 17, "Quality gate")
    require(stage1["stage1"]["operator"] == ">" and stage1["stage1"]["combination"] == "AND"
            and stage1["stage1"]["threshold"] == cfg["stage1_threshold"] == 0.5, "Stage1 contract")
    require(c["beginner_upper"] == cal["beginner_upper"] == s2["beginner_upper"] == 39.89769820971866,
            "S boundary mismatch")
    for filename, field in [("config_30s.json", "config_sha256"), ("calibration_30s.json", "calibration_sha256")]:
        require(sha256(root / RULE / filename) == c[field] == s2[field], "Public contract bytes: " + filename)
    require(cal["reference_sha256"] == c["reference_sha256"] == s2["reference_sha256"], "Recorded reference digest")
    return {"eligible": 899, "input": 901, "reference_rows": 782, "boundary": cal["beginner_upper"],
            "scope": "Technical coverage, public calibration files and recorded reference hash; no private reference refit."}


def cm_metrics(cm):
    tn, fp, fn, tp = (int(cm["X"]["X"]), int(cm["X"]["O"]), int(cm["O"]["X"]), int(cm["O"]["O"]))
    n = tn + fp + fn + tp
    require(n > 0 and tn + fp > 0 and tp + fn > 0, "Two-class confusion matrix expected")
    f1 = (2*tn/(2*tn+fp+fn) + 2*tp/(2*tp+fp+fn))/2
    return {"n": n, "correct": tn+tp, "accuracy": (tn+tp)/n,
            "balanced_accuracy": (tn/(tn+fp)+tp/(tp+fn))/2, "macro_f1": f1}


def exact_mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c)+1)) / (2**n))


def paired(root):
    p = read_json(root, PAIRED)
    a = read_json(root, A)
    require(p["verification"]["same_analysis_pcm_hash_matches"] == 30, "Recorded same-PCM count")
    for group in ("overall", "common_labeled"):
        for key in ("a", "cnn"):
            m = p[group][key]
            cm = cm_metrics(m["confusion_matrix_labeled_true_rows_pred_cols_X_O"])
            require(m["n"] == m["labeled"] + m["abstained"], "Abstention count")
            require(cm["n"] == m["labeled"] and cm["correct"] == m["correct"], "Confusion counts")
            require(m["incorrect"] == m["labeled"] - m["correct"], "Incorrect count")
            for val, field in [(cm["accuracy"], "accuracy_labeled_only"),
                               (cm["balanced_accuracy"], "balanced_accuracy_labeled_only"),
                               (cm["macro_f1"], "macro_f1_labeled_only"),
                               (m["correct"]/m["n"], "overall_correct_fraction"),
                               (m["labeled"]/m["n"], "coverage")]:
                require(close(val, m[field]), f"Metric mismatch: {group}/{key}/{field}")
    x = p["paired_common"]
    require(sum(x[k] for k in ("both_correct", "a_correct_only", "cnn_correct_only", "both_incorrect")) == x["n"] == 23,
            "Paired common count")
    require(x["both_correct"] + x["a_correct_only"] == p["common_labeled"]["a"]["correct"] == 14, "A pair count")
    require(x["both_correct"] + x["cnn_correct_only"] == p["common_labeled"]["cnn"]["correct"] == 8, "CNN pair count")
    require(close(exact_mcnemar(x["a_correct_only"], x["cnn_correct_only"]), x["exact_mcnemar_two_sided_p"]),
            "McNemar exact p")
    require(a["n_total"] == p["overall"]["a"]["n"] == 30 and a["correct_labeled"] == p["overall"]["a"]["correct"],
            "Separate A summary mismatch")
    require(a["n_labeled"] == p["overall"]["a"]["labeled"] == 23, "A coverage summary mismatch")
    return {"n": 30, "common": 23, "a_correct": 14, "cnn_correct": 11,
            "a_common_accuracy": p["common_labeled"]["a"]["accuracy_labeled_only"],
            "cnn_common_accuracy": p["common_labeled"]["cnn"]["accuracy_labeled_only"],
            "exact_mcnemar_p": exact_mcnemar(x["a_correct_only"], x["cnn_correct_only"]),
            "scope": "Recomputed from public confusion tables, not from private track-level predictions."}


def general61(root):
    a = read_json(root, GENERAL_A)
    b = read_json(root, GENERAL_B)
    o = a["overall"]
    require(o["n"] == o["selected"] + o["not_selected"] == 61, "General A total")
    require(o["O"] + o["X"] == o["labeled"] == 41 and o["hold"] == 0, "General A labels")
    require(a["same_pcm_labeled"] == o["labeled"], "A internal stage PCM count")
    for field in ("n", "selected", "not_selected", "hold", "labeled", "O", "X"):
        require(sum(g[field] for g in a["by_genre"].values()) == o[field], "A genre sum " + field)
    require(sum(b["genre_counts"].values()) == 61 and b["genre_unconfirmed_total"] == 11, "B genre totals")
    totals = {}
    for model in ("cnn", "gru", "mlp"):
        count = sum(g["by_model"][model]["O"] for g in b["results"].values())
        neg = sum(g["by_model"][model]["X"] for g in b["results"].values())
        require(count+neg == 61, "B model totals")
        totals[model] = count
    require(totals == {"cnn": 27, "gru": 23, "mlp": 26}, "B saved predictions")
    require(b["a_b_mac_pcm_sha_matches"] == 0 and not b["input_pcm_equivalence_for_paired_model_comparison"]
            and b["no_ground_truth"], "General61 comparison restrictions")
    return {"n": 61, "a_O": o["O"], "a_X": o["X"], "a_not_selected": o["not_selected"],
            "b_O": totals, "genre_unconfirmed": 11, "cross_system_pcm_matches": 0,
            "scope": "Descriptive distributions, not accuracy or an identical-input paired comparison."}


def remix(root):
    s = read_json(root, REMIX + "summary.json")
    rows = read_csv(root, REMIX + "variant_results.csv")
    require(len(rows) == 120, "REMIX grid rows")
    boundary = s["boundary"]
    result = {}
    for name, summary in s["candidates"].items():
        cohort = [r for r in rows if r["candidate"] == name]
        require(len(cohort) == summary["n_variants"] == 60, "Grid size: " + name)
        require(len({(r["tempo_rate"], r["kick_db"], r["perc_gain"]) for r in cohort}) == 60,
                "Duplicate REMIX grid point")
        successes, misses = 0, 0
        for r in cohort:
            gate = float(r["pred_RandomForest"]) > .5 and float(r["pred_XGBoost"]) > .5
            require(gate == (r["stage1_pass"] == "True"), "REMIX strict gate")
            labeled = r["decision_status"] == "labeled"
            if labeled:
                require(gate and r["binary_beginner"] == ("O" if float(r["difficulty_score"]) <= boundary else "X"),
                        "REMIX S decision")
            else:
                require(r["binary_beginner"] not in ("O", "X"), "Unlabeled REMIX relabeled")
            success = labeled and gate and r["binary_beginner"] == "O"
            require(success == (r["success"] == "True"), "REMIX success flag")
            successes += int(success)
            misses += int(not gate)
        require(successes == summary["n_success"] and misses == summary["n_stage1_fail"], "REMIX aggregate mismatch")
        selected = summary["selected"]
        if selected is not None:
            matches = [r for r in cohort if close(r["tempo_rate"], selected["tempo_rate"]) and
                       r["kick_db"] == str(selected["kick_db"]) and close(r["perc_gain"], selected["perc_gain"])]
            require(len(matches) == 1 and matches[0]["success"] == "True"
                    and close(matches[0]["difficulty_score"], selected["difficulty_score"], 1e-8), "Selected variant")
        else:
            require(successes == 0, "Unexpected missing successful variant")
        result[name] = {"variants": len(cohort), "success": successes, "stage1_fail": misses}
    return {"candidates": result, "scope": "Recomputed from published variant table; no audio transformation or inference."}


def audit(root=ROOT):
    root = Path(root).resolve()
    checks = {}
    for check in (frozen_files, public_scope, relative_links, regression, clip30, paired, general61, remix):
        try:
            checks[check.__name__] = {"status": "PASS", "details": check(root)}
        except Exception as exc:
            checks[check.__name__] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    return {"scope": "Public-only submission audit", "passed": all(v["status"] == "PASS" for v in checks.values()),
            "new_training": False, "new_audio_inference": False, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-output", type=Path, help="New path under local_inputs/submission_checks")
    args = parser.parse_args()
    report = audit()
    for name, info in report["checks"].items():
        print(f'{info["status"]:4}  {name}: {json.dumps(info.get("details", info.get("error")), ensure_ascii=False)}')
    if args.json_output:
        out = args.json_output.resolve()
        allowed = ROOT / "local_inputs" / "submission_checks"
        require(out.is_relative_to(allowed.resolve()) and not out.exists(),
                "Output must be new and under local_inputs/submission_checks")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
