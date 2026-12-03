"""Validate frozen 30-s S-rule labels and produce the independent CNN input labels.
No fitting, predictions, S recalculation or changes to labels are allowed.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
EXPECTED={"s_feature_protocol":"clip30_three_features_v1","rule_version":"three_feature_equalweight_ecdf_clip30_v1","label_version":"beginner_binary_clip30_v1","reference_sha256":"d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7"}
NEW=["selection_policy","label_origin","target"]
def run(source,dest):
    source,dest=Path(source),Path(dest)
    if dest.exists(): raise ValueError("refusing to overwrite output")
    with source.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f); fields=reader.fieldnames or []
        required={"track_id","beginner_binary","decision_status","s_feature_protocol","rule_version","label_version","reference_sha256","s_stage1_selected"}
        if not required.issubset(fields):raise ValueError("missing required 30s labels columns")
        if "label_origin" in fields or "target" in fields:raise ValueError("input already contains derived CNN provenance fields")
        rows=list(reader)
    if not rows:raise ValueError("empty input")
    seen=set();counts={"0":0,"1":0,"hold":0}
    for row in rows:
        if None in row or any(v is None for v in row.values()):raise ValueError("malformed CSV")
        ident=row["track_id"].strip()
        if not ident.isdecimal() or int(ident) in seen:raise ValueError("invalid/duplicate ID")
        seen.add(int(ident))
        for k,v in EXPECTED.items():
            if row[k]!=v:raise ValueError("frozen rule mismatch: "+k)
        if row["s_stage1_selected"].strip():raise ValueError("model selection must not enter independent CNN labels")
        if "selection_policy" in fields and row["selection_policy"] not in ("none", ""):raise ValueError("not an independent S label")
        status=row["decision_status"]
        if status=="labeled":
            if row["beginner_binary"] not in ("0","1"):raise ValueError("invalid labeled class")
            counts[row["beginner_binary"]]+=1
        elif status=="hold" and not row["beginner_binary"].strip():counts["hold"]+=1
        else:raise ValueError("unknown status or nonblank hold label")
        row.update(selection_policy="none",label_origin="frozen_clip30_s_rule_without_model_predictions",target="s_rule_beginner_binary")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields+[k for k in NEW if k not in fields]);writer.writeheader();writer.writerows(rows)
    return counts
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--labels",required=True);a.add_argument("--output",required=True);v=a.parse_args()
    try:print("validated 30s S labels:",run(v.labels,v.output))
    except (ValueError,OSError) as e:print("STOPPED:",e,file=sys.stderr);sys.exit(2)
