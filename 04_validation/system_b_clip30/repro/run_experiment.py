#!/usr/bin/env python3
"""Independent GRU and MLP baselines for frozen CNN clip30 S-rule pseudo-labels.

Reuses the original CNN repository's training_utils and existing validated .npy
arrays; never trains on Test or external labels. Local-only outputs by default.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


BASELINE_CNN = {"n_validation":117,"accuracy":0.6837606837606838,
                "balanced_accuracy":0.6693009118541033,
                "macro_f1":0.6698695950583391}
EXPECTED_LABEL="beginner_binary_clip30_v1"
EXPECTED_REFERENCE="d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7"


class GRUBaseline(nn.Module):
    """Average 16 successive STFT frames then model 81 temporal steps."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=128,hidden_size=48,num_layers=1,batch_first=True,bidirectional=True)
        self.head = nn.Sequential(nn.Linear(96,32),nn.ReLU(),nn.Dropout(0.20),nn.Linear(32,1))
    def forward(self, x):
        # x (B,128,1288) -> pad to 1296; 81 nonoverlapping blocks of 16 frames.
        x = torch.nn.functional.pad(x,(0,8)).reshape(x.shape[0],128,81,16).mean(dim=3).transpose(1,2)
        y,_ = self.gru(x)
        return self.head(y.mean(dim=1)).squeeze(-1)


class MLPBaseline(nn.Module):
    """Mean and std per mel band, a light learned reference."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256,64),nn.ReLU(),nn.Dropout(0.20),
                                 nn.Linear(64,32),nn.ReLU(),nn.Dropout(0.20),nn.Linear(32,1))
    def forward(self,x):
        z = torch.cat((x.mean(dim=-1), x.std(dim=-1,unbiased=False)),dim=1)
        return self.net(z).squeeze(-1)


class CachedDataset(Dataset):
    def __init__(self,rows,arrays,mean,std):
        self.rows,self.arrays,self.mean,self.std=rows,arrays,mean,std
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        a=self.arrays[self.rows[i]["track_id"]]
        a=(a-self.mean)/self.std
        return torch.from_numpy(a.astype(np.float32)),torch.tensor(float(self.rows[i]["beginner_binary"]),dtype=torch.float32)


def evaluate(model,loader,criterion,utils,device):
    model.eval(); labels=[]; probabilities=[]; loss_sum=0.
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            logits=model(x)
            loss_sum+=float(criterion(logits,y).item())*len(y)
            labels.extend(y.cpu().tolist())
            probabilities.extend(torch.sigmoid(logits).cpu().tolist())
    metrics=utils.binary_metrics(labels,probabilities,0.5)
    metrics["weighted_bce_loss"]=loss_sum/len(labels)
    return metrics


def validate_frozen_cnn(index, checkpoint, rows, config, utils):
    """Require original CNN training data exact index SHA, split exposure and version."""
    sha=utils.sha256_file(index)
    if sha != checkpoint.get("index_sha256"):
        raise ValueError("Dataset index differs from original CNN checkpoint; do not alter the fixed split")
    source={k:{r["track_id"]:(r["source_sha256"],r["pcm_sha256"],r["artist_id"])
               for r in checkpoint["exposure"][k]} for k in ("train","validation")}
    for split in source:
        got={r["track_id"]:(r["source_sha256"],r["pcm_sha256"],r["artist_id"])
             for r in rows if r["split"]==split}
        if got!=source[split]:raise ValueError(f"{split} exposure differs from frozen CNN training")
    prov=checkpoint["label_provenance"]
    if prov["label_version"]!=EXPECTED_LABEL or prov["reference_sha256"]!=EXPECTED_REFERENCE:
        raise ValueError("Label provenance is not the frozen 30s S-label baseline")
    if checkpoint["preprocessing_sha256"] != utils.canonical_hash(config["spectrogram"]):
        raise ValueError("Frozen checkpoint preprocessing differs")
    if checkpoint.get("threshold") != 0.5:
        raise ValueError("Frozen CNN threshold differs from 0.5")
    if len([r for r in rows if r["split"]=="train"])!=782 or len([r for r in rows if r["split"]=="validation"])!=117:
        raise ValueError("Expected exactly 782 train and 117 validation rows")
    if len(rows)!=899:raise ValueError("Expected 899 original index rows")
    return sha


def create_loaders(train_rows,val_rows,arrays,mean,std,settings):
    train_ds=CachedDataset(train_rows,arrays,mean,std)
    val_ds=CachedDataset(val_rows,arrays,mean,std)
    return (DataLoader(train_ds,batch_size=settings["batch_size"],shuffle=True,
                      generator=torch.Generator().manual_seed(42),num_workers=0),
            DataLoader(val_ds,batch_size=settings["batch_size"],shuffle=False,num_workers=0))


def train_model(kind,train_rows,val_rows,arrays,mean,std,settings,utils,root,device,info):
    utils.seed_everything(torch,42,settings["num_threads"])
    model=(GRUBaseline() if kind=="gru" else MLPBaseline()).to(device)
    loader,val_loader=create_loaders(train_rows,val_rows,arrays,mean,std,settings)
    positives=sum(int(r["beginner_binary"]) for r in train_rows)
    pos_weight=(len(train_rows)-positives)/positives
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight,device=device))
    optimizer=torch.optim.Adam(model.parameters(),lr=settings["learning_rate"])
    best=None; history=[];stale=0;began=time.monotonic()
    for epoch in range(1,settings["epochs"]+1):
        model.train();loss_sum=0.
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=criterion(logits,y)
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
            optimizer.step()
            loss_sum+=float(loss.item())*len(y)
        val=evaluate(model,val_loader,criterion,utils,device)
        history.append({"epoch":epoch,"train_loss":loss_sum/len(train_rows),
                        "validation_loss":val["weighted_bce_loss"],
                        "validation_macro_f1":val["macro_f1"],
                        "validation_balanced_accuracy":val["balanced_accuracy"]})
        print(f"{kind.upper()} epoch={epoch} train_loss={history[-1]['train_loss']:.5f} val_macro_f1={val['macro_f1']:.5f}",flush=True)
        key=(val["macro_f1"],-val["weighted_bce_loss"])
        if best is None or key>best["key"]:
            best={"key":key,"epoch":epoch,"metrics":val}
            torch.save({"format":"team3_clip30_gru_mlp_experiment_v1","model":kind,
                        "weights":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        "train_only_normalisation_mean":torch.from_numpy(mean.copy()),
                        "train_only_normalisation_std":torch.from_numpy(std.copy()),
                        "info":info,"epoch":epoch,"threshold":0.5},root/"best.pt")
            stale=0
        else:stale+=1
        if stale>=settings["patience"]:break
    with (root/"history.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    return {"model":kind,"best_epoch":best["epoch"],"epochs_executed":len(history),
            "best_validation":best["metrics"],"parameters":sum(p.numel() for p in model.parameters()),
            "duration_seconds":round(time.monotonic()-began,2),
            "checkpoint_sha256":utils.sha256_file(root/"best.pt")}


def write_summary(path,data):
    with path.open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,indent=2);f.write("\n")


def run(args):
    repo=args.repo.resolve();index=args.index.resolve();checkpoint=args.cnn_checkpoint.resolve()
    sys.path.insert(0,str(repo/"02_modeling/cnn"))
    import training_utils as utils
    config=utils.load_config(repo/"02_modeling/cnn/configs/clip30_development.json")
    settings=config["training"]
    torch_device=torch.device(args.device)
    if args.device=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA unavailable")
    if args.device=="mps" and not torch.backends.mps.is_available():raise ValueError("MPS unavailable")
    ckpt=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if ckpt.get("format_version")!="team3_cnn_v1":raise ValueError("Unsupported CNN checkpoint")
    rows=utils.read_index(index,utils.canonical_hash(config["spectrogram"]))
    index_sha=validate_frozen_cnn(index,ckpt,rows,config,utils)
    train_rows,val_rows=utils.select_training_rows(rows)
    sha=utils.sha256_file(checkpoint)
    print(f"PRECHECK PASS: index={index_sha}, CNN checkpoint={sha}, train={len(train_rows)}, validation={len(val_rows)}",flush=True)
    if args.preflight_only:return
    out=args.output.resolve()
    if out.exists() or out.is_symlink():raise FileExistsError(f"Refusing to overwrite existing output folder: {out}")
    out.mkdir(parents=True,exist_ok=False)
    summary={"status":"started","timestamp_utc":datetime.now(timezone.utc).isoformat(),
             "label_version":EXPECTED_LABEL,"reference_sha256":EXPECTED_REFERENCE,
             "index_sha256":index_sha,"cnn_checkpoint_sha256":sha,
             "n_train":len(train_rows),"n_validation":len(val_rows),
             "baseline_cnn_validation":BASELINE_CNN,"models":{},
             "selection":"best Validation macro F1; tiebreak lowest weighted BCE; fixed threshold 0.5",
             "human_difficulty_validated":False,"test_evaluated":False,"external_evaluated":False,
             "command":sys.argv,"torch_version":torch.__version__,"numpy_version":np.__version__,
             "preprocessing":"identical original CNN .npy; per-mel train-only normalisation"}
    try:
        shape=utils.expected_shape(config)
        print("Verifying and caching 899 spectral arrays from existing index...",flush=True)
        arrays={r["track_id"]:utils.load_array(r,index.parent,shape,verify_hash=True) for r in train_rows+val_rows}
        mean,std=utils.fit_normalisation(train_rows,index.parent,shape)
        ckpt_mean=ckpt["normalisation_mean"].numpy();ckpt_std=ckpt["normalisation_std"].numpy()
        if not np.array_equal(mean,ckpt_mean) or not np.array_equal(std,ckpt_std):
            raise ValueError("Train-only normalization differs from original CNN checkpoint")
        info={"label_version":EXPECTED_LABEL,"reference_sha256":EXPECTED_REFERENCE,"index_sha256":index_sha,
              "cnn_checkpoint_sha256":sha,"n_train":782,"n_validation":117}
        for kind in ("mlp","gru"):
            folder=out/kind;folder.mkdir(exist_ok=False)
            summary["models"][kind]=train_model(kind,train_rows,val_rows,arrays,mean,std,settings,utils,folder,torch_device,info)
        summary["status"]="completed"
        summary["validation_comparison"]={k:{"macro_f1":v["best_validation"]["macro_f1"],
                                             "accuracy":v["best_validation"]["accuracy"],
                                             "balanced_accuracy":v["best_validation"]["balanced_accuracy"]}
                                          for k,v in summary["models"].items()}
        summary["validation_comparison"]["original_cnn"]=BASELINE_CNN
        write_summary(out/"experiment_summary.json",summary)
        print("EXPERIMENT COMPLETE: train/validation only; results:",flush=True)
        for key,value in summary["validation_comparison"].items():
            print(f"  {key}: macro_F1={value['macro_f1']:.4f}, accuracy={value['accuracy']:.4f}",flush=True)
        print("Summary:",out/"experiment_summary.json")
    except BaseException as e:
        summary["status"]="failed"
        summary["failure"]={"type":type(e).__name__,"message":str(e)}
        write_summary(out/"failure.json",summary)
        raise


def selftest():
    torch.manual_seed(42)
    x=torch.randn(2,128,1288)
    for name,model in (("mlp",MLPBaseline()),("gru",GRUBaseline())):
        y=model(x)
        assert y.shape==(2,) and torch.isfinite(y).all(),name
        loss=nn.BCEWithLogitsLoss()(y,torch.tensor([0.,1.]))
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())
        print(f"SELFTEST PASS: {name}, parameters={sum(p.numel() for p in model.parameters())}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--index",type=Path)
    ap.add_argument("--cnn-checkpoint",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--preflight-only",action="store_true")
    args=ap.parse_args()
    if args.self_test:return selftest()
    if any(getattr(args,k) is None for k in ("repo","index","cnn_checkpoint")):
        ap.error("--repo, --index and --cnn-checkpoint are required")
    if not args.preflight_only and args.output is None:ap.error("--output is required for training")
    run(args)

if __name__=="__main__":
    main()
