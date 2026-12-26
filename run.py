"""Train on development rows only. Test in a separate invocation."""

import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from models import TStage, MODES, BACKBONES, ct_model
from data import Cases, read, fit_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def digest(row):
    return hashlib.sha256(row["id"].encode()).hexdigest()


def shared_folds(rows):
    """Reuse the same stratified assignments for all model configurations."""
    y = [int(row["label"]) for row in rows]
    ids = np.arange(len(y))
    splitter = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(splitter.split(ids, y))
    manifest = [
        dict(fold=i, train=sorted(digest(rows[j]) for j in tr),
             validation=sorted(digest(rows[j]) for j in va))
        for i, (tr, va) in enumerate(folds, 1)
    ]
    return folds, manifest


def network(cfg):
    net = ct_model(cfg["encoder"]) if cfg["mode"] == "ct" else TStage(cfg["mode"])
    return net.to(DEVICE)


def loader(rows, cfg, train=False):
    ds = Cases(rows, cfg["mode"], cfg["roi"], cfg["stats"], train)
    size = cfg["batch"]
    if train and (size < 2 or len(ds) < 2):
        raise ValueError("Batch normalization requires at least two cases")
    return DataLoader(
        ds, batch_size=size, shuffle=train, drop_last=train and len(ds) % size == 1
    )


@torch.no_grad()
def evaluate(net, batches):
    net.eval()
    prob, labels = [], []
    for inputs, y in batches:
        prob.extend(net(*(x.to(DEVICE) for x in inputs)).sigmoid().cpu().tolist())
        labels.extend(y.tolist())
    if len(set(labels)) != 2:
        raise ValueError("AUC requires both classes")
    return float(roc_auc_score(labels, prob)), prob


def fit(a, rows, tr, va, folder, fold):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    folder.mkdir(parents=True, exist_ok=False)
    train = [rows[i] for i in tr]
    valid = [rows[i] for i in va]
    stats = fit_stats(train) if a.mode in ("full", "tumor_clinical") else None
    cfg = dict(mode=a.mode, encoder=a.encoder, roi=a.roi, stats=stats, batch=a.batch)
    net = network(cfg)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    loss = torch.nn.BCEWithLogitsLoss()
    training, validation = loader(train, cfg, True), loader(valid, cfg)
    best, history = -1, []
    for epoch in range(1, a.epochs + 1):
        net.train()
        for inputs, y in training:
            optimizer.zero_grad(set_to_none=True)
            pred = net(*(x.to(DEVICE) for x in inputs))
            loss(pred, y.float().to(DEVICE)).backward()
            optimizer.step()
        auc, _ = evaluate(net, validation)
        print(folder, epoch, auc, flush=True)
        history.append(auc)
        if auc > best:
            best, at = auc, epoch
            torch.save(
                dict(
                    state=net.state_dict(),
                    config=cfg,
                    epoch=at,
                    fold=fold,
                    validation_auc=best,
                    development=list(map(digest, rows)),
                ),
                folder / "best.pt",
            )
        if a.action == "fit" and epoch - at >= a.patience:
            break
    result = dict(
        best_epoch=at,
        best_auc=best,
        validation_auc=history,
        training_n=len(tr),
        validation_n=len(va),
    )
    (folder / "history.json").write_text(json.dumps(result, indent=2))
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["cv", "fit", "test"])
    p.add_argument("csv")
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=MODES + ["ct"], default="full")
    p.add_argument("--encoder", choices=BACKBONES, default="r50")
    p.add_argument("--roi", choices=["tumor", "mat"], default="tumor")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--checkpoint")
    p.add_argument("--fold-reference", type=Path,
                   help="Compare assignments with a previously generated folds.json")
    a = p.parse_args()
    rows = read(a.csv)
    if a.action == "test":
        if not a.checkpoint:
            p.error("Provide --checkpoint")
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        if set(ck["development"]).intersection(map(digest, rows)):
            raise ValueError("Patient overlap with development cohort")
        net = network(ck["config"])
        net.load_state_dict(ck["state"])
        auc, prob = evaluate(net, loader(rows, ck["config"]))
        a.out.mkdir(parents=True, exist_ok=False)
        with (a.out / "predictions.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["id", "label", "probability", "class_at_0.5"])
            for r, v in zip(rows, prob):
                w.writerow([r["id"], r["label"], v, int(v >= 0.5)])
        print("Test AUC", auc)
        return
    y = [int(r["label"]) for r in rows]
    if min(y.count(0), y.count(1)) < 5 or min(a.epochs, a.patience) < 1:
        p.error("Need five patients per class and positive epochs/patience")
    folds, manifest = shared_folds(rows)
    if a.fold_reference is not None:
        reference = json.loads(a.fold_reference.read_text())
        if reference != manifest:
            raise ValueError("Fold assignments differ from the reference; check patient IDs, labels and CSV order")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "folds.json").write_text(json.dumps(manifest, indent=2))
    scores = [
        fit(a, rows, tr, va, a.out / f"fold{i}", i)
        for i, (tr, va) in enumerate(folds, 1)
    ]
    summary = dict(
        aucs=scores, mean=float(np.mean(scores)), sd=float(np.std(scores, ddof=1))
    )
    if a.action == "fit":
        # np.argmax chooses the lowest fold index if validation AUCs tie.
        selected = int(np.argmax(scores)) + 1
        shutil.copyfile(a.out / f"fold{selected}/best.pt", a.out / "best.pt")
        summary.update(selected_fold=selected, selected_validation_auc=scores[selected - 1],
                       selection="highest validation AUC across folds")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
