"""Train the transformer forecaster on FitRec and benchmark it against the
gradient-boosted baseline on the IDENTICAL runner split.

  .venv/bin/python scripts/train_transformer.py [--epochs 3]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cardio_audio import predictor, seq_model

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--lr", type=float, default=3e-4)
args = ap.parse_args()

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"device: {dev}")

crowd = predictor.load_fitrec_pkl(os.path.join(HERE, "data", "fitrec_runs.pkl"),
                                  max_runners=753)
t0 = time.time()
S, C, Y, H, G = seq_model.build_seq_dataset(crowd)
print(f"{len(Y):,} windows from {len(crowd)} runners in {time.time()-t0:.0f}s")
print("label mix:", {predictor.CLASSES[i]: f"{np.mean(Y == i):.0%}" for i in range(3)})

# identical split to train_predictor.py / fewshot_eval.py (seed 0, 25% test)
rng = np.random.default_rng(0)
ids = rng.permutation(np.unique(G))
test_ids = set(ids[: int(len(ids) * 0.25)].tolist())
te = np.isin(G, list(test_ids))
tr = ~te
print(f"train {tr.sum():,} / test {te.sum():,} (windows), "
      f"{len(ids) - len(test_ids)}/{len(test_ids)} runners")

model = seq_model.PaceFormer().to(dev)
n_params = sum(p.numel() for p in model.parameters())
print(f"PaceFormer: {n_params:,} params")

w = torch.tensor(len(Y[tr]) / (3.0 * np.bincount(Y[tr])), dtype=torch.float32)
ce = nn.CrossEntropyLoss(weight=w.to(dev))   # class-balanced
mse = nn.MSELoss()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
steps_per_epoch = int(np.ceil(tr.sum() / args.batch))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=args.epochs * steps_per_epoch)

St = torch.from_numpy(S)
Ct = torch.from_numpy(C)
Yt = torch.from_numpy(Y)
Ht = torch.from_numpy(np.nan_to_num(H, nan=150.0) / 200.0)
tr_idx = np.flatnonzero(tr)

for epoch in range(args.epochs):
    model.train()
    perm = np.random.default_rng(epoch).permutation(tr_idx)
    tot, t1 = 0.0, time.time()
    for b in range(0, len(perm), args.batch):
        idx = perm[b:b + args.batch]
        seq, sc = St[idx].to(dev), Ct[idx].to(dev)
        y, h = Yt[idx].to(dev), Ht[idx].to(dev)
        logits, hr_pred = model(seq, sc)
        loss = ce(logits, y) + 0.2 * mse(hr_pred, h)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += float(loss) * len(idx)
    print(f"epoch {epoch + 1}/{args.epochs}: loss {tot / len(perm):.4f} "
          f"({time.time() - t1:.0f}s)", flush=True)

# ---- evaluate on held-out runners ----
model.eval()
te_idx = np.flatnonzero(te)
preds, hr_preds = [], []
with torch.no_grad():
    for b in range(0, len(te_idx), 8192):
        idx = te_idx[b:b + 8192]
        logits, hr_pred = model(St[idx].to(dev), Ct[idx].to(dev))
        preds.append(logits.argmax(-1).cpu().numpy())
        hr_preds.append(hr_pred.cpu().numpy() * 200.0)
pred = np.concatenate(preds)
hr_pred = np.concatenate(hr_preds)
y_te, h_te = Y[te], H[te]

from sklearn.metrics import classification_report, f1_score
acc = float(np.mean(pred == y_te))
mf1 = float(f1_score(y_te, pred, average="macro"))
ok = np.isfinite(h_te)
hr_rmse = float(np.sqrt(np.mean((hr_pred[ok] - h_te[ok]) ** 2)))
print(f"\nHeld-out runners — accuracy {acc:.3f}, macro F1 {mf1:.3f}")
print(f"aux HR forecast RMSE: {hr_rmse:.1f} bpm (2-min-ahead mean HR)")
print(classification_report(y_te, pred, target_names=predictor.CLASSES))
print("GBT baseline on this split: accuracy 0.632, macro F1 0.548 "
      "(slowdown recall 0.24)")

os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
torch.save(model.state_dict(), os.path.join(HERE, "data", "paceformer.pt"))
with open(os.path.join(HERE, "reports", "transformer_results.json"), "w") as f:
    json.dump({"accuracy": acc, "macro_f1": mf1, "hr_rmse_bpm": hr_rmse,
               "params": n_params, "epochs": args.epochs,
               "class_report": classification_report(
                   y_te, pred, target_names=predictor.CLASSES, output_dict=True),
               "gbt_baseline": {"accuracy": 0.632, "macro_f1": 0.548}}, f, indent=2)
print("saved -> data/paceformer.pt, reports/transformer_results.json")
