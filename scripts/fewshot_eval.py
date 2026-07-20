"""Few-shot personalization curve: how much does knowing K of a NEW runner's
past runs improve pace-change prediction on their later runs?

The population model (data/pace_model.pkl, trained on 506 runners) is frozen.
Personalization enters purely through context features — the habit curves and
typical-duration estimate built from the K runs we're "shown." K=0 is the
cold-start user; the model's native NaN handling covers the missing features.

Evaluation runs are FIXED (each runner's runs after their 10th), so every K
is scored on identical data.

  .venv/bin/python scripts/fewshot_eval.py
"""
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cardio_audio import predictor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KS = [0, 1, 3, 5, 10]
MAX_RUNNERS = 80         # eligible test runners to evaluate (runtime cap)
MAX_EVAL_RUNS = 15       # eval runs per runner
CONTEXT_RESERVE = 10     # first 10 runs are context-only; eval = runs[10:]

with open(os.path.join(HERE, "data", "pace_model.pkl"), "rb") as f:
    bundle = pickle.load(f)
clf, kept_feats = bundle["model"], bundle["features"]
keep_idx = [i for i, name in enumerate(predictor.FEATURES) if name in kept_feats]
print(f"model: trained_on={bundle['trained_on']}, features={kept_feats}")

crowd = predictor.load_fitrec_pkl(os.path.join(HERE, "data", "fitrec_runs.pkl"),
                                  max_runners=753)

# identical split derivation to scripts/train_predictor.py (seed 0, 25% test)
rng = np.random.default_rng(0)
ids = rng.permutation(np.arange(len(crowd)))
test_ids = set(ids[: int(len(ids) * 0.25)].tolist())

global_typical = float(np.median(
    [r.duration_min for rid in range(len(crowd)) if rid not in test_ids
     for r in crowd[rid]]))

eligible = [rid for rid in sorted(test_ids)
            if len(crowd[rid]) >= CONTEXT_RESERVE + 3][:MAX_RUNNERS]
print(f"{len(eligible)} test runners with >= {CONTEXT_RESERVE + 3} runs; "
      f"global typical duration {global_typical:.0f} min")

from sklearn.metrics import f1_score

results = {}
for K in KS:
    ys, preds = [], []
    for rid in eligible:
        runs = crowd[rid]
        context = runs[:K]  # the K runs we are "shown"
        typical = (float(np.median([r.duration_min for r in context]))
                   if context else global_typical)
        for run in runs[CONTEXT_RESERVE:CONTEXT_RESERVE + MAX_EVAL_RUNS]:
            X, y = predictor.run_examples(run, context, typical)
            if not len(X):
                continue
            ys.append(y)
            preds.append(clf.predict(X[:, keep_idx]))
    y_all, p_all = np.concatenate(ys), np.concatenate(preds)
    acc = float(np.mean(y_all == p_all))
    f1 = float(f1_score(y_all, p_all, average="macro"))
    results[K] = {"n": int(len(y_all)), "accuracy": acc, "macro_f1": f1}
    print(f"K={K:>2}: n={len(y_all):,}  accuracy={acc:.4f}  macro_f1={f1:.4f}")

out = os.path.join(HERE, "reports")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "fewshot_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"saved -> {out}/fewshot_results.json")

# ---- plot (palette from the project's dataviz conventions) ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ks = list(results)
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
ax.plot(ks, [results[k]["accuracy"] for k in ks], "-o", color="#2a78d6",
        lw=2, ms=6, label="Accuracy")
ax.plot(ks, [results[k]["macro_f1"] for k in ks], "-o", color="#1baf7a",
        lw=2, ms=6, label="Macro F1")
ax.set_xlabel("K — runs of the new runner shown to the model")
ax.set_ylabel("Score on their later runs")
ax.set_title("Few-shot personalization: frozen population model + K-run context")
ax.set_xticks(ks)
ax.grid(color="#e1e0d9", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(out, "fewshot_curve.png"))
print(f"saved -> {out}/fewshot_curve.png")
