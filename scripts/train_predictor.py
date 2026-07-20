"""Train the pace-change predictor on a synthetic population and evaluate on
runners the model has never seen. Swap in load_fitrec(...) for real data.

  .venv/bin/python scripts/train_predictor.py
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cardio_audio import predictor
from cardio_audio.runs import population

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_FRAC = 0.25

ap = argparse.ArgumentParser()
ap.add_argument("--fitrec", metavar="PKL", nargs="?",
                const=os.path.join(HERE, "data", "fitrec_runs.pkl"),
                help="train on real FitRec runners (default: data/fitrec_runs.pkl)")
ap.add_argument("--max-runners", type=int, default=600,
                help="cap runners (real data is large)")
ap.add_argument("--synthetic-runners", type=int, default=48)
ap.add_argument("--balanced", action="store_true",
                help="class-balanced sample weights (matched comparison with "
                     "the class-weighted transformer)")
args = ap.parse_args()

if args.fitrec:
    print(f"Loading real FitRec population from {args.fitrec}…")
    crowd = predictor.load_fitrec_pkl(args.fitrec, max_runners=args.max_runners)
    tag = "fitrec-v1"
else:
    print(f"Generating population: {args.synthetic_runners} synthetic runners…")
    crowd = population(n_runners=args.synthetic_runners, seed=11)
    tag = "synthetic-v1"
X, y, g = predictor.build_dataset(crowd)
print(f"  {len(X):,} examples from {len(crowd)} runners "
      f"({np.isnan(X).mean():.0%} missing feature values)")

# drop features that are entirely missing for this data source (e.g. cadence
# in FitRec) — an all-NaN column has no bins for the tree learner
finite_frac = np.mean(np.isfinite(X), axis=0)
keep = finite_frac > 0.01
feat_names = [f for f, k in zip(predictor.FEATURES, keep) if k]
if not keep.all():
    dropped = [f for f, k in zip(predictor.FEATURES, keep) if not k]
    print(f"  dropping all-missing features: {dropped}")
    X = X[:, keep]
print(f"  label mix: " + ", ".join(
    f"{c} {np.mean(y == i):.0%}" for i, c in enumerate(predictor.CLASSES)))

# split by runner, never by row — we care about generalizing to new people
rng = np.random.default_rng(0)
runners = rng.permutation(np.unique(g))
test_ids = set(runners[: int(len(runners) * TEST_FRAC)])
te = np.isin(g, list(test_ids))
tr = ~te
print(f"  train {tr.sum():,} rows / {len(runners) - len(test_ids)} runners · "
      f"test {te.sum():,} rows / {len(test_ids)} unseen runners")

if args.balanced:
    counts = np.bincount(y[tr])
    sw = (len(y[tr]) / (3.0 * counts))[y[tr]]
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=4,
        l2_regularization=1.0, random_state=0)
    clf.fit(X[tr], y[tr], sample_weight=sw)
    tag += "-balanced"
else:
    clf = predictor.train(X[tr], y[tr])

from sklearn.metrics import classification_report, f1_score
pred = clf.predict(X[te])
majority = np.full_like(y[te], np.bincount(y[tr]).argmax())
print(f"\nHeld-out runners — accuracy {np.mean(pred == y[te]):.3f} "
      f"(majority-class baseline {np.mean(majority == y[te]):.3f})")
print(f"macro F1 {f1_score(y[te], pred, average='macro'):.3f} "
      f"(baseline {f1_score(y[te], majority, average='macro'):.3f})")
print(classification_report(y[te], pred, target_names=predictor.CLASSES))

from sklearn.inspection import permutation_importance
imp = permutation_importance(clf, X[te], pred, n_repeats=5, random_state=0)
order = np.argsort(-imp.importances_mean)
print("What the model leans on (permutation importance):")
for i in order[:6]:
    print(f"  {feat_names[i]:<18} {imp.importances_mean[i]:.3f}")

out = os.path.join(HERE, "data",
                   "pace_model_balanced.pkl" if args.balanced else "pace_model.pkl")
with open(out, "wb") as f:
    pickle.dump({"model": clf, "features": feat_names,
                 "classes": predictor.CLASSES, "trained_on": tag}, f)
print(f"\nSaved model ({tag}) -> {out}")
