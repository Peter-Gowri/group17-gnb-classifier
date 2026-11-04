#!/usr/bin/env python3
"""compare_with_sklearn.py -- MEMBER 5 (Week 5). The final comparison of our C++ classifier with scikit-learn.

For every dataset it
  1. runs   gnb_main <csv> --metrics   (our program: train and test on ALL rows, print five numbers),
  2. computes the same five numbers with scikit-learn GaussianNB(var_smoothing=1e-9),
  3. prints a table and stops with an error if any number differs by more than 1e-9.
It also shows 5-fold cross-validation accuracy of both programs (the folds are different, so those two only agree roughly).

Run from the repo root, after building:
    python tests/compare_with_sklearn.py build/gnb_main            (Linux / macOS)
    python tests/compare_with_sklearn.py build\\gnb_main.exe        (Windows)
Needs: pip install scikit-learn numpy
The table is also written to reports/week-05/comparison_table.md
"""
import subprocess
import sys

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB

exe = sys.argv[1] if len(sys.argv) > 1 else "build/gnb_main"
TOL = 1e-9
DATASETS = [("Iris", load_iris, "examples/data/iris.csv"),
            ("Wine", load_wine, "examples/data/wine.csv"),
            ("Breast cancer", load_breast_cancer, "examples/data/breast_cancer.csv")]


def cpp_metrics(csv):
    out = subprocess.run([exe, csv, "--metrics"], capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith("METRICS,")][0].split(",")[1:]
    return [float(v) if v != "NA" else None for v in line]


def cpp_cv(csv):
    """mean and std of the 5-fold accuracy printed by our program (rows 'mean' and 'std')"""
    out = subprocess.run([exe, csv, "--cv", "5", "--smooth"], capture_output=True, text=True, check=True).stdout
    vals = {}
    for l in out.splitlines():
        parts = l.split()
        if len(parts) >= 2 and parts[0] in ("mean", "std"):
            vals[parts[0]] = float(parts[1])
    return "%.4f +/- %.4f" % (vals["mean"], vals["std"])


names = ["accuracy", "balanced accuracy", "kappa", "macro F1", "ROC AUC"]
rows, worst, ok = [], 0.0, True
for title, loader, csv in DATASETS:
    d = loader()
    X, y = d.data, d.target
    model = GaussianNB(var_smoothing=1e-9).fit(X, y)
    p = model.predict(X)
    skl = [(p == y).mean(), balanced_accuracy_score(y, p), cohen_kappa_score(y, p), f1_score(y, p, average="macro")]
    if len(np.unique(y)) == 2:
        jll = model._joint_log_likelihood(X)
        skl.append(roc_auc_score(y, jll[:, 1] - jll[:, 0]))
    else:
        skl.append(None)
    cpp = cpp_metrics(csv)
    for n, a, b in zip(names, cpp, skl):
        if a is None and b is None:
            rows.append((title, n, "n/a", "n/a", "-"))
            continue
        diff = abs(a - b)
        worst = max(worst, diff)
        ok = ok and diff <= TOL
        rows.append((title, n, "%.10f" % a, "%.10f" % b, "%.1e" % diff))
    cv_skl = cross_val_score(GaussianNB(var_smoothing=1e-9), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    rows.append((title, "5-fold CV accuracy (different folds)", cpp_cv(csv),
                 "%.4f +/- %.4f" % (cv_skl.mean(), cv_skl.std(ddof=1)), "-"))

lines = ["| Dataset | Measure | C++ (ours) | scikit-learn | Difference |", "|---|---|---|---|---|"]
lines += ["| %s | %s | %s | %s | %s |" % r for r in rows]
table = "\n".join(lines)
print(table)
print("\nLargest difference: %.2e   (limit %.0e)  ->  %s" % (worst, TOL, "ALL MATCH" if ok else "MISMATCH"))
try:
    with open("reports/week-05/comparison_table.md", "w") as f:
        f.write("# Comparison with scikit-learn (full data, trained and tested on all rows)\n\n" + table + "\n\nLargest difference: %.2e\n" % worst)
    print("wrote reports/week-05/comparison_table.md")
except OSError:
    pass
sys.exit(0 if ok else 1)
