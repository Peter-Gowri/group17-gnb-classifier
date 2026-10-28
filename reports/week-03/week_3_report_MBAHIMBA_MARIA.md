# Gaussian Naive Bayes Test Suite: Brief Report

## Overview

These four files form the **verification layer** for a C++ Gaussian Naive Bayes (GNB) classifier (`group17-gnb`). The goal is to prove the C++ model gives the **same answers as scikit-learn's `GaussianNB`**, which is treated as the ground truth.

| File | Role |
|---|---|
| `generate_reference.py` | Python script that runs scikit-learn on the Wine dataset and writes the correct answers to a C++ header |
| `reference_wine.h` | Auto-generated header holding those answers (do not edit by hand) |
| `test_gnb-1.cpp` | Tests the model on the **Iris** dataset, plus error handling and edge cases |
| `test_wine.cpp` | Tests the model on the **Wine** dataset against `reference_wine.h` |

## How It Fits Together

```
generate_reference.py ──(scikit-learn)──► reference_wine.h ──► test_wine.cpp
                                                               test_gnb-1.cpp (Iris numbers hard-coded)
                                   both tests ──► C++ GaussianNB, metrics, evaluation, dataset loader
```

## What the Model Does

Gaussian Naive Bayes classifies a sample by assuming each feature follows a normal distribution within each class:

1. **Fit:** compute each class's prior, and each feature's mean and variance per class.
2. **Predict:** compute a log posterior score per class (prior + sum of per-feature Gaussian log-likelihoods) and pick the highest.
3. **Smoothing:** a tiny value (`var_smoothing = 1e-9` times the largest variance) is added to every variance to avoid division by zero. The C++ `GaussianNB(1e-9, true)` copies scikit-learn's rule exactly.

## File Details

### `generate_reference.py`
- Loads the Wine dataset (178 samples, 13 features, 3 classes) and fits scikit-learn's `GaussianNB`.
- Writes `tests/reference_wine.h` containing priors, means, variances, effective epsilon, accuracy, confusion matrix, and log-likelihoods/probabilities for three sample rows (0, 70, 150, one per class).
- Optional `--write-csv` flag also exports `examples/data/wine.csv`.
- Needs `pip install scikit-learn numpy`; run from the repo root.

### `reference_wine.h`
- Namespace `refwine` of constants copied from scikit-learn, such as the Wine accuracy of **0.98876** (≈ 98.9%) and the confusion matrix `{{58,1,0},{0,70,1},{0,0,48}}`.

### `test_gnb-1.cpp` (Iris)
1. **Fit check:** model is fitted, with 3 classes and 4 features. Effective epsilon ≈ `3.0955e-09`.
2. **Log posteriors:** first 3 samples match scikit-learn to within `1e-6`.
3. **Predictions:** accuracy of **0.96** and confusion matrix `{{50,0,0},{0,47,3},{0,3,47}}` match exactly.
4. **Train/test split:** 80/20 split (seed 42) must reach at least 90% accuracy.
5. **Error handling:** predicting before fitting throws `logic_error`. Wrong feature count, empty data, and mismatched label length throw `invalid_argument`.
6. **Zero-variance feature:** a constant feature must not produce NaN or inf, and predictions must still be correct.

### `test_wine.cpp` (Wine)
- **Learned parameters:** priors, means, and variances match scikit-learn (tolerances `1e-12`, `1e-8`, `1e-7`).
- **Predictions:** accuracy and confusion matrix match the reference.
- **Scores and probabilities:** log posteriors and `predictProba` for the three sample rows match.
- **Generalisation:** 5 repeated hold-out splits (mean accuracy ≥ 0.93, each ≥ 0.85) and 5-fold cross-validation (mean ≥ 0.93; scikit-learn gets about 0.972).

## Testing Approach

- Uses `CHECK` and `CHECK_NEAR` macros from `test_utils.h`, with `finishTests()` reporting the result.
- Exact comparisons are used for integers (confusion matrices) and tight tolerances for floating-point values.
- Together the tests cover correctness (against a trusted library), robustness (bad input, zero variance), and generalisation (unseen data).

## Summary

The suite shows the C++ GNB implementation is a faithful match for scikit-learn on two datasets (Iris and Wine), handles edge cases safely, and generalises well to unseen data.
