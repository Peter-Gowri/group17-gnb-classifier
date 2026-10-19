# Week 2 Contribution – fit() with Input Validation

**Member:** Olanya Steven
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 2
**Task:** Training Module — fit() with Input Validation (Dataset: Iris)

## 1. Introduction

Week 1 delivered three separate `GaussianNB` methods — `computePriors()`, `computeMeans()`, and `computeVariances()` — each verified individually against hand-calculated examples and against scikit-learn's reference output. Week 2's task was `fit()`: the single entry point that validates its input, runs the three Week 1 methods in the correct order, and marks the model as trained.

## 2. Why Validation Belongs in `fit()`, Not the Caller

The three Week 1 methods have a strict dependency order — `computeVariances()` requires `computeMeans()` to have already run, since it needs the per-class means to compute squared deviations from them. Rather than trusting every future caller to know this order and to have already checked their input is well-formed, `fit()` centralises both concerns in one place.

## 3. Implementation

```cpp
void GaussianNB::fit(const Matrix& X, const Labels& y) {
    if (X.empty()) throw std::invalid_argument("fit: X is empty");
    if (X.size() != y.size()) throw std::invalid_argument("fit: X and y have different sizes");
    if (X[0].empty()) throw std::invalid_argument("fit: samples have no features");
    for (size_t i = 0; i < X.size(); ++i) {
        if (X[i].size() != X[0].size()) throw std::invalid_argument("fit: rows have different lengths");
        if (y[i] < 0) throw std::invalid_argument("fit: class ids must be >= 0");
    }
    computePriors(y);
    computeMeans(X, y);
    computeVariances(X, y);
    fitted_ = true;
}
```

Five checks run before any computation starts:

1. `X` is non-empty.
2. `X` and `y` have the same number of rows.
3. The first sample actually has at least one feature (`X[0]` isn't empty) — this matters because `numFeatures_` is derived from `X[0].size()`, and an empty feature vector would silently produce a model with zero features.
4. Every row has the same length as the first — catches a malformed dataset where rows have inconsistent widths before it causes an out-of-range access deep inside `computeMeans()`.
5. No class id is negative — `computePriors()`/`computeMeans()` use class ids directly as array indices, so a negative id would be undefined behaviour rather than a clean error.

Only after all five checks pass does `fit()` call the three Week 1 methods in their required order, then set `fitted_ = true`. That flag is what `gnb_inference.cpp`'s `logPosteriors()` checks before doing anything — without it being set correctly, every prediction would fail even with perfectly correct priors, means, and variances underneath.

## 4. Testing

No new test file was submitted for this module this week — per the Week 2 task guide, `fit()`'s correctness is validated as part of Lyndon's whole-model test (`test_gnb.cpp`), which exercises the empty-input, size-mismatch, unfitted-model, and wrong-feature-count error paths directly, in addition to checking `fit()`'s output matches scikit-learn's actual priors, means, and variances to within 1e-9 on the full Iris dataset.

## 5. Class Structure

- Class used: `GaussianNB`.
- New data member this week (private): `fitted_` (a bool).
- New function (public): `fit()`.
- Private/public: `fitted_` is private and only set inside `fit()`, so no outside code can mark a model "trained" without it actually having been trained.

## 6. Importance to the Classifier

`fit()` is the method every caller of `GaussianNB` actually uses — Peter's `examples/main.cpp`, and Naturinda's inference module, both depend on a model that has been correctly validated and marked as fitted before they touch it. Centralising the validation and the call order here means no downstream module has to re-derive or re-check either.

## 7. Summary

1. `fit(X, y)` validates its input — emptiness, size mismatch, feature consistency, and non-negative class ids — before computing anything.
2. It then calls `computePriors()`, `computeMeans()`, and `computeVariances()` in their required order.
3. `fitted_` is set `true` only after a fully successful fit, which `logPosteriors()` depends on to reject predictions from an untrained model.
4. Correctness is verified through Lyndon's `test_gnb.cpp`, which exercises both the error paths and the numerical output against scikit-learn.

## References

1. Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill. Chapter 6: Bayesian Learning.
2. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html

