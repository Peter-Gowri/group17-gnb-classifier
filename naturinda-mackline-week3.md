# Week 3 Contribution – predictProba() and Numerical Safety

**Member:** Naturinda Mackline
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 3
**Task:** Class probabilities — `predictProba()`, numerical-stability hardening of `logGaussianPdf()`, and `test_proba.cpp` (Dataset: Iris)

## 1. Introduction

By the end of Week 2 the classifier could say *which* class a sample most likely belongs to. Week 3 extends it to say *how confident* it is: `predictProba()` returns a proper probability for every class, so that the values are in [0, 1] and sum to 1. The week also hardened the Week 1 density function against degenerate variances, and added a test suite that checks the new behaviour against scikit-learn's reference output and against deliberately extreme inputs. This directly covers the project requirements *Bayes probability calculation* and *numerical stability*.

## 2. The Mathematics: From Log Scores to Probabilities

`logPosteriors()` (Week 2) returns, for each class c, an unnormalised log score s_c = log prior(c) + Σ log f(x_j | c). Bayes' rule says the true posterior is these scores exponentiated and normalised:

    P(c | x) = exp(s_c) / Σ_k exp(s_k)

This is the softmax function. Computed literally, it fails in practice: log scores on real data can be very negative (for example −1000), and `exp(−1000)` underflows to exactly 0 in floating point, so every term becomes 0 and the division is 0/0 = NaN.

The fix uses the identity that subtracting the same constant from every score does not change the result:

    P(c | x) = exp(s_c − m) / Σ_k exp(s_k − m),   where m = max_k s_k

After the shift, the best class contributes exp(0) = 1, so the denominator is always at least 1 and can never be zero. All other terms lie in (0, 1], so nothing overflows either. This is the standard "log-sum-exp" stabilisation trick.

## 3. Implementation: `predictProba()`

```cpp
Vector GaussianNB::predictProba(const Vector& x) const {
    Vector scores = logPosteriors(x);
    double largest = -std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < scores.size(); ++c)
        if (scores[c] > largest) largest = scores[c];
    if (std::isinf(largest)) return priors_;  // no class can explain x: fall back to the priors

    Vector p(scores.size(), 0.0);
    double sum = 0.0;
    for (size_t c = 0; c < scores.size(); ++c) {
        p[c] = std::exp(scores[c] - largest);
        sum += p[c];
    }
    for (size_t c = 0; c < p.size(); ++c) p[c] /= sum;
    return p;
}

Matrix GaussianNB::predictProba(const Matrix& X) const {
    Matrix out;
    out.reserve(X.size());
    for (size_t i = 0; i < X.size(); ++i) out.push_back(predictProba(X[i]));
    return out;
}
```

Design notes:

- **Reuses `logPosteriors()`.** The single-sample version starts by calling Week 2's method, so it inherits its guards: an unfitted model throws `std::logic_error` and a wrong feature count throws `std::invalid_argument`. No validation code is duplicated.
- **Find the maximum, then shift.** One pass finds the largest score; the next computes `exp(score − largest)` and accumulates the sum; the last divides each entry by the sum.
- **Never-seen classes get probability exactly 0.** `logPosteriors()` scores a zero-prior class as −∞, and `exp(−∞)` is exactly 0, so such a class contributes nothing and ends with probability 0.0 with no special-case code.
- **Fallback when every class is impossible.** If even the best score is infinite (for example a far-away outlier whose log density overflows for every class), subtracting it would give −∞ − (−∞) = NaN. The function detects this with `std::isinf(largest)` and returns the class priors instead, a valid probability vector that reflects what the model knew before seeing the sample.
- **Matrix overload.** As with `predict()`, the batch version simply calls the single-sample version once per row, so behaviour and error handling are identical for one sample or many.

## 4. Implementation: Hardening `logGaussianPdf()`

```cpp
double GaussianNB::logGaussianPdf(double x, double mean, double var) {
    const double PI = 3.14159265358979323846;
    if (var < 1e-300) var = 1e-300;  // a zero (or negative) variance would give NaN; this keeps the result finite
    double diff = x - mean;
    return -0.5 * std::log(2.0 * PI * var) - (diff * diff) / (2.0 * var);
}
```

In Week 1 the function assumed the caller would always pass a positive variance. A variance of 0 occurs naturally when a feature is constant within a class (and the model is trained without smoothing); it makes the formula divide by zero, and a negative variance makes `std::log` return NaN. Week 3 adds a single-line floor of 1e-300, the smallest practical positive value. Normal inputs are completely unaffected (the unit test from Week 1 still passes), while degenerate inputs now produce a finite, very low density instead of NaN or infinity propagating through the whole model.

## 5. Testing: `test_proba.cpp`

The suite uses the shared helpers (`CHECK`, `CHECK_NEAR`, `finishTests`) and is organised into seven groups of checks. The model is trained on the full Iris dataset with a smoothing value of 1e-9, the same as scikit-learn's default.

| # | Test | What it proves |
|---|------|----------------|
| 1 | Four Iris rows (0, 70, 77, 133) compared with scikit-learn's `predict_proba`, tolerance 1e-9, plus matching predicted class | The implementation agrees with an independent reference, including *uncertain* samples where the probability is split between two classes (for example rows 70 and 133), not just easy ones |
| 2 | All 150 rows: output has 150 rows, every probability is in [0, 1], each row sums to 1 (tolerance 1e-12), and the largest probability matches `predict()` | `predictProba()` and `predict()` are consistent with each other everywhere, not just on selected rows |
| 3 | Extreme outlier (every feature = 1e6), where scores are around −1e13 | The max-shift works: all outputs are finite and still sum to 1 even though a naive `exp()` would return 0 |
| 4 | Model trained with zero smoothing so both variances are exactly 0, queried at 1e10 | When every class scores −∞, the function returns the priors (0.5 / 0.5) instead of NaN |
| 5 | Training labels {0, 0, 2, 2} so class 1 never occurs | The missing class has probability exactly 0.0, and the remaining two sum to 1 |
| 6 | `logGaussianPdf` with variance 0 and −5 returns finite values; the normal case (0, 0, 1) is still −0.9189385332 | The variance floor works and does not change normal behaviour |
| 7 | `predictProba` on an unfitted model throws `std::logic_error`; wrong feature count throws `std::invalid_argument` | Error handling is inherited correctly from `logPosteriors()` |

Together these cover correctness against a trusted reference, mathematical invariants (range and sum to 1), and the three failure modes that a naive implementation gets wrong: underflow, all-impossible classes, and degenerate variance.

## 6. Importance to the Classifier

A class label alone hides how sure the model is. Probabilities allow the group to tell a confident prediction (row 0: probability essentially 1) from a borderline one (row 133: about 0.71 versus 0.29), and they are the natural input for the model-evaluation work in later weeks. Making the computation numerically safe matters because the failure mode of a naive softmax is silent: it produces NaN rather than an error, which would corrupt any metric computed from it. By matching scikit-learn on both easy and uncertain samples, the tests give the team evidence that the from-scratch implementation behaves like the established library.

## 7. Summary

1. `predictProba()` converts the log scores into probabilities using a softmax with the maximum subtracted first, so the denominator can never be zero.
2. Classes never seen in training get a probability of exactly 0, and if no class can explain a sample the function falls back to the priors rather than returning NaN.
3. `logGaussianPdf()` now floors the variance at 1e-300, so zero or negative variances give finite results while normal inputs are unchanged.
4. `test_proba.cpp` checks agreement with scikit-learn on four samples (including uncertain ones), the range-and-sum invariants on all 150 Iris rows, an extreme outlier, the all-impossible case, a missing class, the variance guard, and error handling.

## References

1. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
2. cppreference.com. (n.d.). *std::exp*, *std::isinf*, *std::numeric_limits* — C++ Standard Library reference. https://en.cppreference.com/

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Assisted with implementing `predictProba()` and the variance guard in `gnb_inference.cpp`, designing the tests in `test_proba.cpp`, and drafting this report.
- Reason: To ensure probabilities are numerically stable and well-defined for edge cases (underflow, impossible classes, zero variance) and to verify the results against scikit-learn.