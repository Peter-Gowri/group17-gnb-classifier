# Week 1 Contribution – logGaussianPdf() and Its Unit Tests

**Member:** Naturinda Mackline
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 1
**Task:** Gaussian probability density — `logGaussianPdf()` and `test_inference.cpp` (Dataset: Iris)

## 1. Introduction

A Gaussian Naive Bayes classifier assumes that, within each class, every feature follows a normal (Gaussian) distribution. To classify a sample, the model must repeatedly ask: *how likely is this feature value, given the mean and variance learned for this class?* Week 1's task was to implement the function that answers that question — the Gaussian probability density — and to prove it correct with unit tests. This is the lowest-level building block of the classifier: Week 2's `logPosteriors()` and `predict()` are built directly on top of it.

## 2. The Mathematics

The Gaussian probability density function for a value x, with mean μ and variance σ², is:

    f(x) = 1 / sqrt(2πσ²) · exp( −(x − μ)² / (2σ²) )

Taking the natural logarithm of both sides turns the product into a sum and removes the exponential:

    log f(x) = −½ · log(2πσ²) − (x − μ)² / (2σ²)

This logarithmic form is what the code computes. It is preferred over the raw density for numerical stability: a Naive Bayes model multiplies one density per feature, and multiplying many small numbers quickly underflows to zero in floating-point arithmetic. In log-space those products become sums, which stay well-behaved. This directly addresses the project requirement of *numerical stability*.

## 3. Implementation: `logGaussianPdf()`

```cpp
double GaussianNB::logGaussianPdf(double x, double mean, double var) {
    const double PI = 3.14159265358979323846;
    double diff = x - mean;
    return -0.5 * std::log(2.0 * PI * var) - (diff * diff) / (2.0 * var);
}
```

Design notes:

- **Direct translation of the formula.** The first term, `-0.5 * std::log(2.0 * PI * var)`, is the normalising constant; the second term, `(diff * diff) / (2.0 * var)`, is the penalty for how far x lies from the mean.
- **`diff` computed once.** `x - mean` is stored in a local variable and reused, which keeps the line readable and avoids repeating the subtraction.
- **High-precision constant.** π is written to 20 decimal places so the result is accurate to full `double` precision, rather than relying on a rounded value like 3.14.
- **Static method.** The function depends only on its three arguments and not on any fitted model state, so it can be called as `GaussianNB::logGaussianPdf(...)` without an object. This also makes it easy to test in isolation.
- **Assumption on variance.** The formula requires `var > 0`; a variance of zero would divide by zero. The function therefore expects the caller to supply a valid, positive variance and does not itself repair bad input.

## 4. Testing: `test_inference.cpp`

The tests use the group's shared test helpers (`CHECK`, `CHECK_NEAR`, `finishTests` from `test_utils.h`). Each expected value is derived by hand from the formula, so the tests verify the code against the mathematics rather than against itself.

| # | Test | Expected result | Why it matters |
|---|------|-----------------|----------------|
| 1 | `x = 0, mean = 0, var = 1` | −0.9189385332 (= −½·log 2π) | Peak of the standard normal: the distance term is zero, leaving only the normalising constant |
| 2 | `x = 5, mean = 5, var = 1` | −0.9189385332 | Same peak with a shifted mean; shows only the distance from the mean matters, not the absolute position |
| 3 | `x = 1, mean = 0, var = 1` | −1.4189385332 | One standard deviation away: the value drops by exactly 0.5 |
| 4 | `x = 0, mean = 0, var = 4` | −½·log(2π·4) | Wider spread gives a lower, flatter peak, confirming variance is applied correctly |
| 5 | `density(0.1) > density(3.0)`, mean 0, var 1 | true | Sanity check: values near the mean must be more likely than values far from it |

Tests 1–4 use `CHECK_NEAR` with a tolerance of 1e-9, the appropriate way to compare floating-point numbers instead of using exact equality. Test 5 uses `CHECK` for a qualitative property that must hold regardless of exact values. Together they cover the peak value, mean-shift invariance, the distance penalty, the effect of variance, and overall monotonic behaviour.

## 5. Importance to the Classifier

The Gaussian density is the likelihood term in Bayes' rule: it is how the model converts a measured feature (for example, an Iris petal length) into evidence for or against each class. Every prediction the classifier will ever make passes through this function, so an error here would silently corrupt every downstream result. Verifying it first, with independent hand-derived test values, gives the rest of the team a trusted foundation. In Week 2 it is called inside `logPosteriors()`, once per feature per class.

## 6. Summary

1. `logGaussianPdf()` implements the logarithm of the Gaussian density: −½·log(2πσ²) − (x − μ)² / (2σ²).
2. Working in log-space prevents numerical underflow when many per-feature likelihoods are combined, supporting the project's numerical-stability requirement.
3. Five unit tests verify the peak value, mean-shift invariance, the one-standard-deviation drop, the effect of a larger variance, and that density falls as distance from the mean grows.
4. The function expects a positive variance and is the foundation for Week 2's `logPosteriors()` and `predict()`.

## References

1. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
2. cppreference.com. (n.d.). *std::log* — C++ Standard Library reference. https://en.cppreference.com/

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Assisted with implementing `logGaussianPdf()` in `gnb_inference.cpp` and writing the unit tests in `test_inference.cpp`, and with drafting this report.
- Reason: To ensure the density formula was derived and implemented correctly and that the tests were checked against hand-computed values.