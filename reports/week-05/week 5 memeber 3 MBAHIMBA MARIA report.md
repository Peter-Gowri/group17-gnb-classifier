# Report: `test_extreme.cpp`

**Project:** group17-gnb (Gaussian Naive Bayes in C++)
**Author/role (from file header):** Member 3, Week 5
**Purpose:** Verify that inference stays *finite and valid* even when the input numbers are extreme.

---

## 1. Background

A **Gaussian Naive Bayes (GNB)** classifier predicts a class `c` for a sample `x` by computing

```
P(c | x)  ∝  P(c) · ∏_j  N(x_j ; μ_cj, σ²_cj)
```

where `N` is the Gaussian density, `μ_cj` and `σ²_cj` are the per-class, per-feature mean and variance learned in `fit()`, and `P(c)` is the class prior.

Computed literally, this product causes serious numerical problems:

| Problem | Cause |
|---|---|
| **Underflow / overflow** | Multiplying hundreds of tiny (or large) densities drives the result to `0` or `inf`. |
| **Division by zero** | A feature that is constant inside a class has variance 0. |
| **Overflow in the squared distance** | `(x − μ)²` becomes `inf` for huge `x`. |
| **NaN probabilities** | If every class score is `-inf`, normalising the scores gives `-inf − (-inf) = NaN`. |

The standard fix, which this test file checks is in place, is to work in **log space** (`logPosteriors`), clamp variances with a small epsilon, normalise with a log-sum-exp style trick, and define a sensible fallback when all scores are `-inf`.

---

## 2. What the file depends on

| Item | Role |
|---|---|
| `group17-gnb/gaussian_nb.h` | The class under test: `GaussianNB`. |
| `test_utils.h` | Test helpers: `CHECK(cond)`, `CHECK_NEAR(a, b, tol)`, `finishTests(name)`. Also the types `Vector`, `Matrix`, `Labels`. (Not shown, so their exact definitions are assumed.) |
| `<cmath>`, `<limits>` | `std::isfinite`, `std::fabs`. |

### `GaussianNB` API used by the tests

| Method | What the test uses it for |
|---|---|
| `GaussianNB()` / `GaussianNB(1e-9, false)` | Constructors. The first argument looks like the variance-smoothing epsilon; the meaning of the second (`false`) is not visible in this file. |
| `fit(X, y)` | Train on a matrix of samples and integer labels. |
| `logPosteriors(x)` | Per-class log scores for one sample. |
| `predict(x)` | Most likely class id. |
| `predictProba(x)` | Normalised class probabilities. |
| `priors()` | Class prior probabilities. |
| `static logGaussianPdf(x, mean, var)` | Log of the 1-D Gaussian density. |

### Helper defined in this file: `validProba(p)`

Returns `true` only if the probability vector `p`:

1. has every entry finite, and within `[0, 1]`, and
2. sums to 1 within `1e-9`.

Almost every test uses it as the definition of "a valid answer".

---

## 3. Test-by-test explanation

### Test 1: Wide model (1000 features)

**Setup:** 40 samples, 1000 features, two classes (even rows → class 0, odd rows → class 1). Class 0 values sit near `0.0` and class 1 values near `1.0`, with small deterministic variation `0.01 · ((i·7 + j·3) % 11)`.

**Why it is hard:** With 1000 features, the per-class scores are sums of 1000 log terms, so they reach very large magnitudes. A direct product of 1000 densities would underflow to `0` (or overflow).

**Checks:**

- `logPosteriors(X[0])` is finite for both classes.
- `predict(X[0]) == 0` and `predict(X[1]) == 1`: the classifier is still *correct*.
- `predictProba(X[0])` is a valid distribution.
- `predictProba(X[0])[0] > 0.99`: the right class is confidently chosen, which proves the log-space computation preserved the information.

### Test 2: Sample very far from both classes

**Setup:** A vector of 1000 values, all `1e6`, far outside the training data.

**Checks:** Log scores are finite, and `predictProba` still returns a valid probability vector. The squared distances are about `1e12` per feature, huge but still representable as a `double`.

### Test 3: Squared distance overflows

**Setup:** A vector of 1000 values, all `1e200`.

**Why it is hard:** `(1e200)² = 1e400`, which exceeds the maximum `double` (~`1.8e308`), so the squared distance becomes `inf` and **both class scores become `-inf`**.

**Expected behaviour (from the comment):** The code must not produce `NaN`; it falls back to the **class priors**.

**Checks:**

- `predictProba(huge)` is a valid distribution.
- `ph[0]` equals `priors()[0]` within `1e-12`: with no usable evidence, the model returns its prior belief.

### Test 4: Tiny variances (nearly constant feature)

**Setup:** 6 samples, 2 features, 2 classes.

- Feature 0 is **constant within each class** (`1.0` for class 0, `5.0` for class 1), so the raw variance is 0, and only the epsilon `1e-9` keeps it positive.
- Feature 1 varies (`0.1 · i`).
- The model is constructed with `GaussianNB tiny(1e-9, false)`.

**Why it is hard:** Dividing by a variance of 0 gives `inf`/`NaN`. Even with epsilon `1e-9`, the density is extremely sharp.

**Checks:**

- Log scores are finite for a training point.
- `predict(X2[0]) == 0` and `predict(X2[5]) == 1`: classification is still right.
- `predictProba` is valid for a training point.
- For the unusual point `(0, 0)`, which is far from both classes on feature 0, the probability is still `>= 0` (i.e. not `NaN`).

### Test 5: The density function itself

Directly tests `GaussianNB::logGaussianPdf(x, mean, var)`:

| Check | Meaning |
|---|---|
| `logGaussianPdf(0, 0, 1) ≈ -0.9189385332046727` | Matches the closed form `-0.5 · ln(2π)` (value of the standard normal log-density at its peak). |
| `isfinite(logGaussianPdf(1, 0, 0))` | A variance of 0 is **clamped** to a small positive value instead of dividing by zero. |
| `logGaussianPdf(10, 0, 1) < logGaussianPdf(1, 0, 1)` | Sanity check: points farther from the mean are less likely. |

### Test 6: Ties

**Setup:** 4 one-feature samples where both classes have identical data (`{0, 2}` each), so both classes have the same mean, variance and prior (0.5).

**Checks:**

- `predict(1.0) == 0`: on an exact tie, the **lower class id wins** (deterministic tie-breaking).
- `predictProba(1.0)[0] ≈ 0.5` (within `1e-12`): identical classes get equal probability.

---

## 4. Summary table

| # | Scenario | Hazard | Required behaviour |
|---|---|---|---|
| 1 | 1000 features | Underflow of a product of densities | Finite log scores; correct, confident prediction |
| 2 | Input `1e6` | Very large distances | Finite scores; valid probabilities |
| 3 | Input `1e200` | Squared distance overflows → all scores `-inf` | Valid probabilities equal to the priors |
| 4 | Near-zero variance | Divide by (almost) zero | Finite scores; correct classes; valid probabilities |
| 5 | `logGaussianPdf` | Formula accuracy, zero variance | Exact constant; clamped variance; monotonic decay |
| 6 | Identical classes | Equal scores | Lower class id wins; probability 0.5 |

---

## 5. How the test runs

- Each `CHECK(...)` records a pass or fail; `CHECK_NEAR(a, b, tol)` compares two numbers within a tolerance.
- `main()` ends with `return finishTests("test_extreme");`, which (presumably) prints a summary and returns a non-zero exit code if any check failed, so the test can be used in a build system or CI.

---

## 6. Takeaways

- The test treats **numerical robustness** as a requirement: no `NaN`, no `inf` leaking into probabilities, and probabilities always in `[0, 1]` and summing to 1.
- It confirms the implementation uses **log-space arithmetic**, **variance clamping/smoothing**, a **prior fallback** when all scores are `-inf`, and **deterministic tie-breaking**.
- Together, these cases guard against the most common ways a Gaussian Naive Bayes implementation breaks in practice.

> **Note:** This report is based only on `test_extreme.cpp`. Details of `gaussian_nb.h` and `test_utils.h` (such as the second constructor argument and the exact behaviour of `finishTests`) are inferred from how they are used here.
