# `GaussianNB::load` and `test_load.cpp`

**Project:** group17-gnb (Gaussian Naive Bayes) | **Files:** `gnb_load.cpp`, `test_load.cpp`

## 1. What problem does `load` solve?

A trained Gaussian Naive Bayes model is just numbers: per-class counts and priors, plus a mean and a variance for every (class, feature) pair. `GaussianNB::save` writes them to a text file; `GaussianNB::load` reads them back so the model can predict without retraining. Since files can be edited, truncated or corrupted, `load` must never trust its input.

## 2. The file format, with an example

The test's valid file (2 classes, 1 feature) looks like this:

```
GNB-MODEL 1
classes 2 features 1
epsilon 1e-09 relative 0 effective 1e-09
counts 2 2
priors 0.5 0.5
means
2
12
variances
1
4
```

Each section starts with a keyword. Because C++ `operator>>` splits on any whitespace, line breaks do not matter, only the order of the tokens. Meaning of the fields:

- `classes K`, `features D`: model dimensions. Means and variances are K x D matrices (here class 0 has mean 2, variance 1; class 1 has mean 12, variance 4).
- `counts`: training samples per class. `priors`: class probabilities, which must sum to 1.
- `epsilon`, `relative`, `effective`: variance-smoothing settings. From their names, `epsilon` is the requested value, `relative` says whether it is scaled relative to the data, and `effective` is the value actually applied (the exact rules live in `gnb_save.cpp`, which was not provided).

## 3. Walkthrough of `gnb_load.cpp`

### 3.1 Helpers (in an anonymous namespace, so they are private to this file)

- **`bad(path, why)`** is marked `[[noreturn]]` because it always throws. It builds the message `load: 'file' is not a valid model file (reason)` as a `std::runtime_error`. Marking it `[[noreturn]]` lets the compiler know code after a failed check is unreachable.
- **`expectWord(in, word, path)`** reads one token. It fails if the read fails (end of file) or the token is not the expected keyword. This enforces the section order.
- **`readMatrix(in, m, rows, cols, positive, path)`** fills `m` with `rows x cols` numbers. For each value it rejects a failed read (missing or non-numeric text) and non-finite values (`NaN`, infinity, via `std::isfinite`). When `positive` is true (used for variances) it also rejects `v <= 0`.

### 3.2 `load()` step by step

1. **Open:** if the file cannot be opened, throw `cannot open`. This is a different message from "invalid file", so users can tell a wrong path from a bad file.
2. **Header:** read `magic` and `version`; require `GNB-MODEL` and version `1`. The version number lets future formats be rejected cleanly instead of misread.
3. **Dimensions:** `K >= 1` and `D >= 1`. An empty model is meaningless, and later sizes depend on these.
4. **Smoothing settings:** `epsilon` and `effective` must be finite and non-negative; `relative` must be exactly 0 or 1.
5. **Counts:** K integers, each non-negative.
6. **Priors:** K values, each finite and in [0, 1]. The running sum must be within `1e-6` of 1. The tolerance allows for rounding when the numbers were printed as text, but still catches a file such as `0.9 0.5`.
7. **Means and variances:** read as K x D matrices. Variances must be strictly positive because the Gaussian density divides by the variance and takes its logarithm; zero or negative variance would give infinities or `NaN` predictions.

All values above go into **local variables** (`K`, `D`, `eps`, `counts`, `priors`, `means`, `variances`, and so on).

### 3.3 The commit step

Only after every check has passed does the function copy the locals into the members (`epsilon_`, `relative_`, `effEpsilon_`, `numClasses_`, `numFeatures_`, `counts_`, `priors_`, `means_`, `variances_`) and set `fitted_ = true`. This is the **strong exception guarantee**: if `load` throws, the object is exactly as it was before. A model that was already fitted keeps working, and an unfitted one stays unfitted. The assignments are copies of standard containers, so the commit phase is not expected to fail midway for any reason related to the file.

## 4. Walkthrough of `test_load.cpp`

**Helpers.** `writeFile` saves a string to disk. `loadThrows(m, text)` writes `text` to a temporary file, calls `m.load`, records whether a `std::runtime_error` was thrown, deletes the file and returns the result. `GOOD` is the valid file shown in section 2.

**Valid load.** After loading `GOOD`, the test checks `isFitted()`, the class and feature counts, a prior (0.5), a mean (12), a variance (4), a class count (2) and the effective epsilon (1e-9), using `CHECK` and `CHECK_NEAR` from `test_utils.h`.

**Prediction sanity check.** For one feature the log score of class c is `ln(prior) - 0.5*ln(2*pi*var) - (x - mean)^2 / (2*var)`.

| Input x | Class 0 (mean 2, var 1) | Class 1 (mean 12, var 4) | Winner |
|---|---|---|---|
| 2.5 | about -1.74 | about -13.6 | 0 |
| 11.0 | about -42.1 | about -2.43 | 1 |

The test asserts these winners, which proves the numbers were loaded into the right places and not just stored.

**Missing file.** Loading `no_such_model_file.txt` must throw, and the fresh model `a` must remain unfitted.

**Corrupt files.** Eight inputs are fed to the already-fitted model `m`, and each must throw:

| Input | Check that catches it |
|---|---|
| empty file | header read fails |
| `WRONG 1` | wrong magic word |
| `GNB-MODEL 2` | unsupported version |
| `classes 0` | `K < 1` |
| only one variance given | truncated matrix read |
| priors `0.9 0.5` | sum is not 1 |
| variance `-4` | variance must be positive |
| mean `abc` | non-numeric value |

**Rollback proof.** After all the failures, the test confirms `m` is still fitted, its mean is still 12, and it still predicts class 1 for 11.0. This verifies the commit-last design.

## 5. Strengths and limits

- **Strengths:** thorough validation, clear error messages naming the file and the reason, and an atomic update.
- **Gaps in the checks:** trailing garbage after the last variance is ignored; counts are not cross-checked against priors; there is no upper bound on `K` and `D`, so a hostile file could force a huge allocation.
- **Gaps in the tests:** the tests check only the exception type, not its message, and they do not test an invalid `relative` flag, a negative `epsilon`, a negative count, or `NaN` values, although the code handles them. The rollback check inspects only one mean and one prediction rather than every member.
