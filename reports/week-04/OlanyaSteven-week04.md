# Week 4 Contribution – scikit-learn References and the Save/Load Round-Trip Test

**Member:** Lyndon Bwambale (Member 5)
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 4
**Task:** Testing and scikit-learn comparison (Datasets: Iris and Wine)
**Files:** `tests/generate_reference.py`, `tests/reference_week4.h`, `tests/test_modelio.cpp`

## 1. Objective

Week 4 added three things that need an independent check: saving and loading a trained model (Members 2 and 3), better metrics (Member 4) and a dataset summary (Member 1). My objective was to provide correct answers from scikit-learn for the new features, and to test the whole save → load path by training a model, saving it, loading it into a new model and proving the two behave identically.

## 2. What I implemented

1. **`generate_reference.py`.** A Python script that fits scikit-learn's `GaussianNB(var_smoothing=1e-9)` and writes the correct answers into C++ header files, so no number is typed by hand. This week it also writes `reference_week4.h`.
2. **`reference_week4.h`.** The generated constants in the namespace `refweek4`: a 10-sample example with its balanced accuracy and kappa, the balanced accuracy and kappa of Iris and Wine, and the minimum, maximum, mean and standard deviation of each Iris feature.
3. **`test_modelio.cpp`.** The round-trip test, described in Section 4.

## 3. How it works (with the mathematics)

**Balanced accuracy** is the mean of the recall of each class, so a small class counts as much as a big one. Worked example, the 10-sample case in `reference_week4.h` (true 0,0,0,0,0,0,1,1,2,2; predicted 0,0,0,1,0,0,1,2,2,2). The confusion matrix (rows = true class) is

| true \ predicted | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 5 | 1 | 0 |
| 1 | 0 | 1 | 1 |
| 2 | 0 | 0 | 2 |

Recalls: 5/6 = 0.8333, 1/2 = 0.5, 2/2 = 1.0. Balanced accuracy = (0.8333 + 0.5 + 1.0) / 3 = **0.7778**, while plain accuracy would be 8/10 = 0.8.

**Cohen's kappa** measures agreement beyond chance: kappa = (po − pe) / (1 − pe), where po is the observed accuracy and pe the agreement expected by chance. Here po = (5 + 1 + 2) / 10 = 0.8. The row totals are 6, 2, 2 and the column totals 5, 2, 3, so pe = (6×5 + 2×2 + 2×3) / 10² = 40 / 100 = 0.4. Kappa = (0.8 − 0.4) / (1 − 0.4) = **0.6667**. Both values equal scikit-learn's `balanced_accuracy_score` and `cohen_kappa_score`.

For Iris the classes are all the same size (50), so balanced accuracy equals accuracy, 0.96, and kappa = (0.96 − 1/3) / (2/3) = 0.94. For Wine (59, 71, 48 samples): balanced accuracy 0.98966, kappa 0.98294.

**Why the round-trip test can demand exact equality.** A `double` needs up to 17 significant digits to be written to text and read back as the very same number. `save()` writes 17 digits, so after `load()` every value must be equal, not just close. That is why the test uses `==` for priors, means, variances and the epsilon, and `CHECK_NEAR(…, 1e-12)` only for the numbers that come from scikit-learn.

**Relative smoothing.** scikit-learn adds `var_smoothing × (largest feature variance)` to every variance; the C++ model does the same with `GaussianNB(1e-9, true)`, which is why the references and the C++ results agree.

## 4. The tests

`roundTrip(csv, …)` in `test_modelio.cpp` runs these steps for Iris and for Wine:

1. Load the CSV and train model `a` on all rows.
2. `a.save()` to a temporary file, then `load()` it into a new model `b` created with different settings, so `load()` has to overwrite them.
3. Check `b` is fitted and has the same number of classes and features.
4. Check the effective epsilon, the priors, the class counts, every mean and every variance are exactly equal.
5. Check `a` and `b` give the same predictions and exactly the same probabilities on all rows.
6. Check balanced accuracy and kappa of the loaded model against the scikit-learn values to 1e-12.

A second block trains on Iris, saves, loads, saves again and checks the two files are identical text, which also proves the relative-smoothing setting survived the round trip.

**Can the test fail?** During the group review the test was run against deliberately broken copies of `save()` and `load()`:

| Deliberate break | Result |
|---|---|
| `load` does not restore the relative flag | FAIL (1 failure) |
| `load` does not restore the effective epsilon | FAIL (3 failures) |
| `save` writes `epsilon_` as the effective value | FAIL (2 failures) |
| `load` swaps the means of two classes | FAIL (43 failures) |
| `save` writes only 6 digits | detected: `load` rejects the file (priors no longer add up to 1) |
| `load` does not restore the class counts | detected, but as a crash (see Section 6) |

## 5. Results

- `test_modelio` passes with the guide's build line in C++14 and in C++17, with no warnings, and under AddressSanitizer and UndefinedBehaviorSanitizer.
- Re-running `generate_reference.py` (scikit-learn 1.8.0) reproduces `reference_week4.h` byte for byte.
- The saved-and-loaded model matches scikit-learn: Iris accuracy 0.9600, balanced accuracy 0.9600, kappa 0.9400; Wine balanced accuracy 0.98966, kappa 0.98294.
- All five Week 4 tests (`test_summary`, `test_save`, `test_load`, `test_metrics_week4`, `test_modelio`) pass together.
- `reference_week4.h` is also used by Members 1 and 4 (`test_summary.cpp`, `test_metrics_week4.cpp`), which is why my reference pull request merges before theirs.

## 6. Challenges and points that need care

- **Running the script changes two files.** `generate_reference.py` also rewrites `tests/reference_wine.h` (a Week 3 file). Commit it only if that is intended.
- **The script must run from the repository folder** (it uses relative paths) and needs scikit-learn and numpy. It assumes `iris.csv` is ordered 50 setosa, 50 versicolor, 50 virginica, which is true for the group's file.
- **`roundTrip()` is only run with relative smoothing.** It has a `relative` parameter, but both calls pass `true`. A quick check showed the plain-smoothing round trip also works, but the test does not cover it.
- **Not covered by the test, but checked once:** a model with a class that never appeared in training (prior 0) survives save and load, and saving into a folder that does not exist gives a clear error.
- **A failing load could crash the test instead of failing a check.** The test reads `classCounts()[c]` and `priors()[c]` without first checking their size, so if `load()` forgets to fill a vector the test crashes. Adding a size check before indexing would make it report a normal failure.
- **Tests depend on each other.** `test_modelio` needs Members 1 to 4 and `wine.csv`, so it merges after them.

## 7. What I learned

- Correct answers should come from a script, not from typing: the generated file can be recreated at any time and is identical.
- A test that compares numbers read back from a file should use exact equality, and that is only possible because 17 digits are saved.
- A test is only trustworthy if it can fail. Breaking the code on purpose shows whether each check is really doing its job.
- Merge order matters when several tests share one reference file.

## 8. Class Structure

- Class used: `GaussianNB` (from `gaussian_nb.h`), through its public interface only, plus the `Dataset` struct. I did not create a class: my files are a Python script, a header of constants (`namespace refweek4`) and a test with one helper function, `roundTrip()`.
- Data members: none of my own. `reference_week4.h` holds constants (`const int` and `const double` arrays).
- Public functions of `GaussianNB` the test calls: `fit()`, `save()`, `load()`, `predict()`, `predictProba()`, and the read-only `priors()`, `means()`, `variances()`, `classCounts()`, `effectiveEpsilon()`, `isFitted()`, `numClasses()`, `numFeatures()`.
- Private/public: the model's data (priors, means, variances, counts, epsilon) is private. The test never touches it directly. It checks that `save()` and `load()` restore all of it by comparing what the public accessors return, which is a good sign the private data is properly hidden but fully recoverable.

## 9. Summary

1. `generate_reference.py` creates every scikit-learn reference value, and reproduces `reference_week4.h` exactly.
2. `test_modelio.cpp` proves that a saved and loaded model is identical to the original and gives the same predictions, probabilities and metrics.
3. Balanced accuracy and kappa match scikit-learn on a hand-checkable example, on Iris and on Wine.
4. Remaining gaps: plain-smoothing round trip, size checks before indexing, and the side effect on `reference_wine.h`.

## References

1. scikit-learn developers. (n.d.). *sklearn.metrics.balanced_accuracy_score*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html
2. scikit-learn developers. (n.d.). *sklearn.metrics.cohen_kappa_score*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html
3. scikit-learn developers. (n.d.). *sklearn.naive_bayes.GaussianNB* (parameter `var_smoothing`). https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
4. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
5. Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48.
6. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188.
7. Aeberhard, S., & Forina, M. (1991). *Wine* [Dataset]. UCI Machine Learning Repository.

