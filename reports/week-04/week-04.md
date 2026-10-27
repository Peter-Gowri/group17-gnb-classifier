# Group 17 – Week 4 Progress Report
**Project:** Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

## 1. Goals for Week 4
Make the classifier usable beyond one run (save and load a trained model), add fairer evaluation measures, let the program describe a dataset, and make the build checkable automatically.

## 2. What was completed
| Member | Work | Files |
|---|---|---|
| 1 | Dataset summary (min, max, mean, std, class balance) and `saveCSV` | `dataset.h`, `src/dataset.cpp`, `tests/test_summary.cpp` |
| 2 | `GaussianNB::save` (text file, 17 digits, version header) | `src/gnb_save.cpp`, `tests/test_save.cpp` |
| 3 | `GaussianNB::load` with full validation; a failed load changes nothing | `src/gnb_load.cpp`, `tests/test_load.cpp` |
| 4 | Balanced accuracy, Cohen's kappa, labelled confusion matrix | `metrics.h`, `src/metrics.cpp`, `tests/test_metrics_week4.cpp` |
| 5 | scikit-learn reference values for the new features; save/load round-trip test | `tests/generate_reference.py`, `tests/reference_week4.h`, `tests/test_modelio.cpp` |
| 6 | README rewritten; Week 4 reports; final report outline | `README.md`, `reports/week-04/` |
| 7 | `save`/`load` declarations; selectable C++ standard; new `main.cpp` options; GitHub build check; placeholder cleanup | `gaussian_nb.h`, `CMakeLists.txt`, `examples/main.cpp`, `.github/workflows/build.yml` |

## 3. Why these changes matter
- **Save and load:** training is fast for Iris, but a real model should be trained once and used many times. The file can be read by a person, and loading checks everything, so a damaged file gives a clear error and never a wrong model.
- **Balanced accuracy and kappa:** plain accuracy hides problems when classes have different sizes. Both measures were checked against scikit-learn.
- **Dataset summary:** looking at class balance and value ranges before training is the first step of any machine-learning project.
- **Automatic build check:** every pull request is built and tested by GitHub in C++14 and C++17, so a broken change is seen before it reaches `main`.

## 4. Results
- The complete CMake build was run for the first time: **19 of 19 tests pass** in C++14 and C++17, with no compiler warnings.
- Save then load gives an **identical** model: priors, counts, means, variances and epsilon are exactly equal, and all predictions and probabilities are the same (Iris and Wine).
- A model saved from Iris and tested on all 150 rows: accuracy 0.9600, balanced accuracy 0.9600, kappa 0.9400 (scikit-learn: the same).
- On Wine (full data): balanced accuracy 0.98966, kappa 0.98294 (scikit-learn: the same).
- Errors are clear: a model with 4 features used on the 13-feature Wine file stops with a message instead of giving wrong predictions.

| Dataset | Test | Accuracy |
|---|---|---|
| Iris | 5-fold cross-validation | 0.9533 ± 0.0380 |
| Iris | 10 random splits | 0.9500 ± 0.0324 |
| Wine | 5-fold cross-validation | 0.9663 ± 0.0307 |
| Wine | 10 random splits | 0.9722 ± 0.0227 |

## 5. Challenges (fill in as a team)
-
-

## 6. Plan for Week 5
Final comparison with scikit-learn on all datasets, results tables and charts, timing measurements, code cleanup, and the first full draft of the final report.
