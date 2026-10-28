# Week 2 Report – Gaussian Naive Bayes Classifier (Group 17)

**Member:** Mbahimba Maria
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 2
**Repository:** github.com/Peter-Gowri/group17-gnb-classifier
**Dataset:** Iris (150 samples, 4 features, 3 classes)

## 1. Goal of Week 2

Week 1 gave the group separate building blocks — a data loader, and the priors/means/variances calculations. Week 2 joined them into a working classifier: split the data, train with one `fit()` call, predict, and report precision, recall and F1. By the end of the week, the whole pipeline runs on Iris and matches scikit-learn exactly on accuracy and confusion matrix.

## 2. Team Contributions This Week

| # | Member | Task | Files |
|---|---|---|---|
| 7 | Peter Gowri Stephen | Interface update + end-to-end program (merged first) | `include/group17-gnb/gaussian_nb.h`, `examples/main.cpp` |
| 1 | Amujo Martha Erute | Train/test split and loader edge-case tests | `include/group17-gnb/dataset.h`, `src/dataset.cpp`, `tests/test_split.cpp` |
| 2 | Olanya Steven | `fit()` with input validation | `src/gnb_training.cpp` |
| 3 | Naturinda Mackline | `logPosteriors()` and `predict()` | `src/gnb_inference.cpp` |
| 4 | Kiyingi David Mark | Precision, recall, F1, macro average, `printReport` | `include/group17-gnb/metrics.h`, `src/metrics.cpp`, `tests/test_metrics_prf.cpp` |
| 5 | Lyndon Bwambale | Whole-model test against scikit-learn | `tests/test_gnb.cpp` |
| 6 | Mbahimba Maria | Week 2 report | `reports/week2.md` |

Merge order followed the plan: Peter's interface update first (nothing else compiles without `fit`, `logPosteriors`, and `predict` declared), then Members 1–4 in any order since each owns separate files, then Lyndon's whole-model test last, since it exercises every other member's code.

## 3. Week 2 Completed

- `trainTestSplit()` implemented: a stratified, reproducible 80/20 split that keeps every class represented in both halves.
- `fit()` implemented on `GaussianNB`, with input validation (empty data, size mismatch, inconsistent row lengths, negative class ids) before training.
- `logPosteriors()` and `predict()` implemented, turning a fitted model into actual class predictions, with correct handling of an unseen class and of ties.
- `perClassMetrics()`, `macroAverage()`, and `printReport()` implemented, extending Week 1's confusion matrix and accuracy with precision, recall, and F1 per class.
- `examples/main.cpp` updated to run the full pipeline end to end: load → split → fit → predict → report.
- `tests/test_gnb.cpp` filled in with a whole-model validation against real scikit-learn output.
- Every new test passes under `ctest`.

## 4. Class Structure (Overview)

- The project has one real class: `GaussianNB`. Everything else (`Dataset`, `ConfusionMatrix`) is a plain struct or type alias with no private data.
- `GaussianNB`'s private data: `priors_`, `means_`, `variances_`, `fitted_`, `numClasses_`, `numFeatures_` — a model's learned state.
- `GaussianNB`'s public functions: `fit()` (Steven) writes the private data; `logPosteriors()`/`predict()` (Naturinda) read it to make predictions; `computePriors`/`computeMeans`/`computeVariances` (Week 1, Steven) and `logGaussianPdf` (Week 1, Naturinda) are the building blocks `fit()` and `predict()` call internally.
- Why this split matters: the private data can only be set through `fit()`, so a model can never be in a half-trained or corrupted state — any code using `GaussianNB` either has a fully valid trained model or gets a clear error.

## 5. Results

Running the full pipeline on Iris with the default split (`seed = 42`):

- **Accuracy:** 0.966667 on the 30-row held-out test set (one virginica flower predicted as versicolor).
- **Whole-dataset check against scikit-learn:** predicting all 150 rows reproduces scikit-learn's own accuracy (0.96) and exact confusion matrix — 47/50 correct for versicolor and for virginica, 3 misclassified each way, setosa perfectly separated (50/50).
- **Log-posterior values** for individual samples match scikit-learn's internal `_joint_log_likelihood` output to within 1e-6, using the same variance-smoothing constant scikit-learn computes internally.

## 6. Plan for the Next Weeks

| Week | Goal |
|---|---|
| 3 | Edge cases (zero variance, unseen classes), second dataset, several seeds |
| 4 | Detailed comparison with scikit-learn, more unit tests, code cleanup |
| 5 | Final report draft, documentation, README |
| 6 | Presentation and final submission |

