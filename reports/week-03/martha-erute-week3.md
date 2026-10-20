# Week 3 Task 2 Report: Smoothing, Class Counts and Input Checks in fit()

Group 17 Gaussian Naive Bayes Classifier, prepared by Martha

## 1. Introduction

This report covers Task 2 of the Week 3 submissions for the Group 17 Gaussian Naive Bayes classifier: variance smoothing, class counts, and input checks in `fit()`. The classifier is a C++ implementation, and Task 2 strengthens its training step so that it behaves sensibly on awkward data and rejects invalid input.

The task has two deliverables:

- `src/gnb_training.cpp` (replaces the existing file)
- `tests/test_training_edge.cpp` (new file)

Task 2 depends on two other parts of the project. The interface update to `include/group17-gnb/gaussian_nb.h` (Task 7A) must be merged first, because the training code uses its members. The tests also call `predict` and `logPosteriors`, which come from `src/gnb_inference.cpp` (Task 3).

This report describes the design decisions, the implementation, the testing, the Git submission, and a summary. It ends with references and a declaration of AI use.

## 2. Design Notes

The training code is built to behave like scikit-learn's Gaussian Naive Bayes while failing safely on bad input. The main design decisions are:

- **Small, ordered training steps.** Training is split into `computePriors`, `computeMeans` and `computeVariances`, and `fit()` runs them in that order. Each step has one job, which keeps the code easy to read and test.
- **Population variance.** Variances are divided by the number of samples in the class, not by one less. This matches scikit-learn, so results can be compared directly.
- **Variance smoothing.** A small epsilon is added to every variance so that a feature with no spread (for example a single-sample class or a constant feature) never gives a variance of exactly zero and a later divide-by-zero. Two modes are supported: an absolute epsilon, and a relative one equal to epsilon times the largest feature variance over all training rows, which is the rule scikit-learn's `var_smoothing` uses.
- **Validate first, then train.** `fit()` checks the whole input before any training step runs, and reports problems with `std::invalid_argument` and a clear message.
- **A failed fit leaves no usable model.** `fit()` sets `fitted_ = false` before doing anything else, so an exception can never leave a half-trained model that looks ready for prediction.
- **Classes with no samples.** If the class ids skip a number (for example 0 and 2 only), the missing class gets a prior of 0 and a mean of 0. It is never meant to be predicted.

**Known limitations.** A review of the code found three edge cases that are not handled yet:

- If every feature is constant and relative smoothing is on, the effective epsilon becomes 0, so variances could be 0 in prediction. A small positive fallback would fix this.
- A class with prior 0 can give a log-probability of negative infinity, so the inference code must skip such classes.
- Class count is the largest class id plus one, so a very large label would allocate very large vectors.

These are noted for future work and are not part of the submitted Task 2 files.

## 3. Implementation

`src/gnb_training.cpp` contains the training logic for the `GaussianNB` class. Its parts are:

| Function | What it does |
| --- | --- |
| `countClasses` | Finds the number of classes as the largest label plus one. Throws if the labels are empty or any class id is negative. |
| `computePriors` | Counts the samples per class (stored in `counts_`) and divides by the total to get each prior. |
| `computeMeans` | Computes the mean of each feature for each class. A class with no samples keeps a mean of 0. |
| `computeVariances` | Computes the population variance of each feature per class, then adds the smoothing epsilon. Requires the means to exist first. |
| `maxFeatureVariance` | Finds the largest single-feature variance over all training rows, used for relative smoothing. |
| `fit` | Validates the input, sets the effective epsilon, then runs the three training steps and marks the model as fitted. |

**Input checks in `fit()`.** Before training, `fit()` throws `std::invalid_argument` when:

- X is empty
- X and y have different sizes
- samples have no features
- rows have different lengths
- any class id is negative
- X contains NaN or infinity

**Smoothing.** In relative mode, `fit()` sets the effective epsilon to epsilon times `maxFeatureVariance(X)`. In absolute mode it uses epsilon as given. The value is kept in `effEpsilon_` and can be read through `effectiveEpsilon()`.

**Class counts.** The per-class sample counts are stored in `counts_` and exposed through `classCounts()`, so tests and later code can see how many samples each class had.

## 4. Testing and Results

All the Task 2 tests passed: running `test_training_edge` printed `[PASS] test_training_edge`. The test file uses the iris dataset and small hand-made datasets, and checks:

| Area | What is checked |
| --- | --- |
| Relative smoothing | On iris, the effective epsilon equals 1e-9 times the largest feature variance (about 3.0955e-09), and the smoothed variance equals the reference value plus epsilon. |
| Absolute smoothing | With the default setting, the epsilon is added as given (1e-9). |
| Class counts | Iris has 3 classes with 50 samples each. |
| Missing class id | With labels 0 and 2 only, the model has 3 classes, class 1 has prior 0 and count 0, and class 1 is never predicted. |
| Single-sample class | Its variance is just epsilon, the model stays usable, and the scores are not NaN. |
| Constant feature | A feature that never changes gets a variance equal to epsilon. |
| Refitting | Fitting again completely replaces the old model (classes, features and priors). |
| Bad input | NaN, infinity, a negative label and ragged rows all throw `std::invalid_argument`. |
| Failed fit | After a failed fit, `isFitted()` is false. |

**Build and run.** The first build attempt compiled only the test file and failed at the linking stage, with undefined references to `loadCSV`, `fit`, `predict` and `logPosteriors`. The fix was to compile the test together with `dataset.cpp`, `gnb_training.cpp` and `gnb_inference.cpp`. The program then reported "Cannot open file: data/iris.csv", because `iris.csv` is in `examples/data`. Running the test from the `examples` folder solved this and the test passed.

**Local changes.** For local testing, the test file was temporarily given relative include paths and a `DATA_DIR` definition. The submitted version keeps the original includes (`group17-gnb/...`) and no `DATA_DIR` definition, so it matches the group's build.

## 5. Version Control and Submission

The work was submitted through the group's feature-branch and pull-request workflow:

1. Created a new branch, `feature/gnb-training`, following the group's naming pattern.
2. Staged only the two task files (`src/gnb_training.cpp` and `tests/test_training_edge.cpp`). The local `backup/` folder and the compiled `test_training_edge.o` were left out on purpose.
3. Committed with the message "Task 2: smoothing, class counts, input checks in fit()" (commit 94ee517, 2 files changed).
4. Pushed the branch to the group repository, `Peter-Gowri/group17-gnb-classifier`.
5. Opened pull request #25 into `main`. GitHub reported no conflicts, and a review was requested from StevenOlanya.

## 6. Summary

Task 2 is complete: the training code now supports variance smoothing in two modes, stores class counts, and rejects invalid input before training. All the edge-case tests pass locally, and the work is submitted as pull request #25.

- **Delivered:** `src/gnb_training.cpp` and `tests/test_training_edge.cpp`.
- **Status:** implementation complete, tests passing, pull request open and waiting for review.
- **Next steps:** respond to any review comments by committing to the same branch, then merge once the group approves. The known limitations in the Design Notes (constant data with relative smoothing, empty classes, very large class ids) are candidates for future improvement.

## 7. References

1. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
2. scikit-learn developers. `sklearn.naive_bayes.GaussianNB` (documentation, including the `var_smoothing` parameter). [scikit-learn.org](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)
3. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188. (Source of the iris dataset.)
4. cppreference.com. `std::invalid_argument`. [en.cppreference.com](https://en.cppreference.com/w/cpp/error/invalid_argument)
5. Group 17. Week 3 submissions task sheet, and the project repository `Peter-Gowri/group17-gnb-classifier` on GitHub.

## 8. AI Use Declaration

I used an AI assistant, Claude (made by Anthropic), while working on this task. It was used for:

- reviewing `gnb_training.cpp` and `test_training_edge.cpp` and pointing out possible weaknesses and extra test cases;
- helping me understand and fix the build errors (the linking and data-path problems described in section 4);
- explaining the Git and GitHub steps for creating the branch, committing, pushing and opening the pull request;
- drafting this report from the work I did and the results I got.

I ran the build and the tests myself, and the results in this report come from those runs. I have read this report and checked that it matches my work.

&#91;Martha: add one line here saying who wrote the code in the two submitted files, and whether any AI-generated code or text was used in them, in line with your course's AI policy.\]
