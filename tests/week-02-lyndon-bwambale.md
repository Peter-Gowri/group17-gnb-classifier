# Week 2 Contribution – Whole-Model Test Against scikit-learn

**Member:** Lyndon Bwambale
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 2
**Task:** Whole-Model Validation (Dataset: Iris)

## 1. Introduction

Week 1 established that each module's individual output (priors, means, variances) matches scikit-learn in isolation. Week 2's task was to replace the empty `test_gnb.cpp` placeholder with a test of the *fully assembled* pipeline — confirming that loading, splitting, fitting, and predicting all work correctly together, not just as separate verified pieces. Because this test exercises every other member's Week 2 work, it is deliberately the last of Members 1–5 to merge.

## 2. Matching scikit-learn's Variance Smoothing Exactly

scikit-learn's `GaussianNB` adds a smoothing term to every variance: `var_smoothing * max(variance across all features)`. For the full Iris dataset, this evaluates to `3.0955026666666677e-09`. The test constructs the C++ model with this exact value (`GaussianNB model(3.0955026666666677e-09)`) rather than the class's own default epsilon, so the comparison is genuinely like-for-like — using a different smoothing constant would make even a perfectly correct implementation disagree with scikit-learn in the last few decimal places.

## 3. The Five Validation Categories

```cpp
GaussianNB model(3.0955026666666677e-09);
model.fit(d.X, d.y);
CHECK(model.isFitted() && model.numClasses() == 3 && model.numFeatures() == 4);
```

1. **Log-posterior values.** The log-posterior scores for the first 3 Iris samples are compared against scikit-learn's own `_joint_log_likelihood` output, to a tolerance of 1e-6 — tight enough to catch a real implementation error, loose enough to allow for floating-point differences between the two languages' math libraries.
2. **Full-dataset accuracy and confusion matrix.** Predicting all 150 rows reproduces scikit-learn's exact accuracy (0.96) and exact confusion matrix (3 virginica/versicolor rows misclassified each way, everything else correct).
3. **Generalisation.** Training on an 80% split and predicting the held-out 20% achieves at least 0.9 accuracy — confirming the model doesn't just memorise the training set it was fit on, and exercising Amujo's `trainTestSplit()` and Steven's `fit()` together with `predict()`.
4. **Error handling.** Four failure modes are confirmed to throw the correct exception type: calling `predict()` before `fit()` (`std::logic_error`), a wrong feature count (`std::invalid_argument`), and two variants of malformed `fit()` input — empty data, and mismatched `X`/`y` sizes (both `std::invalid_argument`).
5. **Degenerate input.** A small synthetic dataset where one feature is constant (zero variance before smoothing) confirms the model still produces finite scores — not NaN or infinity — and still classifies correctly using the one informative feature.

## 4. Why This Test Merges Last

Unlike Members 1–4, whose tests each check only their own module, `test_gnb.cpp` calls `loadCSV()`, `trainTestSplit()`, `GaussianNB::fit()`, `logPosteriors()`, `predict()`, `confusionMatrix()`, and `accuracy()` — essentially every function anyone else wrote this week. It can only compile, let alone pass, once Amujo's, Steven's, Naturinda's, and Kiyingi's pull requests are already merged into `main`, which is why the Week 2 task guide places it last in the merge order among Members 1–5.

## 5. Importance to the Project

Individually-correct modules don't guarantee a correctly assembled pipeline — a subtle mismatch at a boundary (for example, a different epsilon convention, or an off-by-one in how classes are indexed) could pass every module's own tests while still producing wrong end-to-end results. This test is what gives the group actual evidence the classifier works as a whole, not just in its parts, and that evidence is reproducible by anyone who clones the repo and runs it.

## 6. Summary

1. `test_gnb.cpp` validates the fully assembled pipeline, not just individual modules.
2. The variance-smoothing constant is matched exactly to scikit-learn's own computed value for a fair comparison.
3. Five categories are checked: log-posterior values, full-dataset accuracy/confusion matrix, generalisation to held-out data, error handling, and a zero-variance edge case.
4. This test deliberately merges last, since it depends on every other Week 2 submission.

## References

1. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
2. scikit-learn developers. (n.d.). *sklearn.naive_bayes.GaussianNB*. scikit-learn API reference. https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Reviewed `test_gnb.cpp` against scikit-learn's actual `GaussianNB` behaviour (including its variance-smoothing formula) and documented why each of the five validation categories matters.
- Reason: To confirm the whole-model test is a fair, like-for-like comparison with scikit-learn, and that it genuinely validates integration rather than duplicating what the individual module tests already check.
