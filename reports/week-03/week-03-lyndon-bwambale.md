# Week 3 Contribution – Weighted Averages, Summary Statistics and Bounds Checking

**Member:** Lyndon Bwambale
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 3
**Task:** Metrics extensions test (`test_metrics_week3.cpp`)

## 1. Introduction

Week 2 validated the fully assembled pipeline against scikit-learn. Week 3 moves to the evaluation side of the classifier. The metrics module already computed per-class precision, recall and F1, plus a macro average. This week's test, `test_metrics_week3.cpp`, covers three additions to that module: a support-weighted average, a summary-statistics helper (mean and standard deviation), and bounds checking in the confusion matrix so that invalid class labels are rejected instead of corrupting memory.

## 2. Weighted Average of Per-Class Metrics

A macro average treats every class equally, which can hide poor performance on large classes or overstate it when a small class does well. A weighted average instead weights each class's metric by its support (the number of true samples of that class), matching scikit-learn's `average="weighted"` option. The test uses a small hand-checkable example with six samples:

```cpp
int t[6] = {0, 0, 0, 1, 1, 2};   // true labels
int p[6] = {0, 0, 1, 1, 2, 2};   // predicted labels
```

This gives the confusion matrix `[[2,1,0],[0,1,1],[0,0,1]]`, with supports of 3, 2 and 1. The per-class and averaged values are:

| Class    | Precision | Recall | F1    | Support |
|----------|-----------|--------|-------|---------|
| 0        | 1.0       | 0.667  | 0.8   | 3       |
| 1        | 0.5       | 0.5    | 0.5   | 2       |
| 2        | 0.5       | 1.0    | 0.667 | 1       |
| Weighted | 0.75      | 0.667  | 0.678 | 6       |
| Macro    | 0.667     | 0.722  | 0.656 | –       |

The test compares the weighted precision (0.75), recall (2/3) and F1 (0.6777777777777779, the scikit-learn reference value) against `weightedAverage()` to a tolerance of 1e-12, and checks that the total support equals 6. Two further checks are included:

- **Macro and weighted must differ.** Because the classes have different sizes, the test asserts that the macro F1 and weighted F1 differ by more than 1e-6. This guards against `weightedAverage()` accidentally behaving like `macroAverage()`.
- **Empty input.** Calling `weightedAverage()` on an empty vector returns an F1 of 0.0 rather than dividing by a total support of zero.

## 3. Summary Statistics

The `summarize()` function reduces a list of values (for example, accuracies from repeated runs) to a mean and a standard deviation. The important design choice is that it uses the sample standard deviation with an n−1 denominator, matching `numpy.std(ddof=1)`, not the population formula. The test checks three cases:

1. **Typical input.** For the values 1, 2, 3, 4, the mean is 2.5 and the standard deviation is 1.2909944487358056, both to 1e-12.
2. **Single value.** For one value (7.0), the mean is 7.0 and the standard deviation is 0.0. The n−1 formula would otherwise divide by zero here, so this case is handled explicitly.
3. **Empty input.** An empty vector throws `std::invalid_argument`, since a mean of nothing is undefined.

## 4. Bounds Checking in `confusionMatrix()`

A confusion matrix is indexed directly by the true and predicted class ids. If a label falls outside 0 to `numClasses`−1, an unchecked write would land outside the matrix, which is undefined behaviour in C++. The test confirms that `confusionMatrix()` now rejects bad input with a clear exception. Three failure modes are checked:

- A true label above the range (3 when `numClasses` is 3) throws `std::out_of_range`.
- A negative predicted label (−1) throws `std::out_of_range`.
- Label vectors of different lengths (1 versus 2) throw `std::invalid_argument`.

## 5. Importance to the Project

Metrics are how the group demonstrates that the classifier works, so errors here would undermine every reported result. The weighted average gives a fairer headline number when classes are imbalanced. The summary statistics follow the same convention as numpy and scikit-learn, so results can be compared directly. The bounds checks turn a silent memory error into a clear, catchable exception. The expected values come from scikit-learn and numpy conventions, and the test is reproducible by anyone who clones the repository and runs it.

## 6. Summary

1. `test_metrics_week3.cpp` extends the metrics module's tests to weighted averaging, summary statistics and input validation.
2. `weightedAverage()` matches scikit-learn's `average="weighted"` on a six-sample example, differs from the macro average when class sizes differ, and handles empty input safely.
3. `summarize()` uses the sample standard deviation (n−1), returns a standard deviation of 0 for a single value, and throws on empty input.
4. `confusionMatrix()` rejects out-of-range labels with `std::out_of_range` and mismatched lengths with `std::invalid_argument`.

## References

1. scikit-learn developers. (n.d.). *sklearn.metrics.precision_recall_fscore_support*. scikit-learn API reference. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html
2. NumPy developers. (n.d.). *numpy.std*. NumPy documentation. https://numpy.org/doc/stable/reference/generated/numpy.std.html

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Helped draft this report from `test_metrics_week3.cpp` and the Week 2 report format, and checked the hand-computed weighted-average and standard-deviation values.
- Reason: To document clearly what each Week 3 check covers and why it matters. The test code itself was written by me.
