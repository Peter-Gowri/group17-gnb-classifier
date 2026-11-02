# Week 5 Contribution – Final Dataset Validation (Iris, Wine, Breast Cancer)

**Member:** Naturinda Mackline
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 5
**Task:** Verify that all three project datasets load correctly — `test_datasets_final.cpp`, with `breast_cancer.csv` added to the data folder (Datasets: Iris, Wine, Breast Cancer)

## 1. Introduction

Every result the classifier produces depends on the data it is given. In earlier weeks the group worked mainly with Iris. For the final stage of the project the classifier is evaluated on three datasets of different shapes: Iris, Wine and Breast Cancer. Week 5's task was to add the Breast Cancer dataset and write a test that proves all three load exactly as expected, so that every later accuracy or confusion-matrix result rests on data that is known to be correct.

This supports the project topics *Dataset loading* and *Data preprocessing*, and it makes use of the Week 4 functions `countPerClass()` and `featureStats()` to check the loaded data.

## 2. Files Submitted This Week

| File | Location | Role |
|------|----------|------|
| `test_datasets_final.cpp` | `tests/` | Unit test that loads all three datasets and checks their size, class balance and values |
| `breast_cancer.csv` | `examples/data/` (the project's `DATA_DIR`) | The Breast Cancer dataset: 569 samples, 30 features, 2 classes |

The test is picked up automatically by the project's `CMakeLists.txt`, which builds every `tests/test_*.cpp` as its own test program, so no build-file changes were needed.

## 3. The Three Datasets

| Dataset | Rows | Features | Classes | Class sizes |
|---------|------|----------|---------|-------------|
| Iris | 150 | 4 | 3 | 50, 50, 50 |
| Wine | 178 | 13 | 3 | 59, 71, 48 |
| Breast Cancer | 569 | 30 | 2 | 212 malignant, 357 benign |

The three datasets differ on purpose. Together they cover a small, balanced three-class problem (Iris), a mid-sized three-class problem with more features and unequal classes (Wine), and a larger binary problem with 30 features and a clear class imbalance (Breast Cancer). This lets the group check that the classifier behaves sensibly when the number of features, the number of classes and the class balance all change.

The Breast Cancer file has a header row with 30 descriptive feature names, from `mean_radius` to `worst_fractal_dimension`, followed by a final `diagnosis` column holding the label text `malignant` or `benign`. This matches the layout `loadCSV()` expects: features in every column but the last, and the class label in the last column.

## 4. Why Loading Needs a Dedicated Test

`loadCSV()` is deliberately forgiving: it skips blank lines, rows with a different number of columns than the rest, and rows with missing or non-numeric values. That is helpful for messy files, but it also means a damaged file does not cause an error. The rows simply disappear, and the model is quietly trained on less data than intended.

A test that checks the **exact** number of rows and the **exact** class counts is therefore the only reliable way to detect silent data loss. If even one row of the Breast Cancer file were dropped or corrupted, the row count (569) or the class count (212 or 357) would no longer match and the test would fail.

A second subtle risk is the **order of class ids**. `loadCSV()` assigns ids in order of first appearance, so the id of a class depends on which label appears first in the file. If someone re-sorted the file, `malignant` and `benign` could swap ids, and every confusion matrix and precision/recall figure would silently be reported for the wrong class. The test pins the expected order so this cannot go unnoticed.

## 5. Implementation: The Reusable Checker

```cpp
static void checkDataset(const char* file, size_t rows, size_t features, const int* counts, int numClasses) {
    Dataset d = loadCSV(std::string(DATA_DIR) + "/" + file);
    CHECK(d.X.size() == rows);
    CHECK(d.y.size() == rows);
    CHECK(d.featureNames.size() == features);
    CHECK(d.numClasses() == numClasses);
    std::vector<int> got = countPerClass(d);
    for (int c = 0; c < numClasses; ++c) CHECK(got[c] == counts[c]);
    bool finite = true, rectangular = true;
    for (size_t i = 0; i < d.X.size(); ++i) {
        rectangular = rectangular && d.X[i].size() == features;
        for (size_t j = 0; j < d.X[i].size(); ++j) finite = finite && std::isfinite(d.X[i][j]);
    }
    CHECK(rectangular);
    CHECK(finite);
}
```

Design notes:

- **One function, three datasets.** The same checks run for every dataset, so the tests stay short and every dataset is held to the same standard. The expected values are passed in as arguments.
- **Size checks.** The number of rows in `X` and `y` must match the expected count, which proves that no row was lost and that features and labels stayed aligned. The number of feature names must match the expected number of features, and the number of classes must match too.
- **Class balance.** `countPerClass()` from Week 4 is reused to check that each class has exactly the expected number of rows.
- **Shape and values.** A "rectangular" check confirms every row has exactly the expected number of features, and a "finite" check confirms every value is a real number (not NaN or infinity). `loadCSV()` already rejects such values, so this check acts as a second line of defence that would catch a future change to the loader.
- **Path handling.** The file is found through the `DATA_DIR` setting that CMake provides, so the test works wherever the project is located.

## 6. Implementation: The Test Cases

```cpp
int main() {
    const int iris[3] = {50, 50, 50};
    const int wine[3] = {59, 71, 48};
    const int cancer[2] = {212, 357};
    checkDataset("iris.csv", 150, 4, iris, 3);
    checkDataset("wine.csv", 178, 13, wine, 3);
    checkDataset("breast_cancer.csv", 569, 30, cancer, 2);

    // details of the cancer file: first row, label order, mean of the first feature
    Dataset c = loadCSV(DATA_DIR "/breast_cancer.csv");
    CHECK_NEAR(c.X[0][0], 17.99, 1e-12);
    CHECK(c.classNames[0] == "malignant");  // first label seen gets id 0, as in scikit-learn
    CHECK(c.classNames[1] == "benign");
    CHECK(c.y[0] == 0 && c.y[568] == 1);
    CHECK(c.featureNames[0] == "mean_radius");
    CHECK_NEAR(featureStats(c)[0].mean, 14.127291739894552, 1e-9);
    return finishTests("test_datasets_final");
}
```

## 7. Testing: What Each Group of Checks Proves

| # | Check | What it proves |
|---|-------|----------------|
| 1 | Iris: 150 rows, 4 features, 3 classes, counts 50/50/50 | The original dataset still loads exactly as before |
| 2 | Wine: 178 rows, 13 features, 3 classes, counts 59/71/48 | The mid-sized dataset with unequal classes loads completely |
| 3 | Breast Cancer: 569 rows, 30 features, 2 classes, counts 212/357 | The new dataset loads completely and the class imbalance is preserved |
| 4 | Every row of every dataset has the expected number of features and only finite values | No dataset contains ragged rows or invalid numbers |
| 5 | First value of the first Breast Cancer row is 17.99 | The values are read correctly from the very first data row, so the header was skipped properly and no shift occurred |
| 6 | `classNames[0]` is `malignant` and `classNames[1]` is `benign`, with `y[0] == 0` and `y[568] == 1` | The class ids follow the order of first appearance, and the first and last samples have the expected labels |
| 7 | `featureNames[0]` is `mean_radius` | The header row is read into the feature names correctly |
| 8 | Mean of the first feature equals 14.127291739894552 within 1e-9 | The numeric content of an entire column is correct, using Week 4's `featureStats()`: a single changed or lost value would shift this mean |

In total the test runs 32 individual checks. The mean check is the strongest of the value checks, because it depends on all 569 numbers in the first column, so a single wrong value would fail it. The 1e-9 tolerance allows for floating-point rounding while still catching any real change in the data.

## 8. Importance to the Classifier

Gaussian Naive Bayes learns a mean and a variance for every feature in every class, and it learns class priors from the class counts. All of these depend directly on the loaded data:

- If rows are lost, the means, variances and priors are all computed from the wrong sample.
- If class ids swap, the predicted labels, the confusion matrix and the precision, recall and F1 figures describe the wrong class.
- If feature columns shift, the model combines values from the wrong measurements.

By verifying the exact size, balance, label order and a full-column statistic for each dataset, this test gives the group confidence that results reported on Iris, Wine and Breast Cancer in the final evaluation come from the intended data. It also guards the project against future accidents, such as someone editing a CSV file or changing `loadCSV()`, because any such change would make this test fail immediately.

## 9. Limitations

- The expected numbers are written directly into the test, so if a dataset file is deliberately replaced with a different version, the test must be updated to match.
- Wine is checked structurally (size, classes, shape, finite values) but not value by value, whereas Breast Cancer also has first-row, label-order and column-mean checks.

## 10. Summary

1. The Breast Cancer dataset (569 samples, 30 features, 2 classes) was added alongside Iris and Wine, so the project now has three datasets of different sizes, feature counts and class balances.
2. `test_datasets_final.cpp` uses one reusable checker to verify the number of rows, features and classes, the exact class counts, and that every value is a finite number, for all three datasets.
3. Extra checks on the Breast Cancer file pin the first row value, the order of the class ids, the first feature name and the mean of the first feature, which guards against silent row loss and swapped class ids.
4. The test reuses `countPerClass()` and `featureStats()` from Week 4 and is built automatically by the project's CMake configuration.

## References

1. scikit-learn developers. (n.d.). *Toy datasets* (Iris, Wine, Breast cancer Wisconsin). scikit-learn documentation. https://scikit-learn.org/stable/datasets/toy_dataset.html
2. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
3. cppreference.com. (n.d.). *std::isfinite* — C++ Standard Library reference. https://en.cppreference.com/

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Assisted with reviewing the dataset-validation test against the Breast Cancer data file, and with drafting this report.
- Reason: To check that the expected row counts, class counts, label order and first-feature mean in the test match the data file, and to explain why exact-count checks are needed.