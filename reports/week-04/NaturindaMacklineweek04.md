# Week 4 Contribution – Dataset Summary Statistics and saveCSV()

**Member:** Naturinda Mackline
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 4
**Task:** Dataset summary — `featureStats()`, `countPerClass()`, `printSummary()`, `saveCSV()` and their tests (Dataset: Iris)

## 1. Introduction

Before a model is trained, the data should be inspected. How many rows are there? Are the classes balanced? What range of values does each feature take? Are the numbers on sensible scales? Week 4's task added this inspection layer to the dataset module: functions that compute summary statistics, report the class balance, print a readable summary table, and write a dataset back out to a CSV file that `loadCSV()` can read again.

This supports the project topics *Dataset loading* and *Data preprocessing*, and gives the group a quick way to check that loading and splitting produced sensible data before fitting the Gaussian Naive Bayes model. It also prepares for later evaluation work, because the same functions can describe a training set, a test set or a cross-validation fold.

## 2. Files Submitted This Week

| File | Location | Role |
|------|----------|------|
| `dataset.h` | include folder (`group17-gnb/`) | Declares the Week 4 types and functions: `FeatureStats`, `featureStats()`, `countPerClass()`, `printSummary()`, `saveCSV()` |
| `dataset.cpp` | `src/` | Implements the four Week 4 functions, below the existing loading and splitting code |
| `test_summary.cpp` | `tests/` | Unit tests that check the statistics against reference values, the class counts, the edge cases, the printed summary and a save/load round trip |
| `reference_week4.h` | `tests/` | Reference min, max, mean and standard deviation of the four Iris features, used by `test_summary.cpp` |
| `make_reference_week4.cpp` | project root | Small standalone program that generates `reference_week4.h` from `iris.csv` |

## 3. Background: The Dataset Module This Builds On

The dataset module already contained the group's earlier work, and the Week 4 functions operate on the same `Dataset` structure (feature matrix `X`, label vector `y`, `classNames` and `featureNames`):

- `loadCSV()` reads a CSV file with features in all columns but the last and the class label in the last column. It skips blank lines, ragged rows and rows with missing or non-numeric values, ignores a UTF-8 byte-order mark added by Excel, and maps label text to class ids in order of first appearance.
- `trainTestSplit()` performs a stratified split so that train and test sets both contain every class.
- `kFoldSplit()` performs a stratified k-fold split.

Week 4 adds the ability to *describe* and *export* a dataset produced by these functions.

## 4. The Mathematics: Feature Statistics

For one feature with n values x₁ … xₙ, the summary reports four numbers:

    min  = smallest xᵢ
    max  = largest xᵢ
    mean = x̄ = (1/n) · Σ xᵢ
    std  = s = sqrt( Σ (xᵢ − x̄)² / (n − 1) )

The standard deviation uses **n − 1** in the denominator (the *sample* standard deviation, with Bessel's correction) instead of n. A dataset is a sample from a larger population, and the mean used in the formula is itself estimated from the same data, which makes dividing by n slightly too small on average. Dividing by n − 1 corrects that bias. The header comment in `dataset.h` states this choice, so users know which version they are getting.

When there is only one row, n − 1 is zero, so the implementation returns a standard deviation of 0 instead of dividing by zero and producing NaN.

The class balance is reported as a count and a percentage for each class:

    percentage(c) = 100 · count(c) / total rows

### Worked example (for checking by hand)

Take one feature with the eight values 2, 4, 4, 4, 5, 5, 7, 9.

- n = 8, so the mean is 40 / 8 = **5**.
- The deviations from the mean are −3, −1, −1, −1, 0, 0, 2, 4, and their squares are 9, 1, 1, 1, 0, 0, 4, 16, which sum to 32.
- Sample variance = 32 / (8 − 1) = 4.571, so the sample standard deviation is **≈ 2.138**.
- Dividing by n instead would give a variance of 4 and a standard deviation of exactly 2, which shows how much the n − 1 correction matters on small samples.

## 5. Implementation: The Declarations (`dataset.h`)

```cpp
struct FeatureStats {
    double min, max, mean, stddev;  // stddev: sample standard deviation (n-1), 0 when there is one row
};
// One entry per feature. Throws std::invalid_argument if the dataset has no rows.
std::vector<FeatureStats> featureStats(const Dataset& data);
// Number of rows of each class (index = class id).
std::vector<int> countPerClass(const Dataset& data);
// Prints rows/features/classes, the class balance and a min/max/mean/std table.
void printSummary(const Dataset& data, std::ostream& out = std::cout);
// Writes the dataset as a CSV that loadCSV can read back (header row, label text in the last column named "class").
// Numbers keep 15 significant digits. Throws std::runtime_error if the file cannot be written.
void saveCSV(const Dataset& data, const std::string& path);
```

Each declaration has a comment stating what it returns, what it throws and what format it uses, so a teammate can use the functions without reading the implementation. A small struct is used for the result of `featureStats()` so that the four numbers for a feature stay together and can be accessed by name (`stats[j].mean`) instead of by position.

## 6. Implementation: `featureStats()` and `countPerClass()`

```cpp
std::vector<FeatureStats> featureStats(const Dataset& data) {
    if (data.X.empty()) throw std::invalid_argument("featureStats: dataset has no rows");
    size_t n = data.X.size(), d = data.X[0].size();
    std::vector<FeatureStats> out(d);
    for (size_t j = 0; j < d; ++j) {
        FeatureStats s = {data.X[0][j], data.X[0][j], 0.0, 0.0};
        for (size_t i = 0; i < n; ++i) {
            double v = data.X[i][j];
            s.min = std::min(s.min, v);
            s.max = std::max(s.max, v);
            s.mean += v;
        }
        s.mean /= static_cast<double>(n);
        if (n > 1) {
            double sq = 0.0;
            for (size_t i = 0; i < n; ++i) sq += (data.X[i][j] - s.mean) * (data.X[i][j] - s.mean);
            s.stddev = std::sqrt(sq / static_cast<double>(n - 1));
        }
        out[j] = s;
    }
    return out;
}

std::vector<int> countPerClass(const Dataset& data) {
    std::vector<int> counts(data.numClasses(), 0);
    for (size_t i = 0; i < data.y.size(); ++i)
        if (data.y[i] >= 0 && data.y[i] < static_cast<int>(counts.size())) counts[data.y[i]]++;
    return counts;
}
```

Design notes:

- **Empty input is rejected.** The statistics of zero rows are undefined, so the function throws `std::invalid_argument` with a clear message instead of reading `X[0]` out of bounds.
- **One pass for min, max and sum.** The minimum and maximum start from the first row's value, so no artificial starting value such as 0 or infinity can distort the result. The same loop accumulates the sum used for the mean.
- **Two passes for the standard deviation.** The second pass sums the squared differences from the already-known mean. This two-pass method is simple and more numerically accurate than the one-pass shortcut of subtracting the square of the mean from the mean of the squares, which can lose precision when values are large and close together.
- **Single-row case.** The `if (n > 1)` guard leaves the standard deviation at its initial value of 0.
- **Complexity.** The work is proportional to the number of rows times the number of features, with two sweeps over the data.
- **Safe class counting.** `countPerClass()` only counts labels that fall inside the valid range, so a bad label cannot write outside the vector.

## 7. Implementation: `printSummary()`

```cpp
void printSummary(const Dataset& data, std::ostream& out) {
    out << "Rows: " << data.X.size() << "   Features: " << (data.X.empty() ? 0 : data.X[0].size())
        << "   Classes: " << data.numClasses() << "\n";
    std::vector<int> counts = countPerClass(data);
    for (size_t c = 0; c < counts.size(); ++c) {
        double pct = data.y.empty() ? 0.0 : 100.0 * counts[c] / static_cast<double>(data.y.size());
        out << "  class " << c << " (" << (c < data.classNames.size() ? data.classNames[c] : "?") << "): " << counts[c]
            << " rows, " << std::fixed << std::setprecision(1) << pct << "%\n";
    }
    if (data.X.empty()) return;
    std::vector<FeatureStats> st = featureStats(data);
    out << std::left << std::setw(22) << "feature" << std::right << std::setw(10) << "min" << std::setw(10) << "max"
        << std::setw(10) << "mean" << std::setw(10) << "std" << "\n";
    for (size_t j = 0; j < st.size(); ++j) {
        std::string name = j < data.featureNames.size() ? data.featureNames[j] : "f" + std::to_string(j);
        if (name.size() > 21) name = name.substr(0, 21);
        out << std::left << std::setw(22) << name << std::right << std::fixed << std::setprecision(3) << std::setw(10)
            << st[j].min << std::setw(10) << st[j].max << std::setw(10) << st[j].mean << std::setw(10) << st[j].stddev
            << "\n";
    }
    out.unsetf(std::ios::floatfield);
}
```

### Layout of the printed report (Iris)

```
Rows: 150   Features: 4   Classes: 3
  class 0 (setosa): 50 rows, 33.3%
  class 1 (versicolor): 50 rows, 33.3%
  class 2 (virginica): 50 rows, 33.3%
feature                     min       max      mean       std
sepal_length              4.300     7.900     5.843     0.828
sepal_width               2.000     4.400     3.057     0.436
petal_length              1.000     6.900     3.758     1.765
petal_width               0.100     2.500     1.199     0.762
```

Design notes:

- **Writes to any stream.** The function takes an `std::ostream&` that defaults to `std::cout`. The same code can therefore print to the console, to a file or to a string stream, and the last option is what makes it testable without capturing the console.
- **Aligned columns.** `std::setw` with left alignment for names and right alignment for numbers keeps the table readable. Names longer than 21 characters are cut so they cannot push the numbers out of line.
- **Missing information is handled.** A missing feature name becomes `f0`, `f1` and so on, a missing class name prints `?`, and an empty dataset stops after the header line instead of calling `featureStats()` and throwing.
- **No side effects for the caller.** `out.unsetf(std::ios::floatfield)` resets the number format at the end, so printing a summary does not leave the caller's stream stuck in fixed-point mode.

## 8. Implementation: `saveCSV()`

```cpp
void saveCSV(const Dataset& data, const std::string& path) {
    std::ofstream out(path.c_str());
    if (!out) throw std::runtime_error("saveCSV: cannot open '" + path + "' for writing");
    out << std::setprecision(15);
    size_t d = data.X.empty() ? data.featureNames.size() : data.X[0].size();
    for (size_t j = 0; j < d; ++j) out << (j < data.featureNames.size() ? data.featureNames[j] : "f" + std::to_string(j)) << ",";
    out << "class\n";
    for (size_t i = 0; i < data.X.size(); ++i) {
        for (size_t j = 0; j < data.X[i].size(); ++j) out << data.X[i][j] << ",";
        out << data.classNames[data.y[i]] << "\n";
    }
    out.flush();
    if (!out) throw std::runtime_error("saveCSV: writing to '" + path + "' failed");
}
```

Design notes:

- **Same layout that `loadCSV()` reads.** A header row of feature names ends with a column called `class`, followed by one row per sample with the feature values and the class *name*, not its numeric id. The saved file is readable by people and can be loaded again without any lookup table.
- **15 significant digits.** `std::setprecision(15)` makes a saved and reloaded number match the original to well below 1e-12, so saving does not quietly change the data.
- **Errors are reported twice.** The stream is checked when the file is opened (for example, a folder that does not exist) and again after `flush()`, so a failure during writing is reported as an exception instead of silently leaving a truncated file.
- **Limitation.** Values are written without quotation marks, so a class name containing a comma would break the layout. This does not affect Iris, whose class names are plain words.

## 9. Testing: `test_summary.cpp`

The suite uses the group's shared helpers (`CHECK`, `CHECK_NEAR`, `finishTests`) and loads the real Iris data from the shared data folder. The reference values for the statistics come from a separate header, `reference_week4.h`, generated by a small standalone C++ program (`make_reference_week4.cpp`). That program reads `iris.csv` and computes the minimum, maximum, mean and sample standard deviation (n − 1) in `long double` precision, without using `featureStats()`, so the expected values do not depend on the code being tested. The generated values were also checked against the well-known Iris statistics.

| # | Test | What it proves |
|---|------|----------------|
| 1 | `featureStats()` on Iris: min, max, mean and standard deviation of all 4 features compared with the reference values, tolerance 1e-12 | The statistics match independently computed values, including the n − 1 standard deviation |
| 2 | `countPerClass()` gives 3 classes with 50, 50 and 50 rows | Class counting is correct, and Iris is perfectly balanced |
| 3 | A one-row dataset gives a standard deviation of 0 | The n − 1 edge case returns 0 and not NaN |
| 4 | `featureStats()` on an empty dataset throws `std::invalid_argument` | Invalid input is rejected clearly |
| 5 | `printSummary()` into a string stream contains `Rows: 150`, `setosa` and `petal_length` | The report shows the right basics, and the stream parameter allows testing without the console |
| 6 | `saveCSV()` followed by `loadCSV()` returns the same row count, class count, feature names, labels and feature values within 1e-12 | Saving and loading are exact inverses: nothing is lost in a round trip |
| 7 | `saveCSV()` to a folder that does not exist throws `std::runtime_error` | File-writing failures are reported, not ignored |

Test 6 is the most thorough: it compares every row, label and value, and then removes its temporary file so the test leaves nothing behind. Together, the tests cover correctness against a trusted reference, the edge cases (one row, empty data), output formatting and error handling.

## 10. Importance to the Classifier

Gaussian Naive Bayes estimates a mean and a variance for each feature in each class, and it estimates class priors from how often each class appears. The summary functions let the team verify exactly those ingredients before training:

- The class counts and percentages show whether the priors will be balanced or skewed.
- The feature ranges and standard deviations reveal scale problems, and features with almost no variation would produce a tiny variance and therefore a very sharp density.
- `saveCSV()` completes the data pipeline: the training and test sets from earlier weeks can now be written out, inspected outside the program, and reloaded later, which helps reproducibility.

## 11. Summary

1. `featureStats()` computes the minimum, maximum, mean and sample standard deviation (n − 1) of every feature in two passes, returning 0 for the standard deviation when there is a single row and throwing on an empty dataset.
2. `countPerClass()` and `printSummary()` report the class balance and a formatted statistics table to any output stream, with safe handling of missing names and empty data.
3. `saveCSV()` writes a dataset in the layout that `loadCSV()` reads, keeping 15 significant digits, and reports file errors with an exception.
4. `test_summary.cpp` verifies the statistics against generated reference values, the class counts, the single-row and empty-dataset cases, the printed summary, an exact save-and-reload round trip and the unwritable-path error.

## References

1. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
2. cppreference.com. (n.d.). *std::ofstream*, *std::setprecision*, *std::setw*, *std::ostream* — C++ Standard Library reference. https://en.cppreference.com/

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Assisted with reviewing the Week 4 dataset summary and `saveCSV()` code and tests, with writing the reference-value generator, and with drafting this report.
- Reason: To check the statistics formulas, the edge cases (one row, empty dataset, unwritable path) and the save/load round trip.