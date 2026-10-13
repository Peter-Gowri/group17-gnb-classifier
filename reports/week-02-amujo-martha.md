# Week 2 Contribution – Stratified Train/Test Split & Loader Edge-Case Tests

**Member:** Amujo Martha Erute
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 2
**Task:** Train/Test Split, Loader Edge-Case Tests (Dataset: Iris)

## 1. Introduction

Week 1 delivered `loadCSV()`, which reads the Iris dataset and already skips rows with missing or non-numeric values. Week 2's task was `trainTestSplit()` — the function that turns one loaded dataset into a training set and a held-out test set — plus a dedicated test file exercising both the split and the loader's edge-case behaviour. `loadCSV()` itself is unchanged from Week 1; what's new this week is the split function and the tests proving both pieces behave correctly.

## 2. Why the Split Must Be Stratified

With 150 rows split three ways by species, a plain random shuffle-then-cut risks an unbalanced training set purely by chance. Since the class prior `P(y) = Ny / N` is estimated directly from the training set's class counts, an unbalanced split would distort every prior the training module computes, regardless of how correct that module's own code is. A stratified split avoids this by splitting each class separately, so the same proportion of every species lands in both halves.

## 3. Implementation: `trainTestSplit()`

```cpp
std::pair<Dataset, Dataset> trainTestSplit(const Dataset& data, double testRatio, unsigned seed) {
    if (testRatio <= 0.0 || testRatio >= 1.0) throw std::invalid_argument("testRatio must be between 0 and 1");
    if (data.X.empty() || data.X.size() != data.y.size())
        throw std::invalid_argument("Dataset is empty or X and y sizes differ");

    std::vector<std::vector<size_t> > byClass(data.numClasses());
    for (size_t i = 0; i < data.y.size(); ++i) byClass[data.y[i]].push_back(i);

    std::mt19937 rng(seed);
    std::vector<size_t> trainIdx, testIdx;
    for (size_t c = 0; c < byClass.size(); ++c) {
        std::vector<size_t>& idx = byClass[c];
        std::shuffle(idx.begin(), idx.end(), rng);
        size_t nTest = 0;
        if (idx.size() >= 2) {
            nTest = static_cast<size_t>(std::lround(static_cast<double>(idx.size()) * testRatio));
            nTest = std::max<size_t>(1, std::min<size_t>(nTest, idx.size() - 1));
        }
        for (size_t k = 0; k < idx.size(); ++k) (k < nTest ? testIdx : trainIdx).push_back(idx[k]);
    }

    std::shuffle(trainIdx.begin(), trainIdx.end(), rng);
    std::shuffle(testIdx.begin(), testIdx.end(), rng);
    // ... build and return {train, test}
}
```

Four design decisions worth calling out:

1. **Grouping by class first.** Row indices are bucketed by `data.y[i]` before anything else, so shuffling and splitting happen independently per class — this is what makes the split stratified rather than a plain random cut.
2. **Rounding and clamping.** `std::lround()` rounds to the nearest integer rather than truncating, and the result is clamped to `[1, idx.size() - 1]` whenever a class has 2 or more samples. This guarantees every class contributes at least one row to *both* halves, even a small class where plain truncation could silently produce zero test rows.
3. **A single `rng` across the whole function.** One `std::mt19937` seeded once, reused for every class's shuffle and for the final re-shuffle, means the entire split is reproducible from one `seed` value — necessary for Lyndon's scikit-learn comparison to be a fair, like-for-like check.
4. **Re-shuffling after grouping.** Once each class has been split, `trainIdx` and `testIdx` are shuffled again before the final datasets are built, so rows in the output aren't grouped by class in file order.

## 4. Testing: `test_split.cpp`

The test file covers both the split and the loader in one pass:

- **Split sizes:** on the full 150-row Iris set with `testRatio = 0.2`, confirms exactly 120 training rows and 30 test rows.
- **Stratification:** confirms exactly 10 of each species in the test set and 40 of each in training — not just a 30/120 total split, but the *per-class* balance that matters for accurate priors.
- **Metadata preserved:** `classNames` and `featureNames` are copied correctly into both halves.
- **Label consistency:** a sanity check that every row's label matches its own feature values (setosa rows have `petal_length < 2`), confirming rows and labels weren't mismatched during the index shuffling.
- **Reproducibility:** the same seed produces an identical test set on a second call; a different seed produces a different one.
- **Invalid ratio:** `testRatio` of 0.0 or 1.0 both throw `std::invalid_argument`.
- **Loader edge cases:** a small temporary CSV is written containing a missing value, a non-numeric cell, a blank line, and extra whitespace around values — confirming `loadCSV()` correctly keeps only the 3 valid rows and parses the padded whitespace correctly.
- **Missing file:** confirms `loadCSV()` throws `std::runtime_error` rather than failing silently.

## 5. Importance to the Classifier

This module sits upstream of every other piece of the pipeline. An unbalanced split or a silently mis-parsed row would corrupt the priors, means, and variances the training module computes, and no amount of correctness in the Gaussian PDF or evaluation metrics could compensate for bad input at this stage.

## 6. Summary

1. `trainTestSplit()` performs a stratified, reproducible split, grouping row indices by class before shuffling.
2. Rounding is clamped so every class contributes to both halves, even a small one.
3. `test_split.cpp` verifies split sizes, stratification, metadata, reproducibility, invalid-input handling, and the Week 1 loader's edge-case behaviour.
4. This module's correctness is a prerequisite for every downstream module's results to be trustworthy.

## References

1. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
2. cppreference.com. (n.d.). *std::mt19937*, *std::shuffle*, *std::lround* — C++ Standard Library reference. https://en.cppreference.com/

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Reviewed `trainTestSplit()` and `test_split.cpp` for correctness against the Week 2 task guide and the `GaussianNB` interface, and documented the design decisions behind the rounding/clamping and re-shuffling logic.
- Reason: To confirm the split behaves correctly for small classes and produces a reproducible, unbiased split before other members' modules depend on its output.
