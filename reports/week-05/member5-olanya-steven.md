# Week 5 Contribution – Breast-Cancer Reference Values and the Final Comparison with scikit-learn

**Member:** Olanya Steven (Member 5 in Week 5)
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 5 (final)
**Task:** Cancer reference values, whole-model test, comparison script (Datasets: Breast cancer, plus Iris and Wine in the comparison)
**Files:** `tests/generate_reference.py`, `tests/reference_cancer.h`, `tests/test_cancer.cpp`, `tests/compare_with_sklearn.py`

## 1. Objective

The group's claim is that the classifier written from scratch behaves like scikit-learn's `GaussianNB`. Week 5 adds a third and harder dataset (breast cancer: 30 features, 2 classes). My objective was to prove the claim on that dataset with numbers produced by scikit-learn, and then to prove it once more, in one table, for all three datasets (Iris, Wine, breast cancer).

## 2. What I implemented

1. **`generate_reference.py`** (extended). The script that fits scikit-learn's `GaussianNB(var_smoothing=1e-9)` and writes the answers into C++ headers; it now also writes `reference_cancer.h`.
2. **`reference_cancer.h`.** The generated constants, in the namespace `refcancer`: sample, feature and class counts (569, 30, 2); the 2 priors; the 2 × 30 means and 2 × 30 variances; the effective epsilon; accuracy, balanced accuracy, kappa, macro F1 and ROC AUC; the confusion matrix; and the class probabilities of rows 0, 100 and 400.
3. **`test_cancer.cpp`.** The whole-model test that trains on `breast_cancer.csv` and checks the model against those constants.
4. **`compare_with_sklearn.py`.** The final comparison between the C++ program and scikit-learn for all three datasets (Section 3).

## 3. How it works (with the mathematics)

**The dataset.** `breast_cancer.csv` has 569 rows: 212 malignant and 357 benign. Class ids follow the order in which labels first appear in the file, and the first row is malignant, so malignant = 0 and benign = 1, the same ids as scikit-learn. This matters for the ROC AUC, whose "positive" class is class 1 (benign); with the two classes swapped it would become 1 − AUC.

**The smoothing.** The model is created with `GaussianNB(1e-9, true)`, so epsilon = 1e-9 × (largest variance of any feature over all rows). The largest variance belongs to `worst_area` (323,597.67), so epsilon = 3.2360e-4, which is exactly the `effectiveEpsilon` in the reference file.

**A hand-checkable example.** The confusion matrix on the training data (rows = true class):

| true \ predicted | malignant | benign |
|---|---|---|
| malignant | 189 | 23 |
| benign | 10 | 347 |

- Accuracy = (189 + 347) / 569 = 536 / 569 = **0.9420**.
- Recalls: malignant 189 / 212 = 0.8915, benign 347 / 357 = 0.9720. Balanced accuracy = (0.8915 + 0.9720) / 2 = **0.9317**, lower than accuracy because the weaker class (malignant) counts as much as the bigger one.
- Precisions: malignant 189 / 199 = 0.9497, benign 347 / 370 = 0.9378. F1 = 0.9197 and 0.9546, so macro F1 = **0.9372**.
- Kappa = (po − pe) / (1 − pe). Here po = 0.9420 and the chance agreement is pe = (212×199 + 357×370) / 569² = 174,278 / 323,761 = 0.5383, so kappa = (0.9420 − 0.5383) / (1 − 0.5383) = **0.8744**.
- ROC AUC is the chance that a randomly chosen benign sample scores higher than a randomly chosen malignant one. The score is log P(benign) − log P(malignant). There are 357 × 212 = 75,684 such pairs; AUC = 0.98903 means 830 pairs are in the wrong order and 74,854 are right (74,854 / 75,684 = 0.98903).

**How the comparison script works.** For each dataset `compare_with_sklearn.py`:

1. runs `gnb_main <csv> --metrics`, which trains and tests on all rows and prints one `METRICS,...` line with five numbers (ROC AUC is `NA` when there are more than two classes);
2. computes the same five numbers with scikit-learn on its own copy of the dataset;
3. prints a table and exits with an error if any number differs by more than 1e-9;
4. also shows the 5-fold cross-validation accuracy of both programs, which only agree roughly because the two programs cut the folds differently.

## 4. Tests and results

**Results of the final comparison** (trained and tested on all rows). The largest difference over all 15 numbers is **4.4e-16**, against a limit of 1e-9. For the breast cancer data:

| Measure | C++ (ours) | scikit-learn | Difference |
|---|---|---|---|
| accuracy | 0.9420035149 | 0.9420035149 | 4.4e-16 |
| balanced accuracy | 0.9317491147 | 0.9317491147 | 3.3e-16 |
| kappa | 0.8743870540 | 0.8743870540 | 4.4e-16 |
| macro F1 | 0.9371580036 | 0.9371580036 | 4.4e-16 |
| ROC AUC | 0.9890333492 | 0.9890333492 | 2.2e-16 |
| 5-fold accuracy (different folds) | 0.9421 ± 0.0274 | 0.9385 ± 0.0262 | – |

Iris (accuracy 0.9600) and Wine (accuracy 0.9888) match just as closely. The 5-fold accuracy is the fairer figure for new data, because the other numbers are measured on the same rows the model was trained on.

**Checks made during the review of my files:**

- Every number in `reference_cancer.h` (148 values) equals a fresh scikit-learn run, with no difference at all.
- The C++ model reproduces every constant in the file: epsilon, priors, 60 means, 60 variances, the confusion matrix, the five metrics and the three probability rows. This was run under AddressSanitizer and UndefinedBehaviorSanitizer.
- `breast_cancer.csv` holds exactly scikit-learn's 569 × 30 values, with the same class ids.
- `compare_with_sklearn.py` run against the built program prints **ALL MATCH**, exits with code 0, and produces a table identical to the saved `comparison_table.md`.
- `gnb_main` compiles in C++14 with `-Wall -Wextra` and no warnings.

## 5. Challenges and points that need care

- **Smoothing dominates some features.** Because epsilon is tied to the largest variance (`worst_area`, 323,598) but some features have tiny variances (about 1e-5), epsilon is more than half of the stored variance in 15 of the 60 class variances, and in both classes for six features (`mean_smoothness`, `mean_fractal_dimension`, `smoothness_error`, `concave_points_error`, `symmetry_error`, `fractal_dimension_error`). For `smoothness_error` of the malignant class the real variance is 8.3e-6 while epsilon is 3.2e-4, so 97% of the stored value is smoothing. The result still equals scikit-learn exactly, so it is not a bug, but it explains why accuracy is only 0.942, and scaling the features first would be a possible improvement.
- **Class order.** The comparison only works because each CSV lists the classes in the same order as scikit-learn's. The AUC depends on this; the other four measures do not.
- **The script depends on the program's output format.** It looks for a line starting with `METRICS,`. If `main.cpp` changes that line, the script fails.
- **The script needs a built program.** `gnb_main` with the `--metrics` option comes from Peter's `main.cpp`, so the script can only be run after that is merged. It also needs scikit-learn and numpy and must be run from the repository folder.
- **Merge order.** `reference_cancer.h` merges early (after `breast_cancer.csv`); `test_cancer.cpp` and the script merge after Lyndon's `binaryRocAuc` and Peter's `evaluation` are in, because the test and the AUC need them.
- **Version of scikit-learn.** All numbers were reproduced with scikit-learn 1.8.0. Other versions may differ in the last digits, which the 1e-9 limit allows for.

## 6. What I learned

- Matching a reference to 1e-16 on three datasets is strong evidence that the training, prediction, probability and metric code are all correct.
- A comparison depends on small choices outside the maths, such as the order of the class labels or which class is "positive".
- Smoothing that scales with the largest variance behaves very differently when features have very different sizes; looking at the numbers explained a result that first looked odd.
- Training accuracy is not the same as accuracy on new data, so the cross-validation figure should be quoted next to it.

## 7. Class Structure

- Class used: `GaussianNB`, through its public interface only, and the `Dataset` struct. I did not create a class: my files are two Python scripts, a header of constants (`namespace refcancer`) and a test.
- Data members: none of my own. `reference_cancer.h` holds `const int` and `const double` values and arrays.
- Public functions used: `fit()`, `predict()`, `predictProba()` and the accessors `priors()`, `means()`, `variances()`, `effectiveEpsilon()`; plus the free functions `confusionMatrix()`, `balancedAccuracy()`, `cohenKappa()`, `binaryRocAuc()` and `binaryScores()`.
- Private/public: the model's learned numbers are private. The test reads them only through the `const` accessors, so it can check the model without being able to change it.

## 8. Summary

1. `reference_cancer.h` holds scikit-learn's answers for the breast cancer data, and matches a fresh scikit-learn run exactly.
2. The C++ model reproduces every one of those numbers.
3. `compare_with_sklearn.py` shows that on Iris, Wine and breast cancer the five measures differ from scikit-learn by at most 4.4e-16.
4. Points to mention in the final report: smoothing dominates six features, the comparison relies on class order, and the script needs Peter's `main.cpp`.

## References

1. scikit-learn developers. (n.d.). *sklearn.naive_bayes.GaussianNB* (attributes `class_prior_`, `theta_`, `var_`, `epsilon_`; method `predict_proba`). https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
2. scikit-learn developers. (n.d.). *sklearn.metrics.roc_auc_score*, *balanced_accuracy_score*, *cohen_kappa_score*, *f1_score*. https://scikit-learn.org/stable/api/sklearn.metrics.html
3. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874.
4. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
5. Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository.
6. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188.
7. Aeberhard, S., & Forina, M. (1991). *Wine* [Dataset]. UCI Machine Learning Repository.

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Reviewed `reference_cancer.h`, `compare_with_sklearn.py` and `comparison_table.md`: rebuilt the program, ran the comparison script, compared every constant with a fresh scikit-learn run, checked the C++ model against the constants, and drafted this report from those results.
- Reason: To make sure the report states only numbers that were reproduced, and to explain results such as the dominance of the smoothing on some features.
