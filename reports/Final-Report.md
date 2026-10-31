# Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

**Group 17** – Final Project Report

| | |
|---|---|
| **Course** | |
| **Lecturer** | |
| **Submission** | |
| **Repository** | github.com/Peter-Gowri/group17-gnb-classifier |

**Team members**

| No. | Name | Registration number | Main responsibility |
|---|---|---|---|
| 1 | | | Data loading, splitting, dataset tools |
| 2 | | | Training and saving the model |
| 3 | | | Inference and loading the model |
| 4 | | | Evaluation metrics |
| 5 | DAVID MARK KIYINGI | | Testing and comparison with scikit-learn |
| 6 | | | Reports and documentation |
| 7 | PETER GOWRI STEPHEN | 25/U/0857 | Integration, build system, evaluation, automatic checks |

---

## Abstract

This project implements a Gaussian Naive Bayes (GNB) classifier in C++ without any machine-learning library. The program reads a CSV dataset, trains the model, predicts the class of new samples, and measures its quality with accuracy, confusion matrices, precision, recall, F1-score, balanced accuracy, Cohen's kappa and the area under the ROC curve. Results are validated against scikit-learn on three datasets: Iris, Wine and Breast Cancer. Priors, means, variances, predictions, confusion matrices and every quality measure agree with scikit-learn to within 5 × 10⁻¹⁶. Over five-fold cross-validation the classifier reaches an accuracy of 0.953 on Iris, 0.966 on Wine and 0.942 on Breast Cancer. The code consists of about 2,800 lines in seven modules with 24 automated test programs, builds without warnings under C++14 and C++17, and is checked automatically on every pull request. Seven students developed it in six weeks through GitHub.

---

## 1. Introduction

### 1.1 Problem statement
Classification means assigning an object to one of several known categories from measured properties, for example deciding the species of an iris flower from the size of its petals. A classifier learns from examples whose category is known (training data) and is then used on new examples. The task of this project was to design and implement such a classifier, the Gaussian Naive Bayes classifier, from scratch in C++, and to compare it with scikit-learn.

### 1.2 Objectives
1. Implement GNB without machine-learning libraries.
2. Provide data loading, training, prediction and evaluation as separate, reusable modules.
3. Evaluate honestly: separate training and testing data, cross-validation and repeated testing.
4. Verify correctness against scikit-learn.
5. Work as a team of seven with Git and GitHub, with weekly progress.

### 1.3 Scope
The classifier handles numeric features and any number of classes. Categorical features, missing-value imputation and feature selection are outside the scope.

---

## 2. Background: how Gaussian Naive Bayes works

### 2.1 Bayes' rule
For a sample with feature vector x, the probability that it belongs to class c is

    P(c | x) = P(x | c) × P(c) / P(x)

P(c) is the prior (how common the class is). P(x | c) is the likelihood (how typical x is for class c). P(x) is the same for all classes, so to find the best class it is enough to compare P(x | c) × P(c).

### 2.2 The "naive" and "Gaussian" assumptions
Naive: given the class, the features are assumed to be independent, so the likelihood is a product over features:

    P(x | c) = P(x₁ | c) × P(x₂ | c) × … × P(x_d | c)

Gaussian: each feature of each class is assumed to follow a normal (bell-curve) distribution with its own mean μ and variance σ²:

    P(x_j | c) = 1 / sqrt(2π σ²_cj) × exp( −(x_j − μ_cj)² / (2 σ²_cj) )

The assumption of independence is rarely exactly true, but the classifier often works well anyway because only the ranking of the classes matters, not the exact probabilities.

### 2.3 Training
Training needs no iteration. For each class c and feature j the program computes:
- the prior P(c) = (samples of class c) / (all samples),
- the mean μ_cj,
- the variance σ²_cj (population variance, dividing by the number of samples of the class, as scikit-learn does).

### 2.4 Prediction in log space
Multiplying many small numbers underflows to zero, so the program adds logarithms:

    score(c) = log P(c) + Σⱼ [ −½ log(2π σ²_cj) − (x_j − μ_cj)² / (2 σ²_cj) ]

The class with the highest score is predicted. Ties go to the lower class number. To obtain probabilities, the scores are passed through a softmax, `p_c = exp(score_c − max) / Σ exp(score_k − max)`; subtracting the maximum first prevents overflow.

### 2.5 Variance smoothing
A feature that is constant inside a class has variance 0, which would divide by zero. A small amount is added to every variance. scikit-learn adds `var_smoothing × (largest variance of any feature)` with `var_smoothing = 1e-9`. Our constructor has the same option (`GaussianNB(1e-9, true)`), so numbers can be compared to many decimals.

---

## 3. Design

### 3.1 Architecture
The program is a pipeline of modules. Each module has a header file (the declarations, the "contract") and a source file (the implementation), so that seven people could work at the same time.

    CSV file  ->  load / split  ->  train (fit)  ->  predict  ->  evaluate  ->  report
                  (dataset)        (gnb_training)   (gnb_inference) (metrics, evaluation)
    A trained model can be written to and read from a text file (gnb_save, gnb_load).

| Module | Files | Purpose |
|---|---|---|
| Shared types | `types.h` | `Vector`, `Matrix`, `Labels`, `Dataset` |
| Data | `dataset.h`, `dataset.cpp` | Load CSV, stratified train/test split, k-fold split, summary, save CSV |
| Model | `classifier.h`, `gaussian_nb.h` | The abstract base class and the GNB class |
| Training | `gnb_training.cpp` | Validation, priors, means, variances |
| Inference | `gnb_inference.cpp` | Log density, scores, predictions, probabilities |
| Model files | `gnb_save.cpp`, `gnb_load.cpp` | Save and load a trained model |
| Metrics | `metrics.h`, `metrics.cpp` | Confusion matrix, accuracy, precision, recall, F1, balanced accuracy, kappa, AUC, reports |
| Evaluation | `evaluation.h`, `evaluation.cpp` | Cross-validation, repeated hold-out, binary scores |
| Program | `examples/main.cpp`, `examples/benchmark.cpp` | Command line program and timing benchmark |
| Tests | `tests/` | 24 test programs, reference values, Python helper scripts |

### 3.2 Conventions agreed by the team
- Class numbers are 0 to K−1, in the order the labels first appear in the file.
- `X[i][j]` is sample i, feature j. Means and variances are stored as `[class][feature]`.
- The confusion matrix is `cm[true][predicted]`.
- Every random operation uses a seed (default 42), so results can be repeated.
- All probabilities are handled in log space.

### 3.3 Class design: inheritance, polymorphism and encapsulation
The abstract class `Classifier` defines what every classifier must offer: `fit`, `predict` (for one sample and for many), `predictProba` and `name`. `GaussianNB` inherits from it.

    Classifier  (abstract)                    GaussianNB : public Classifier
    # fitted_, numClasses_, numFeatures_      - epsilon_, relative_, effEpsilon_
    + fit / predict / predictProba            - counts_, priors_, means_, variances_
    + name()          (pure virtual)          + fit / predict / predictProba / name   (override)
    + isFitted() numClasses() numFeatures()   + computePriors / Means / Variances
                                              + logPosteriors, save, load, getters

- **Inheritance:** `GaussianNB` receives `fitted_`, `numClasses_`, `numFeatures_` and the getters from `Classifier` and must implement the pure virtual functions.
- **Polymorphism:** a `Classifier*` that points to a `GaussianNB` calls the `GaussianNB` version of `predict` at run time (virtual functions). The overloads `predict(Vector)` and `predict(Matrix)` are resolved at compile time. A virtual destructor makes deletion through the base pointer safe.
- **Encapsulation:** the model data is private; derived classes see only the protected state; the outside uses public functions and read-only getters. The class protects itself: `fit` validates its input and marks the model as not fitted before it starts, so a failed `fit` never leaves a half-trained model.

### 3.4 Build system and automation
CMake builds one library from all files in `src/`, the main program, a benchmark, and one executable per `tests/test_*.cpp`; `ctest` runs them. The C++ standard can be chosen (`-DCMAKE_CXX_STANDARD=14`), because some team members use an older compiler. A GitHub Actions workflow builds and tests every pull request with C++14 and C++17.

---

## 4. Implementation

### 4.1 Data (`dataset.cpp`)
`loadCSV` reads features from all columns except the last and the class label from the last column. It ignores the invisible byte-order mark that Excel adds, skips blank lines and rows with missing, non-numeric or infinite values, and rows with the wrong number of columns. `trainTestSplit` is stratified: each class is split in the same proportion, so the test set contains all classes. `kFoldSplit` deals the rows of each class round-robin into k folds, so every row is tested exactly once. `featureStats`, `countPerClass`, `printSummary` and `saveCSV` support inspection and saving.

### 4.2 Training (`gnb_training.cpp`)
`fit` validates the input (not empty, matching sizes, rows of equal length, no NaN or infinity, no negative labels), then computes priors (and class counts), means and variances, adds the smoothing term, and sets the model as fitted. If anything is wrong it throws `std::invalid_argument`.

### 4.3 Inference (`gnb_inference.cpp`)
`logGaussianPdf` evaluates the log density (the variance is never allowed below 10⁻³⁰⁰). `logPosteriors` returns one score per class, and −∞ for a class with prior 0. `predict` chooses the highest score. `predictProba` computes the softmax with the maximum subtracted; if every score is −∞ (a sample so far away that all distances overflow) it returns the priors. A model that is not fitted, or a sample with the wrong number of features, raises an error.

### 4.4 Saving and loading (`gnb_save.cpp`, `gnb_load.cpp`)
The model is stored as readable text with a name and version on the first line. Numbers are written with 17 significant digits, which returns exactly the same `double`. `load` reads everything into temporary variables and checks it (header, sizes, finite numbers, priors adding to 1, positive variances); only then does it change the model, so a damaged file never leaves a half-loaded model.

### 4.5 Metrics (`metrics.cpp`)
- Confusion matrix and accuracy.
- Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R), per class, with macro (plain mean) and weighted (by class size) averages.
- Balanced accuracy: the mean recall over the classes that occur; it is not fooled by unbalanced classes.
- Cohen's kappa: agreement beyond chance, `(po − pe) / (1 − pe)`.
- ROC AUC for two classes: the probability that a random positive sample gets a higher score than a random negative one; computed from ranks, with ties counting one half. The score used is log P(class 1 | x) − log P(class 0 | x), which never saturates.
- Mean and sample standard deviation of repeated results.

### 4.6 Evaluation (`evaluation.cpp`)
`crossValidate` trains a fresh model on each fold, tests it on the held-out fold, records accuracy and macro F1, and returns mean, standard deviation and the summed confusion matrix. `repeatedHoldout` does the same with many random splits (seeds 1, 2, 3, …).

### 4.7 The program
    gnb_main [csv] [test_ratio] [seed]     one train/test split
    gnb_main [csv] --cv K [seed]           K-fold cross-validation
    gnb_main [csv] --runs N [test_ratio]   N random splits
    gnb_main [csv] --summary               describe the dataset
    gnb_main [csv] ... --save FILE         train and save the model
    gnb_main [csv] --load FILE             test a saved model
    gnb_main [csv] --metrics               train and test on all rows, print one line of numbers
    add --smooth (scikit-learn style smoothing)  and  --full (complete report)

---

## 5. Testing and validation

### 5.1 Strategy
1. **Unit tests** for each function, with answers that can be checked by hand.
2. **Reference tests**: whole-model results compared with scikit-learn (priors, means, variances, scores, probabilities, predictions, confusion matrices, quality measures) on Iris, Wine and Breast Cancer.
3. **Robustness tests**: bad input must give a clear error and never a wrong answer; extreme numbers (1,000 features, huge distances, zero variance) must stay finite and valid.
4. **Round-trip tests**: a saved and reloaded model must be identical.
5. **Statistical test**: on data created from Gaussians with known mean and variance, training must recover them.
6. **Automatic checks**: every pull request is built and tested with C++14 and C++17.

### 5.2 Test programs (24)
| Test | Checks | Owner |
|---|---|---|
| `test_dataset`, `test_datasets_final` | Loading Iris, Wine, Breast Cancer: sizes, class counts, label order | 1 |
| `test_split`, `test_kfold` | Stratified split, k-fold, loader edge cases | 1 |
| `test_summary` | Statistics against numpy, summary text, CSV round trip | 1 |
| `test_training`, `test_training_edge` | Priors, means, variances, smoothing, bad input | 2 |
| `test_synthetic` | Recovery of known means, variances and priors | 2 |
| `test_save` | File content and error cases | 2 |
| `test_inference`, `test_proba` | Log density, predictions, softmax probabilities | 3 |
| `test_extreme` | Large and small numbers, 1,000 features, ties | 3 |
| `test_load` | Reading a model, nine kinds of damaged files | 3 |
| `test_metrics`, `test_metrics_prf`, `test_metrics_week3`, `test_metrics_week4` | Confusion matrix, precision, recall, F1, averages, balanced accuracy, kappa | 4 |
| `test_auc` | ROC AUC (values from scikit-learn), full report text | 4 |
| `test_gnb`, `test_wine`, `test_cancer` | Whole model against scikit-learn on three datasets | 5 |
| `test_modelio` | Save then load gives an identical model | 5 |
| `test_evaluation`, `test_oop` | Cross-validation, repeated hold-out, class hierarchy | 7 |

### 5.3 Comparison with scikit-learn
The script `tests/compare_with_sklearn.py` runs our program on each dataset (training and testing on all rows) and computes the same numbers with scikit-learn `GaussianNB(var_smoothing=1e-9)`.

| Dataset | Accuracy | Balanced accuracy | Kappa | Macro F1 | ROC AUC |
|---|---|---|---|---|---|
| Iris (ours = scikit-learn) | 0.9600 | 0.9600 | 0.9400 | 0.9600 | – |
| Wine (ours = scikit-learn) | 0.9888 | 0.9897 | 0.9829 | 0.9890 | – |
| Breast Cancer (ours = scikit-learn) | 0.9420 | 0.9317 | 0.8744 | 0.9372 | 0.9890 |

The largest difference between our value and the scikit-learn value over all 15 numbers is 4.4 × 10⁻¹⁶, which is rounding error of the computer. Confusion matrices are identical:

| Dataset | Confusion matrix (rows = true class) |
|---|---|
| Iris | [[50, 0, 0], [0, 47, 3], [0, 3, 47]] |
| Wine | [[58, 1, 0], [0, 70, 1], [0, 0, 48]] |
| Breast Cancer | [[189, 23], [10, 347]] |

---

## 6. Experiments and results

### 6.1 Datasets
| Dataset | Samples | Features | Classes | Class sizes |
|---|---|---|---|---|
| Iris (Fisher, 1936) | 150 | 4 | 3 | 50 / 50 / 50 |
| Wine (UCI) | 178 | 13 | 3 | 59 / 71 / 48 |
| Breast Cancer Wisconsin, diagnostic | 569 | 30 | 2 | 212 malignant / 357 benign |

### 6.2 Accuracy on unseen data (mean ± standard deviation)
Training and testing on the same rows overestimates quality, so the honest numbers come from data the model has not seen.

| Dataset | 5-fold cross-validation | 10-fold cross-validation | 10 random 80/20 splits | scikit-learn 5-fold (its own folds) |
|---|---|---|---|---|
| Iris | 0.9533 ± 0.0380 | 0.9533 ± 0.0450 | 0.9500 ± 0.0324 | 0.9467 ± 0.0447 |
| Wine | 0.9663 ± 0.0307 | 0.9660 ± 0.0481 | 0.9722 ± 0.0227 | 0.9719 ± 0.0282 |
| Breast Cancer | 0.9421 ± 0.0274 | 0.9403 ± 0.0322 | 0.9504 ± 0.0168 | 0.9385 ± 0.0262 |

The "±" value is the standard deviation: how much the result changes with the choice of data. Our folds and scikit-learn's folds are different, so the two columns agree only roughly, as expected.

### 6.3 One split in detail (80/20, seed 42)
| Dataset | Test samples | Accuracy | Balanced accuracy | Kappa | Notes |
|---|---|---|---|---|---|
| Iris | 30 | 0.9667 | 0.9667 | 0.9500 | one virginica predicted as versicolor |
| Wine | 36 | 1.0000 | 1.0000 | 1.0000 | no mistakes |
| Breast Cancer | 113 | 0.9381 | 0.9313 | 0.8667 | AUC 0.988; 4 malignant missed, 3 benign flagged |

Iris per-class result of that split (precision / recall / F1): setosa 1.00 / 1.00 / 1.00, versicolor 0.91 / 1.00 / 0.95, virginica 1.00 / 0.90 / 0.95.

### 6.4 Speed
Median of five runs on the development machine (2 cores, 2.8 GHz), datasets copied to larger sizes:

| Rows | Features | Training (ms) | Predicting all rows (ms) | Per sample (µs) |
|---|---|---|---|---|
| 569 (Breast Cancer) | 30 | 0.07 | 0.26 | 0.45 |
| 56,900 | 30 | 22.5 | 23.6 | 0.42 |
| 569,000 | 30 | 567 | 234 | 0.41 |
| 178,000 (Wine ×1000) | 13 | 29.6 | 52.9 | 0.30 |
| 150,000 (Iris ×1000) | 4 | 5.6 | 19.3 | 0.13 |

Training and prediction grow in direct proportion to the number of rows and features (cost O(n·d)), as theory predicts: the time per sample stays constant when the data grows a thousandfold. Half a million samples with 30 features train in about half a second.

### 6.5 Discussion of the results
- On Iris, the only confusion is between versicolor and virginica, the two species whose measurements overlap. Setosa is always correct.
- Wine is almost perfectly separable by GNB (cross-validation 0.966, one split perfect).
- Breast Cancer is the hardest set: features such as radius, perimeter and area are strongly correlated, which violates the independence assumption. Even so, accuracy is 94% and the AUC is 0.989, which means the model ranks malignant above benign cases very reliably; the threshold could be moved to reduce missed malignant cases if that matters more than false alarms.
- The standard deviations of 0.02–0.05 show that a single split can differ by several points from the average, which is why we report cross-validation and repeated splits.

---

## 7. Discussion

**Strengths.** The classifier is simple, trains in a single pass, predicts in constant time per sample, needs little data, gives probabilities, and its results are easy to explain: each class is described by a mean and a variance per feature. Our implementation is verified against scikit-learn and robust against bad input.

**Limitations.** The independence assumption does not hold for correlated features (seen on Breast Cancer). The Gaussian assumption is wrong for features that are not bell-shaped, such as counts or skewed values. The probabilities of Naive Bayes tend to be overconfident (near 0 or 1) even when accuracy is good. Only numeric features are supported. A class that does not occur in the training data can never be predicted.

**Possible improvements.** Standardising or transforming features (for example a logarithm for skewed data), selecting uncorrelated features, other densities for non-Gaussian features, support for categorical features, and a probability calibration step.

---

## 8. Teamwork and project management

### 8.1 Timeline
| Week | Main results |
|---|---|
| 1 | Folder structure, shared types and interface, CSV loader, priors, means, variances, log density, confusion matrix and accuracy, test tool, Iris reference values |
| 2 | Train/test split, `fit()` and `predict()`, precision, recall, F1, whole-model test against scikit-learn, first end-to-end program |
| 3 | k-fold and repeated testing, probabilities, Wine dataset, edge cases, class hierarchy (inheritance, polymorphism, encapsulation) |
| 4 | Save and load a model, dataset summary, balanced accuracy and kappa, automatic build check on GitHub, first full CMake build |
| 5 | Third dataset, ROC AUC, extreme-value and synthetic-data tests, benchmark, automatic comparison with scikit-learn, final report |

### 8.2 Way of working
- One Git branch per member and week; only the owner edits a file; interface changes go through Member 7.
- Pull requests are merged in dependency order (interface first, then independent modules, then tests, then the program).
- Header files were agreed before implementation so that members did not wait for each other.
- Each member wrote an individual report each week; the team report summarised the progress for the lecturer.

### 8.3 Problems met and how they were solved
| Problem | Solution |
|---|---|
| Header files placed in the wrong folder (`types.h: No such file`) | Moved into `include/group17-gnb/`; folder layout written down in the README |
| Merge conflicts in `CMakeLists.txt` and `dataset.h` | Only the owner edits a file; conflicts resolved by keeping the owner's version; one member restarted on a clean branch |
| Numbers differed from scikit-learn in the last decimals | scikit-learn scales the smoothing by the largest variance; added the same option |
| Old compilers (GCC 6) | Code limited to C++14 syntax and tested with both standards |
| A missing reference file and a wrong `DATA_DIR` made the first automatic build fail | The automatic check found them; both were fixed in small pull requests |
| Local changes blocked switching branches | Backups, `git stash`, and the rule to add files by name, never `git add .` |
| Learning Git and GitHub from nothing | Step-by-step guides every week and peer help |

---

## 9. Conclusion

The project produced a complete, tested Gaussian Naive Bayes classifier in C++ that matches scikit-learn on three datasets to rounding precision, evaluates itself with seven quality measures and three testing methods, saves and loads trained models, and is fast enough for half a million samples in about half a second. Beyond the program, the team learned how to design shared interfaces, test against a trusted reference, and collaborate with Git. Future work could include feature scaling, correlated-feature handling and more distributions.

---

## References
1. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
2. Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7, 179–188.
5. Forina, M. et al. Wine dataset. UCI Machine Learning Repository.
6. Wolberg, W. H., Street, W. N., Mangasarian, O. L. Breast Cancer Wisconsin (Diagnostic) dataset. UCI Machine Learning Repository.
7. scikit-learn documentation: `sklearn.naive_bayes.GaussianNB`, `sklearn.metrics`.

---

## Appendix A – Build and run
    mkdir build
    cd build
    cmake ..
    cmake --build .
    ctest --output-on-failure          # expected: 100% tests passed, 0 tests failed out of 24
    ./gnb_main ../examples/data/iris.csv
    ./gnb_main ../examples/data/breast_cancer.csv --cv 5 --smooth --full
    ./gnb_benchmark
    python ../tests/compare_with_sklearn.py gnb_main   (from the repo folder, needs scikit-learn)

## Appendix B – Size of the project
| Part | Lines |
|---|---|
| `src/` | about 850 |
| `include/group17-gnb/` | about 230 |
| `examples/` | about 190 |
| `tests/` | about 1,500 |
| Total | about 2,800 |
