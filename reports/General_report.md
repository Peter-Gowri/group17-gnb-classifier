# General Report - Gaussian Naive Bayes Classifier from Scratch in C++ (Group 17)

## Table of contents

[Group Members and Contributions](<General_report.md#group-members-and-contributions>)

[Commit history proof of contribution](<General_report.md#commit-history-proof-of-contribution>)

[Requirements and Dependencies](<General_report.md#requirements-and-dependencies>)

[The Library at a Glance](<General_report.md#the-library-at-a-glance>)

[Algorithm Implementation Summary](<General_report.md#algorithm-implementation-summary>)

[Command-line app: gnb_main](<General_report.md#command-line-app-gnb_main>)

[Project Structure](<General_report.md#project-structure>)

[OOP Concepts used in our library](<General_report.md#oop-concepts-used-in-our-library>)

[Building the library](<General_report.md#building-the-library>)

[Use the Library in Your Own Program](<General_report.md#use-the-library-in-your-own-program>)

[Run the Tests and Documentation](<General_report.md#run-the-tests-and-documentation>)

[Results and Comparison with scikit-learn](<General_report.md#results-and-comparison-with-scikit-learn>)

[Examples](<General_report.md#examples>)

[Limitations](<General_report.md#limitations>)

[Debug report](<General_report.md#debug-report-had-help-from-ai>)

[Additional Documentation & Links](<General_report.md#additional-documentation--links>)

[AI clause for entire project](<General_report.md#ai-clause-for-entire-project>)

[References](<General_report.md#references>)

---

## Group Members and Contributions

| Name | Student Number | Project Role / Assigned Module |
| ----- | ----- | ----- |
| AMUJO MARTHA ERUTE|25/U/08685/PS | AMUJO MARTHA ERUTE / Data: `dataset.h`, `dataset.cpp` (CSV loader, stratified split, k-fold split, summary, save CSV) / data tests |
|OLANYA STEVEN |25/U/1523 |  Member 2 / Training: `gnb_training.cpp` (priors, means, variances, smoothing) and `gnb_save.cpp` (save the model) / training and synthetic-data tests |
|NATURINDA MACKLYNE | |  Member 3 / Inference: `gnb_inference.cpp` (log density, predictions, probabilities) and `gnb_load.cpp` (load the model) / extreme-value and load tests |
|BWAMBALE LYNDON |25/U/0827 |  Member 4  / Metrics: `metrics.h`, `metrics.cpp` (confusion matrix, precision, recall, F1, balanced accuracy, kappa, ROC AUC, reports) / metrics tests |
| DAVID MARK KIYINGI | | Member 5 / Testing and comparison with scikit-learn (Weeks 1-4), final report and documentation (Week 5) / `test_gnb`, `test_wine`, `test_modelio` |
|MBAHIMBA MARIA |25/u/08594/PS | Member 6 / Reports and documentation (Weeks 1-4), cancer tests, reference values and the scikit-learn comparison script (Week 5) / `test_cancer`, `compare_with_sklearn.py` |
| PETER GOWRI STEPHEN | 25/U/0856 | Member 7 (Lead) / shared types, `Classifier` base class, `GaussianNB` class contract, evaluation (`evaluation.h`, `evaluation.cpp`), `gnb_main`, `gnb_benchmark`, CMake, GitHub Actions, merges, `test_evaluation`, `test_oop` |

Members 5 and 6 swapped roles for the final week so that the documents and the cancer tests were both finished on time.

## Commit history proof of contribution

You can view the contributions made by [AMUJO MARTHA](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=GITHUB-HANDLE-1).

You can view the contributions made by [OLANYA STEVEN](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=GITHUB-HANDLE-2).

You can view the contributions made by [NATURINDA MACKLYNE](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=GITHUB-HANDLE-3).

You can view the contributions made by [BWAMBALE LYNDON](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=GITHUB-HANDLE-4).

You can view the contributions made by [(DAVID MARK KIYINGI)](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=GITHUB-HANDLE-5).

You can view the contributions made by [MBAHIMBA MARIA](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=GITHUB-HANDLE-6).

You can view the contributions made by [PETER GOWRI STEPHEN](https://github.com/Peter-Gowri/group17-gnb-classifier/commits/main/?author=Peter-Gowri).

(Replace each `GITHUB-HANDLE-N` with the member's GitHub user name before submitting.)

## Requirements and Dependencies

- **Compiler:** needs C++14 support or newer (tested with C++14 and C++17 on GitHub, and with MinGW g++ on Windows).
- **CMake:** version 3.10 or newer.
- **Git:** only to clone the repository.
- **Outside libraries:** None. Everything is written by us from scratch. No machine-learning library is used.
- **Python with scikit-learn:** optional, used only by `tests/generate_reference.py` and `tests/compare_with_sklearn.py` to create and check reference numbers. The library and its tests do not need it.

## The Library at a Glance

| Module | Files | What it provides | Guide |
| ----- | ----- | ----- | ----- |
| Shared types | `types.h` | `Vector`, `Matrix`, `Labels`, `Dataset` | [types.h](../include/group17-gnb/types.h) |
| Data | `dataset.h`, `dataset.cpp` | `loadCSV`, `trainTestSplit` (stratified), `kFoldSplit`, `featureStats`, `countPerClass`, `printSummary`, `saveCSV` | [dataset.h](../include/group17-gnb/dataset.h) |
| Classifier base | `classifier.h` | Abstract class `Classifier` (pure virtual `fit`, `predict`, `predictProba`, `name`) | [classifier.h](../include/group17-gnb/classifier.h) |
| Model | `gaussian_nb.h` | Class `GaussianNB : public Classifier` | [gaussian_nb.h](../include/group17-gnb/gaussian_nb.h) |
| Training | `gnb_training.cpp` | `fit`, `computePriors`, `computeMeans`, `computeVariances` | [gnb_training.cpp](../src/gnb_training.cpp) |
| Inference | `gnb_inference.cpp` | `logGaussianPdf`, `logPosteriors`, `predict`, `predictProba` | [gnb_inference.cpp](../src/gnb_inference.cpp) |
| Model files | `gnb_save.cpp`, `gnb_load.cpp` | `save`, `load` (text file, 17 digits, all-or-nothing load) | [gnb_save.cpp](../src/gnb_save.cpp), [gnb_load.cpp](../src/gnb_load.cpp) |
| Metrics | `metrics.h`, `metrics.cpp` | Confusion matrix, accuracy, precision, recall, F1 (macro and weighted), balanced accuracy, Cohen's kappa, ROC AUC, printed reports | [metrics.h](../include/group17-gnb/metrics.h) |
| Evaluation | `evaluation.h`, `evaluation.cpp` | `crossValidate`, `repeatedHoldout`, `printEvalResult`, `binaryScores` | [evaluation.h](../include/group17-gnb/evaluation.h) |
| Program | `examples/main.cpp`, `examples/benchmark.cpp` | Command-line program and timing benchmark | [main.cpp](../examples/main.cpp) |
| Tests | `tests/` | 24 test programs, reference values, two Python helper scripts | [tests](../tests/) |

## Algorithm Implementation Summary

The library implements one classifier, Gaussian Naive Bayes, and everything around it that is needed to use it honestly: loading data, splitting it, training, predicting, saving, loading, and measuring quality. The code is about 2,900 lines (library, program and tests) in seven modules.

### 1. Idea

For a sample with feature vector x, the class with the largest `P(c) x P(x1|c) x ... x P(xd|c)` is chosen. "Naive" means the features are assumed independent inside a class. "Gaussian" means each feature of each class follows a bell curve with its own mean and variance.

### 2. Training (`gnb_training.cpp`)

No iteration is needed. For each class: prior = (samples of the class) / (all samples); mean and population variance per feature. A small smoothing value is added to every variance so that a constant feature never divides by zero. With `GaussianNB(1e-9, true)` the smoothing is `1e-9 x (largest feature variance)`, the same rule as scikit-learn `var_smoothing`. `fit` validates its input (not empty, equal sizes, no NaN or infinity, no negative labels) and throws `std::invalid_argument` if anything is wrong.

### 3. Prediction (`gnb_inference.cpp`)

All work is done with logarithms, because multiplying many small numbers underflows to zero:

    score(c) = log P(c) + sum over j of [ -0.5 log(2 pi var_cj) - (x_j - mean_cj)^2 / (2 var_cj) ]

The highest score wins; ties go to the lower class number. Probabilities come from a softmax with the maximum subtracted first (prevents overflow). If every score is minus infinity, the priors are returned.

### 4. Splitting and testing (`dataset.cpp`, `evaluation.cpp`)

- Stratified train/test split: each class is split in the same proportion, so the test set contains all classes.
- k-fold cross-validation: rows of each class are dealt into k folds; every row is tested exactly once.
- Repeated hold-out: many random splits (seeds 1, 2, 3, ...), reporting mean and standard deviation.
- Every random operation uses a seed (default 42), so results can be repeated.

### 5. Quality measures (`metrics.cpp`)

Confusion matrix `cm[true][predicted]`, accuracy, precision / recall / F1 per class with macro and weighted averages, balanced accuracy, Cohen's kappa, and the ROC AUC for two classes (rank method, ties count one half). The AUC score is `log P(class 1 | x) - log P(class 0 | x)`, which never saturates.

### 6. Saving and loading (`gnb_save.cpp`, `gnb_load.cpp`)

The model is written as readable text, first line `GNB-MODEL 1`. Numbers have 17 significant digits, so the same `double` comes back exactly. `load` reads into temporary variables, checks them (header, sizes, finite numbers, priors adding to 1, positive variances) and only then changes the model, so a damaged file never leaves a half-loaded model.

### 7. Verification

24 test programs. Whole-model results (priors, means, variances, scores, probabilities, predictions, confusion matrices, quality measures) agree with scikit-learn on Iris, Wine and Breast Cancer to within 5 x 10^-16. Details are in [Results and Comparison with scikit-learn](<General_report.md#results-and-comparison-with-scikit-learn>).

## Stateful Design in this Library

Unlike a library of independent functions, `GaussianNB` is **stateful on purpose**. The trained model (priors, means, variances) is the state, exactly like `fit()` and `predict()` in scikit-learn.

### Why it was a good idea

* **Train once, predict many times:** the expensive part (one pass over the data) is done once in `fit`. Each prediction then costs only O(d x K) for d features and K classes.
* **Same pattern as industry libraries:** scikit-learn stores the learned values as the object's state; our class does the same, so our results can be compared one-to-one.
* **The state can be saved:** because the whole model is a few arrays, `save` and `load` can write and restore it exactly.

### What it costs

* **Risk of a half-trained object.** We protect against this: `fit` marks the model as not fitted before it starts, so a failed `fit` never leaves a half-trained model, and `predict` on an unfitted model throws an error. `load` is all-or-nothing for the same reason.
* **Copies are heavier than a stateless function.** A model holds K x d means and K x d variances.

## Command-line app: gnb_main

| | |
|---|---|
| Owner | Peter Gowri Stephen (Member 7) |
| Files | `examples/main.cpp`, `examples/benchmark.cpp`, `examples/data/*.csv` |
| Build targets | `gnb_main`, `gnb_benchmark` (both linked against the `gnb` library) |

### 1. What it does

A command-line program that loads a CSV file (features in all columns except the last, class label in the last), trains the classifier and reports how good it is. If no file is given it uses `examples/data/iris.csv`.

### 2. Commands

| Command | What it does |
|---|---|
| `gnb_main [csv] [test_ratio] [seed]` | One stratified train/test split (default 0.2 and seed 42) |
| `gnb_main [csv] --cv K [seed]` | K-fold cross-validation (mean, standard deviation, summed confusion matrix) |
| `gnb_main [csv] --runs N [test_ratio]` | N random splits, mean and standard deviation |
| `gnb_main [csv] --summary` | Describe the dataset (size, classes, feature statistics) |
| `gnb_main [csv] 0.2 42 --save FILE` | Train and save the model |
| `gnb_main [csv] --load FILE` | Test a saved model on every row of the file |
| `gnb_main [csv] --metrics` | Train and test on all rows, print one line of numbers |
| `gnb_main [csv] --predict` | Show true class, predicted class, confidence and correct/WRONG for the first 10 test samples |
| `gnb_main [csv] --sample a,b,c,d` | Predict one new sample typed on the command line, with the probability of every class |
| add `--smooth` | scikit-learn style variance smoothing |
| add `--full` | Complete report (per-class table, balanced accuracy, kappa, AUC) |

### 3. How input is handled

- `loadCSV` ignores the invisible byte-order mark that Excel adds, skips blank lines, and skips rows with missing, non-numeric or infinite values or the wrong number of columns.
- `--sample` reads comma-separated numbers with `strtod`; a bad value gives `--sample: 'abc' is not a number`, and the wrong count gives `--sample needs N numbers (the data has N features) but M were given`.
- A test ratio must be between 0 and 1, otherwise the program prints an error and stops.

### 4. How errors are handled

Library errors are thrown as `std::invalid_argument` (bad input), and `main` catches them and prints a clear message instead of crashing. A model that is not fitted, a sample with the wrong number of features, and a damaged model file all give an error and never a wrong answer.

### 5. Why it is written this way

| Decision | Reason |
|---|---|
| One program with options instead of many programs | One place to demonstrate everything; the options map to the weekly work |
| Fixed seed by default (42) | Results can be repeated and compared |
| `--sample` and `--predict` | The lecturer's team asked for a live, practical demonstration |
| `--metrics` prints one line | Easy to compare with scikit-learn by a script |
| `--smooth` | Makes our numbers equal scikit-learn's to many decimals |

### 6. Building and running (Windows, PowerShell in VS Code)

```powershell
mkdir build
cd build
cmake ..
cmake --build .
.\gnb_main.exe ..\examples\data\iris.csv --sample 5.9,3.0,5.1,1.8
```

## Project Structure

We used the following structure for our project:

```
group17-gnb-classifier/
├── .github/
│   └── workflows/
│       └── build.yml
├── include/
│   └── group17-gnb/
│       ├── types.h
│       ├── classifier.h
│       ├── gaussian_nb.h
│       ├── dataset.h
│       ├── metrics.h
│       └── evaluation.h
├── src/
│   ├── dataset.cpp
│   ├── gnb_training.cpp
│   ├── gnb_inference.cpp
│   ├── gnb_save.cpp
│   ├── gnb_load.cpp
│   ├── metrics.cpp
│   └── evaluation.cpp
├── examples/
│   ├── main.cpp
│   ├── benchmark.cpp
│   └── data/
│       ├── iris.csv
│       ├── wine.csv
│       └── breast_cancer.csv
├── tests/
│   ├── test_utils.h
│   ├── reference_values.h
│   ├── reference_wine.h
│   ├── reference_cancer.h
│   ├── reference_week4.h
│   ├── generate_reference.py
│   ├── compare_with_sklearn.py
│   ├── test_dataset.cpp
│   ├── test_datasets_final.cpp
│   ├── test_split.cpp
│   ├── test_kfold.cpp
│   ├── test_summary.cpp
│   ├── test_training.cpp
│   ├── test_training_edge.cpp
│   ├── test_synthetic.cpp
│   ├── test_save.cpp
│   ├── test_inference.cpp
│   ├── test_proba.cpp
│   ├── test_extreme.cpp
│   ├── test_load.cpp
│   ├── test_metrics.cpp
│   ├── test_metrics_prf.cpp
│   ├── test_metrics_week3.cpp
│   ├── test_metrics_week4.cpp
│   ├── test_auc.cpp
│   ├── test_gnb.cpp
│   ├── test_wine.cpp
│   ├── test_cancer.cpp
│   ├── test_modelio.cpp
│   ├── test_evaluation.cpp
│   └── test_oop.cpp
├── reports/
│   ├── General_report.md
│   ├── week-01/  (week-01.md and individual/)
│   ├── week-02/  (week-02.md and individual/)
│   ├── week-03/  (week-03.md and individual/)
│   ├── week-04/  (week-04.md, task-guide-week-04.md and individual/)
│   ├── week-05/
│   │   ├── final-report.md
│   │   ├── week-05.md
│   │   ├── task-guide-week-05.md
│   │   ├── comparison_table.md
│   │   ├── presentation-outline.md
│   │   ├── demo-script.md
│   │   ├── qa-prep.md
│   │   └── individual/
│   └── week-06/
├── CMakeLists.txt
└── README.md
```

## OOP Concepts used in our library

### Inheritance of our library

The abstract class `Classifier` defines what every classifier must offer. `GaussianNB` inherits from it with `public` inheritance.

```
Classifier  (abstract)                      GaussianNB : public Classifier
# fitted_, numClasses_, numFeatures_        - epsilon_, relative_, effEpsilon_
+ virtual ~Classifier()                     - counts_, priors_, means_, variances_
+ fit(X, y)              = 0                + fit(X, y)              override
+ predict(x)             = 0                + predict(x)             override
+ predict(X)             = 0                + predict(X)             override
+ predictProba(x)        = 0                + predictProba(x)        override
+ predictProba(X)        = 0                + predictProba(X)        override
+ name()                 = 0                + name()                 override
+ isFitted() numClasses() numFeatures()     + computePriors / computeMeans / computeVariances
                                            + logGaussianPdf (static), logPosteriors
                                            + save, load, effectiveEpsilon, classCounts,
                                              priors, means, variances (getters)
```

`#` means protected, `-` private, `+` public, `= 0` pure virtual.

Relationship between the shared types and the classes:

```
Dataset { X : Matrix, y : Labels, classNames, featureNames }
     |
     |-- loadCSV / trainTestSplit / kFoldSplit --> Dataset (train), Dataset (test)
     |
     |-- GaussianNB::fit(X, y)            (a GaussianNB is-a Classifier)
     |-- GaussianNB::predict / predictProba
     |
     |-- confusionMatrix(yTrue, yPred) --> metrics (accuracy, precision, recall, F1, kappa, AUC)
     |
     |-- crossValidate / repeatedHoldout  (create a fresh GaussianNB per fold, call metrics)
```

### Class layouts

| Class / struct | Owner | Data members | Member functions |
| :--- | :--- | :--- | :--- |
| **Dataset** (`types.h`) | Member 7 | `Matrix X`, `Labels y`, `std::vector<std::string> classNames`, `featureNames` | `int numClasses() const` |
| **Classifier** (abstract, `classifier.h`) | Member 7 | `protected: bool fitted_`, `int numClasses_`, `int numFeatures_` | `virtual void fit(const Matrix&, const Labels&) = 0`<br>`virtual int predict(const Vector&) const = 0`<br>`virtual Labels predict(const Matrix&) const = 0`<br>`virtual Vector predictProba(const Vector&) const = 0`<br>`virtual Matrix predictProba(const Matrix&) const = 0`<br>`virtual std::string name() const = 0`<br>`bool isFitted() const`, `int numClasses() const`, `int numFeatures() const`<br>`virtual ~Classifier()` |
| **GaussianNB** (`gaussian_nb.h`) | Members 2, 3, 7 | `private: double epsilon_`, `bool relative_`, `double effEpsilon_`, `std::vector<int> counts_`, `Vector priors_`, `Matrix means_`, `Matrix variances_` | `explicit GaussianNB(double varEpsilon = 1e-9, bool relativeSmoothing = false)`<br>`fit`, `predict` (x2), `predictProba` (x2), `name` (all `override`)<br>`void computePriors(const Labels&)`<br>`void computeMeans(const Matrix&, const Labels&)`<br>`void computeVariances(const Matrix&, const Labels&)`<br>`static double logGaussianPdf(double x, double mean, double var)`<br>`Vector logPosteriors(const Vector&) const`<br>`void save(const std::string&) const`, `void load(const std::string&)`<br>`double effectiveEpsilon() const`<br>`const std::vector<int>& classCounts() const`<br>`const Vector& priors() const`, `means() const`, `variances() const` |
| **Data functions** (`dataset.h`) | Member 1 | none (free functions) | `Dataset loadCSV(path, hasHeader)`<br>`std::pair<Dataset,Dataset> trainTestSplit(data, testRatio, seed)`<br>`std::vector<std::pair<Dataset,Dataset>> kFoldSplit(data, k, seed)`<br>`featureStats`, `countPerClass`, `printSummary`, `saveCSV`, `printHead` |
| **Metric functions** (`metrics.h`) | Member 4 | none (free functions) | `confusionMatrix(yTrue, yPred, numClasses)`, `accuracy`, `perClassMetrics`, `balancedAccuracy`, `cohenKappa`, `binaryRocAuc`, `printReport`, `printConfusionMatrix`, `printFullReport` |
| **EvalResult and functions** (`evaluation.h`) | Member 7 | result struct holding mean and standard deviation of accuracy and macro F1 and the summed confusion matrix | `EvalResult crossValidate(data, k, seed, epsilon, ...)`<br>`EvalResult repeatedHoldout(data, runs, testRatio, firstSeed, ...)`<br>`void printEvalResult(...)`<br>`Vector binaryScores(const GaussianNB&, const Matrix&)` |

## Encapsulation

*   **Related behaviour is grouped in a class.** All model data and the operations on it are in `GaussianNB`.
*   **Interface and implementation are separate.** Declarations are in `include/group17-gnb/*.h` and the working code is in `src/*.cpp`, so a user needs only the headers. One class is implemented across several files (`gnb_training.cpp`, `gnb_inference.cpp`, `gnb_save.cpp`, `gnb_load.cpp`) so that four members could work on it at the same time.
*   **The model data is private.** `priors_`, `means_`, `variances_`, `counts_` and the smoothing values cannot be changed from outside. The outside world reads them through `const` getters that return `const` references.
*   **Protected state for child classes.** `fitted_`, `numClasses_` and `numFeatures_` are `protected` in `Classifier`: visible to `GaussianNB`, hidden from the rest of the program.
*   **The class protects itself.** `fit` validates its input and marks the model as not fitted before it starts, so a failed `fit` never leaves a half-trained model. `load` checks the whole file before it changes anything.
*   **The caller's data is protected.** Data is taken as `const&`, so it cannot be changed by the library.
*   **Bad input is rejected at the boundary.** Training, prediction and loading throw `std::invalid_argument` (or a clear error) instead of working with invalid values.

## Polymorphism

*   **Runtime polymorphism (virtual functions).** A `Classifier*` that points to a `GaussianNB` calls the `GaussianNB` version of `predict` at run time. The virtual destructor makes deleting through the base pointer safe:
    ```cpp
    GaussianNB model;
    Classifier* c = &model;
    c->fit(X, y);                 // runs GaussianNB::fit
    int label = c->predict(x);    // runs GaussianNB::predict
    std::cout << c->name();       // prints "GaussianNB"
    ```
    This is tested in `tests/test_oop.cpp`.
*   **Function overloading (compile-time polymorphism).** `predict(const Vector&)` and `predict(const Matrix&)` have the same name; the compiler picks the right one from the argument. The same holds for `predictProba`.
*   **Extensibility.** A second classifier (for example another Naive Bayes variant) only has to inherit from `Classifier` and implement the six pure virtual functions; `crossValidate`-style code written against the base class would work with it.
*   **Exceptions.** `what()` is a virtual function of `std::exception`; `main` catches errors through `const std::exception&` and the call runs the version belonging to the actual error object.

## Templates

We were asked to make matrices and models accept all numeric types (`int`, `double`, `float`, `short`) with templates or concepts. **We have not done this.** All numeric data in our library is `double`.

### 1. What we have now

| Item | File | Type used |
| :--- | :--- | :--- |
| `Vector` | `include/group17-gnb/types.h` | `using Vector = std::vector<double>;` |
| `Matrix` | `include/group17-gnb/types.h` | `using Matrix = std::vector<Vector>;` |
| `Labels` | `include/group17-gnb/types.h` | `using Labels = std::vector<int>;` |
| `GaussianNB` | `include/group17-gnb/gaussian_nb.h` | all statistics stored as `double` |

### 2. Why we used `double` only

* **Reference values:** scikit-learn computes in 64-bit floating point, so using `double` made it possible to match it to about 10^-16.
* **Naive Bayes needs real numbers:** means, variances and log-probabilities are fractional even when the data are integers, so internal storage would stay floating point anyway. Only the input type would change.
* **Time:** the interface had to be fixed in Week 1 so that seven people could work in parallel.

### 3. How it can be generalised (next step)

```cpp
template <typename T>            // T = int, float, double, short, ...
using Vector = std::vector<T>;

template <typename T>
using Matrix = std::vector<std::vector<T>>;

template <typename T>
class GaussianNB : public Classifier<T> {
    // fit(const Matrix<T>&, const Labels&)  converts to double internally,
    // so means and variances stay double; predict(const Vector<T>&) does the same.
};
```

With C++20 a concept (`std::is_arithmetic_v<T>` or `std::integral || std::floating_point`) would restrict `T` to numbers and give a clear compiler message for other types. Because the project must build with C++14, a `static_assert(std::is_arithmetic<T>::value, "...")` is the equivalent. The tests would then be repeated for each type.

## Shared helpers and conventions

The library has no separate hidden helper folder. The shared rules are the types and the conventions that every module follows.

### 1. Conventions agreed by the team

| Convention | Rule |
|---|---|
| Class numbers | 0 to K-1, in the order the labels first appear in the file |
| Sample layout | `X[i][j]` is sample i, feature j |
| Model layout | means and variances are `[class][feature]` |
| Confusion matrix | `cm[true][predicted]` |
| Random operations | always use a seed (default 42) |
| Probabilities | handled in log space |
| Errors | `std::invalid_argument` for bad input |

### 2. Shared code

| Helper | Where | Shared by |
|---|---|---|
| `Vector`, `Matrix`, `Labels`, `Dataset` | `include/group17-gnb/types.h` | every module |
| `Classifier` | `include/group17-gnb/classifier.h` | `GaussianNB` (and any future classifier) |
| `GaussianNB::logGaussianPdf` (static) | `src/gnb_inference.cpp` | `logPosteriors`, tests |
| `confusionMatrix` | `src/metrics.cpp` | every measure, `crossValidate`, `main` |
| `binaryScores` | `src/evaluation.cpp` | ROC AUC in `main` and tests |
| `trainTestSplit`, `kFoldSplit` | `src/dataset.cpp` | `main`, `crossValidate`, `repeatedHoldout`, tests |
| `test_utils.h` | `tests/` | all 24 test programs |
| `reference_*.h` | `tests/` | the tests that compare with scikit-learn |

## Building the library

### Windows (VS Code, PowerShell, MinGW)

**1. Check that CMake is installed**

```powershell
cmake --version
```

If it is not recognised, install CMake (choose "Add CMake to the system PATH"), then close and reopen VS Code so that the terminal picks up the new PATH.

**2. Build and test**

From the repository folder:

```powershell
mkdir build
cd build
cmake ..
cmake --build .
ctest --output-on-failure
```

Expected last lines: `100% tests passed, 0 tests failed out of 24`.

**3. If CMake is not available (one test by hand)**

```powershell
g++ -std=c++14 -Wall -Wextra -Iinclude -Itests --% -DDATA_DIR=\"examples/data\" tests/test_gnb.cpp src/dataset.cpp src/gnb_training.cpp src/gnb_inference.cpp src/gnb_save.cpp src/gnb_load.cpp src/metrics.cpp -o test_gnb
.\test_gnb
```

(`--%` stops PowerShell from changing the quotes in `-DDATA_DIR`.)

### macOS / Linux

```bash
sudo apt install build-essential cmake      # Linux (Debian/Ubuntu); on macOS: xcode-select --install and brew install cmake
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

### Choosing the C++ standard

```bash
cmake -S . -B build -DCMAKE_CXX_STANDARD=14
```

The default is C++17. GitHub Actions builds and tests both 14 and 17 on every push and pull request (`.github/workflows/build.yml`).

### What the CMake file does

`CMakeLists.txt` (Member 7) builds all files of `src/` into the library `gnb`, the program `gnb_main`, the benchmark `gnb_benchmark`, and one executable per `tests/test_*.cpp`. Each test is registered with `add_test`, so `ctest` runs all 24. New `.cpp` files are picked up automatically (run `cmake ..` again after adding one). The variable `DATA_DIR` tells the tests and the benchmark where `examples/data` is.

## Use the Library in Your Own Program

- **Headers:** `include/group17-gnb/`; include what you need, for example `#include "group17-gnb/gaussian_nb.h"`, `dataset.h`, `metrics.h`, `evaluation.h`.
- **Link** the library `gnb` (`target_link_libraries(my_program gnb)`), or compile with the files of `src/`.
- **Errors:** `std::invalid_argument` (bad data, wrong sizes, NaN, unfitted model, damaged model file). Wrap calls in `try`/`catch`.

**A small example**

```cpp
/**
 * @file my_program.cpp
 * @brief Train a Gaussian Naive Bayes model on Iris and classify one new flower.
 */

#include <iostream>
#include <utility>
#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"

int main()
{
    try {
        // 1. Load the data (last column = class)
        Dataset data = loadCSV("examples/data/iris.csv");

        // 2. Stratified 80/20 split, seed 42
        std::pair<Dataset, Dataset> parts = trainTestSplit(data, 0.2, 42);
        const Dataset& train = parts.first;
        const Dataset& test  = parts.second;

        // 3. Train (same smoothing rule as scikit-learn)
        GaussianNB model(1e-9, true);
        model.fit(train.X, train.y);

        // 4. Evaluate on data the model has not seen
        Labels predicted = model.predict(test.X);
        std::cout << "accuracy = " << accuracy(test.y, predicted) << "\n";

        // 5. Classify one new flower
        Vector flower = {5.9, 3.0, 5.1, 1.8};
        int label = model.predict(flower);
        Vector p = model.predictProba(flower);
        std::cout << "predicted: " << data.classNames[label]
                  << " (probability " << p[label] << ")\n";

        // 6. Save the trained model
        model.save("model.txt");
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```

To tell your compiler where to find the library:

### With g++

**macOS / Linux (or Git Bash)**

```bash
g++ -std=c++14 -Iinclude my_program.cpp src/dataset.cpp src/gnb_training.cpp src/gnb_inference.cpp src/gnb_save.cpp src/gnb_load.cpp src/metrics.cpp -o my_program
./my_program
```

**Windows PowerShell**

```powershell
g++ -std=c++14 -Iinclude my_program.cpp src/dataset.cpp src/gnb_training.cpp src/gnb_inference.cpp src/gnb_save.cpp src/gnb_load.cpp src/metrics.cpp -o my_program.exe
.\my_program.exe
```

(Add `src/evaluation.cpp` if you use `crossValidate` or `repeatedHoldout`.)

### With CMake

```cmake
add_subdirectory(group17-gnb-classifier)
add_executable(my_program my_program.cpp)
target_include_directories(my_program PRIVATE group17-gnb-classifier/include)
target_link_libraries(my_program gnb)
```

## Run the Tests and Documentation

Every `tests/test_*.cpp` is its own program and prints PASS or FAIL for each check; the program returns 1 if any check fails. `ctest` runs all of them.

### The 24 test programs

| Test | What it checks | Owner |
|---|---|---|
| `test_dataset`, `test_datasets_final` | Loading Iris, Wine, Breast Cancer: sizes, class counts, label order | Member 1 |
| `test_split`, `test_kfold` | Stratified split, k-fold, loader edge cases | Member 1 |
| `test_summary` | Statistics against numpy, summary text, CSV round trip | Member 1 |
| `test_training`, `test_training_edge` | Priors, means, variances, smoothing, bad input | Member 2 |
| `test_synthetic` | Recovery of known means, variances and priors from generated data | Member 2 |
| `test_save` | File content and error cases | Member 2 |
| `test_inference`, `test_proba` | Log density, predictions, softmax probabilities | Member 3 |
| `test_extreme` | Large and small numbers, 1,000 features, ties | Member 3 |
| `test_load` | Reading a model, nine kinds of damaged files | Member 3 |
| `test_metrics`, `test_metrics_prf`, `test_metrics_week3`, `test_metrics_week4` | Confusion matrix, precision, recall, F1, averages, balanced accuracy, kappa | Member 4 |
| `test_auc` | ROC AUC (values from scikit-learn), full report text | Member 4 |
| `test_gnb`, `test_wine` | Whole model against scikit-learn on Iris and Wine | Member 5 |
| `test_cancer` | Whole model against scikit-learn on Breast Cancer | Member 6 |
| `test_modelio` | Save then load gives an identical model | Member 5 |
| `test_evaluation` | Cross-validation and repeated hold-out | Member 7 |
| `test_oop` | Class hierarchy: base pointer, virtual calls, overloads | Member 7 |

### Test strategy

1. **Unit tests** for each function, with answers that can be checked by hand.
2. **Reference tests:** whole-model results compared with scikit-learn.
3. **Robustness tests:** bad input must give a clear error and never a wrong answer; extreme numbers must stay finite and valid.
4. **Round-trip tests:** a saved and reloaded model must be identical.
5. **Statistical test:** data created from Gaussians with known mean and variance; training must recover them.
6. **Automatic checks:** every pull request is built and tested with C++14 and C++17.

### How to run the tests individually

From the `build` folder in PowerShell:

```powershell
.\test_gnb.exe
.\test_oop.exe
```

or with CMake: `ctest -R test_gnb --output-on-failure`.

### Running all tests at once

```powershell
cd build
ctest --output-on-failure
```

Expected: `100% tests passed, 0 tests failed out of 24`.

### Test documentation

- Weekly test progress is in the weekly reports: [Week 1](week-01/week-01.md), [Week 2](week-02/week-02.md), [Week 3](week-03/week-03.md), [Week 4](week-04/week-04.md), [Week 5](week-05/week-05.md).
- The scikit-learn comparison table is [comparison_table.md](week-05/comparison_table.md).
- How the reference numbers were produced: [generate_reference.py](../tests/generate_reference.py) and [compare_with_sklearn.py](../tests/compare_with_sklearn.py).

## Results and Comparison with scikit-learn

### 1. Datasets

| Dataset | Samples | Features | Classes | Class sizes |
|---|---|---|---|---|
| Iris (Fisher, 1936) | 150 | 4 | 3 | 50 / 50 / 50 |
| Wine (UCI) | 178 | 13 | 3 | 59 / 71 / 48 |
| Breast Cancer Wisconsin, diagnostic | 569 | 30 | 2 | 212 malignant / 357 benign |

### 2. Agreement with scikit-learn (trained and tested on all rows)

| Dataset | Accuracy | Balanced accuracy | Kappa | Macro F1 | ROC AUC |
|---|---|---|---|---|---|
| Iris (ours = scikit-learn) | 0.9600 | 0.9600 | 0.9400 | 0.9600 | n/a |
| Wine (ours = scikit-learn) | 0.9888 | 0.9897 | 0.9829 | 0.9890 | n/a |
| Breast Cancer (ours = scikit-learn) | 0.9420 | 0.9317 | 0.8744 | 0.9372 | 0.9890 |

The largest difference over all numbers is 4.4 x 10^-16, which is rounding error of the computer. Confusion matrices are identical:

| Dataset | Confusion matrix (rows = true class) |
|---|---|
| Iris | [[50, 0, 0], [0, 47, 3], [0, 3, 47]] |
| Wine | [[58, 1, 0], [0, 70, 1], [0, 0, 48]] |
| Breast Cancer | [[189, 23], [10, 347]] |

### 3. Accuracy on unseen data (mean +/- standard deviation)

| Dataset | 5-fold CV | 10-fold CV | 10 random 80/20 splits | scikit-learn 5-fold (its own folds) |
|---|---|---|---|---|
| Iris | 0.9533 +/- 0.0380 | 0.9533 +/- 0.0450 | 0.9500 +/- 0.0324 | 0.9467 +/- 0.0447 |
| Wine | 0.9663 +/- 0.0307 | 0.9660 +/- 0.0481 | 0.9722 +/- 0.0227 | 0.9719 +/- 0.0282 |
| Breast Cancer | 0.9421 +/- 0.0274 | 0.9403 +/- 0.0322 | 0.9504 +/- 0.0168 | 0.9385 +/- 0.0262 |

Our folds and scikit-learn's folds are different, so the last column agrees only roughly, as expected.

### 4. Speed (median of five runs, 2 cores at 2.8 GHz, datasets copied to larger sizes)

| Rows | Features | Training (ms) | Predict all (ms) | Per sample (us) |
|---|---|---|---|---|
| 569 (Breast Cancer) | 30 | 0.07 | 0.26 | 0.45 |
| 56,900 | 30 | 22.5 | 23.6 | 0.42 |
| 569,000 | 30 | 567 | 234 | 0.41 |
| 178,000 (Wine x 1000) | 13 | 29.6 | 52.9 | 0.30 |
| 150,000 (Iris x 1000) | 4 | 5.6 | 19.3 | 0.13 |

The time per sample stays constant while the data grows a thousandfold: cost is proportional to rows x features, O(n x d). Run it yourself with `gnb_benchmark`.

### 5. Note on different computers

The same seed gives a different random split on different standard libraries (`std::shuffle` is not specified to the last detail). For example the Iris single split gave accuracy 1.0000 on Windows (MinGW) and 0.9667 on Linux, while the 5-fold mean (0.9533) was the same. The numbers in the tables above come from a Linux run, so a Windows run may differ in the standard deviation or in a single-split result.

## Examples

For a live demonstration, run these from the `build` folder (Windows: `.\gnb_main.exe`, with the data path `..\examples\data\`):

**1. Predict one new flower**

```powershell
.\gnb_main.exe ..\examples\data\iris.csv --sample 5.9,3.0,5.1,1.8
```

Prints `Predicted class` (virginica) and the probability of each class (about 0.944 virginica and 0.056 versicolor). Try `5.1,3.5,1.4,0.2` for a clear setosa.

**2. True class against predicted class**

```powershell
.\gnb_main.exe ..\examples\data\iris.csv --predict
```

Ten lines: `sample i:  true = X   predicted = Y   confidence = p   correct|WRONG`.

**3. Accuracy on unseen data (k-fold cross-validation)**

```powershell
.\gnb_main.exe ..\examples\data\breast_cancer.csv --cv 5
```

Five rounds, each tested on data not used for training; prints mean, standard deviation and the summed confusion matrix.

**4. Run every test**

```powershell
ctest --output-on-failure
```

**More commands**

| Goal | Command |
|---|---|
| Describe the data | `gnb_main iris.csv --summary` |
| One split with full report | `gnb_main wine.csv 0.2 42 --smooth --full` |
| Ten random splits | `gnb_main iris.csv --runs 10 0.2` |
| Save and reload a model | `gnb_main iris.csv 0.2 42 --save model.txt` then `gnb_main iris.csv --load model.txt` |
| Timing | `gnb_benchmark` |

Demonstration material: [demo-script.md](week-05/demo-script.md), [presentation-outline.md](week-05/presentation-outline.md), [qa-prep.md](week-05/qa-prep.md).

## Limitations

- **Templates:** all numeric types are `double`; generalising to `int`, `float` and `short` with templates is not implemented (see [Templates](<General_report.md#templates>)).
- **Independence assumption:** features that are strongly correlated (for example radius, perimeter and area in Breast Cancer) violate it, which lowers accuracy there.
- **Gaussian assumption:** wrong for features that are not bell-shaped, such as counts or skewed values.
- **Probabilities are overconfident:** Naive Bayes tends to give values near 0 or 1 even when accuracy is only good; no calibration step is included.
- **Numeric features only:** no categorical features, no missing-value imputation, no feature selection.
- **Unseen classes:** a class that does not occur in the training data can never be predicted.
- **Splits differ between compilers:** the same seed gives different random splits on different standard libraries.
- **CSV format:** last column must be the class label; rows with missing or non-numeric values are skipped, not repaired.
- **Speed figures** were measured on one 2-core machine; compare sizes with each other, not as absolute values.

## Debug report (Had help from AI)

| ID | Where | What was wrong | Fix we made |
| ----- | ----- | ----- | ----- |
| **D1** | folder layout | Header files placed in the wrong folder (`types.h: No such file or directory`) | Moved into `include/group17-gnb/`; layout written in the README |
| **D2** | `CMakeLists.txt`, `dataset.h` | Merge conflicts when several members edited the same file | Rule: only the owner edits a file; conflicts resolved by keeping the owner's version; one member restarted on a clean branch from `main` |
| **D3** | `gnb_inference.cpp` | Numbers differed from scikit-learn in the last decimals | scikit-learn scales the smoothing by the largest variance; added the same option (`relativeSmoothing`) |
| **D4** | compiler | Old compiler (GCC 6) rejected newer syntax | Code limited to C++14 syntax and tested with both C++14 and C++17 |
| **D5** | `tests/`, `.github/workflows/build.yml` | A missing reference file and a wrong `DATA_DIR` made the first automatic build fail | The automatic check found both; fixed in small pull requests |
| **D6** | `metrics.h`, `metrics.cpp` | Pull requests failed to build because the merged `metrics.h` was old (missing `balancedAccuracy`, `cohenKappa`, `binaryRocAuc`, `printFullReport`) | Merged the full `metrics.h` and `metrics.cpp` first; merge order written down |
| **D7** | Git | Local changes blocked switching branches; one commit accidentally contained deletions | Backups, `git stash`, fresh branch from `main`, and the rule to `git add` files by name, never `git add .` |
| **D8** | `tests/test_*.cpp` | The editor showed a red line under `DATA_DIR` | Harmless: it is defined by CMake, not by the editor. A guard (`#ifndef DATA_DIR`) was added after the includes so the editor is satisfied; the build and all 24 tests were unaffected |
| **D9** | Windows setup | `cmake` was not recognised in the terminal | Installed CMake with "Add to PATH", then reopened VS Code so the terminal reloaded the PATH |
| **D10** | `examples/main.cpp` | Typing a flower without `--sample` was read as the test ratio and gave "must be between 0 and 1" | Added the `--sample` option and documented that the numbers must follow it |
| **D11** | `std::shuffle` | The same seed gave different splits on MinGW and Linux | Documented; comparisons use the 5-fold mean, which is the same on both |
| **D12** | learning | Members were new to Git and GitHub | Step-by-step guides every week, merge-order guide, and peer help |

## Additional Documentation & Links

* **Project README:** [README.md](../README.md)
* **Final project report (detailed):** [final-report.md](week-05/final-report.md)
* **Comparison with scikit-learn:** [comparison_table.md](week-05/comparison_table.md)
* **Weekly reports:** [Week 1](week-01/week-01.md), [Week 2](week-02/week-02.md), [Week 3](week-03/week-03.md), [Week 4](week-04/week-04.md), [Week 5](week-05/week-05.md)
* **Presentation material:** [presentation-outline.md](week-05/presentation-outline.md), [demo-script.md](week-05/demo-script.md), [qa-prep.md](week-05/qa-prep.md)
* **Build automation:** [build.yml](../.github/workflows/build.yml)
* **Reference-number scripts:** [generate_reference.py](../tests/generate_reference.py), [compare_with_sklearn.py](../tests/compare_with_sklearn.py)

## AI clause for entire project

We used the AI assistant Claude (Anthropic) during the project. It helped with drafting code and tests, writing weekly guides and reports, explaining Git and build errors, and preparing the presentation. Every file was built, run and tested by members; correctness was checked by the 24 test programs and by the comparison with scikit-learn. Members reviewed the code and can explain what their module does. Design decisions, merging and the demonstration are the team's own. Each member's own use of AI is recorded in their individual weekly report in `reports/week-0N/individual/`:

- [Week 1](week-01/week-01.md)
- [Week 2](week-02/week-02.md)
- [Week 3](week-03/week-03.md)
- [Week 4](week-04/week-04.md)
- [Final week](week-05/week-05.md)

(Each member should confirm which AI tools they personally used and edit this section if that differs.)

## References

1. C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006.
2. K. P. Murphy, *Machine Learning: A Probabilistic Perspective*, MIT Press, 2012.
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research*, 12, 2825-2830, 2011.
4. R. A. Fisher, "The use of multiple measurements in taxonomic problems", *Annals of Eugenics*, 7, 179-188, 1936.
5. M. Forina et al., Wine dataset, UCI Machine Learning Repository.
6. W. H. Wolberg, W. N. Street and O. L. Mangasarian, Breast Cancer Wisconsin (Diagnostic) dataset, UCI Machine Learning Repository.
7. scikit-learn documentation: [sklearn.naive_bayes.GaussianNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html), [sklearn.metrics](https://scikit-learn.org/stable/api/sklearn.metrics.html)

## References for the stateful design

* Scikit-learn API Reference, the Estimator API (`fit` and `predict` pattern): [scikit-learn.org](https://scikit-learn.org/stable/developers/develop.html)
* scikit-learn `GaussianNB` and its `var_smoothing` parameter: [GaussianNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html)
