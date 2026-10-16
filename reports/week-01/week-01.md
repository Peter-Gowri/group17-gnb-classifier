# Group 17 – Week 1 Progress Report
**Project:** Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Repository:** github.com/Peter-Gowri/group17-gnb-classifier

## 1. Problem statement
Build a Gaussian Naive Bayes (GNB) classifier in C++ without machine-learning libraries.
The program loads a dataset, trains on part of it, predicts the classes of unseen samples,
and evaluates itself with accuracy, a confusion matrix, and precision/recall/F1-score.
We validate our results against scikit-learn.

## 2. How Gaussian Naive Bayes works
For a new sample x, we compute a score for each class c and pick the class with the highest score:

    score(c) = log P(c) + sum over features j of log N(x_j | mean_cj, variance_cj)

- **Prior P(c):** the fraction of training samples that belong to class c.
- **Mean and variance:** for each class and each feature, computed from the training data.
- **Gaussian density N(x | mean, var):** how likely a value x is under a bell curve with that mean and variance.
- **"Naive":** we assume features are independent given the class, so their likelihoods multiply (their logs add).
- **Numerical stability:** many small probabilities multiplied together underflow to 0, so we add logs instead,
  and add a tiny epsilon to every variance to avoid division by zero.

## 3. Team responsibilities
| Member | Area | Files |
|---|---|---|
| 1. Amujo Martha Erute | Data loading & preprocessing | `src/dataset.cpp`, `include/group17-gnb/dataset.h` |
| 2. Olanya Steven | Training (priors, means, variances) | `src/gnb_training.cpp`, `test/test_trainin.cpp` |
| 3. Naturinda Mackline | Inference (Gaussian density, prediction) | `src/gnb_inference.cpp` |
| 4. Kiyingi David Mark | Evaluation metrics | `src/metrics.cpp`, `include/group17-gnb/metrics.h` |
| 5 Lyndon Bwambale| Testing & scikit-learn reference values | `tests/test_utils.h`|
| 6. Mbahimba maria| Report & documentation | `reports/` |
| 7. Peter Gowri Stephen  | Integration, CMake, code review | `CMakeLists.txt`, `examples/main.cpp`, `types.h`, `gaussian_nb.h` |

## 4. Week 1 completed
- Repository folder structure created (`include`, `src`, `tests`, `examples`, `reports`).
- Shared types (`Dataset`, `Matrix`, `Labels`) and the `GaussianNB` class interface agreed.
- CSV loader working on the Iris dataset (150 samples, 4 features, 3 classes).
- Priors, means and variances computed and matching scikit-learn.
- Log Gaussian density function implemented and tested against known values.
- Confusion matrix and accuracy implemented and tested.
- Test framework set up; tests run with `ctest`.

## 5. Plan for the next weeks
| Week | Goal |
|---|---|
| 2 | Train/test split, `fit()`, handle edge cases in loading |
| 3 | `logPosteriors()` and `predict()`; first end-to-end run on Iris |
| 4 | Precision, recall, F1-score; report printing; more unit tests |
| 5 | Full comparison with scikit-learn; second dataset; zero-variance handling |
| 6 | Final report, code cleanup, presentation |

## 6. Challenges / notes
1. *Coordination of the work:* Seven members with different skill levels
   and schedules made it hard to split tasks evenly and keep everyone
   in sync. Harder tasks were assigned to pairs rather than individuals.
2. *No shared repository at the start:* The group had to set up Git/GitHub
   and agree on the folder structure (include/, src/, tests/) before
   anyone could contribute code.
3. *Choosing the dataset:* The group debated several options and settled
   on the Iris dataset to keep the scope manageable.
