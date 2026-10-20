# Group 17 – Week 3 Progress Report
**Project:** Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

## 1. Goals for Week 3
Make evaluation more reliable and the loader more robust: stratified k-fold cross-validation,
a second dataset (Wine), and stronger handling of messy CSV input.

## 2. What was completed
| Member | Work | Files |
|---|---|---|
| Olanya Steven | Stratified k-fold split `kFoldSplit()` with fixed seed; Wine dataset (178 rows, 13 features, 3 classes); loader hardening (BOM, ragged rows, `nan`/`inf`); tests for all three | `dataset.h/.cpp`, `tests/test_kfold.cpp`, `data/wine.csv` |

## 3. How k-fold splitting works
Row numbers are grouped by class and each class is shuffled with a seeded generator. The rows are then dealt
out to the `k` folds like cards, and the fold counter carries over from one class to the next. This keeps every
class, and the whole data set, evenly spread: fold sizes differ by at most 1. For fold `f`, the rows dealt to `f`
are the test set and all other rows are the training set. Every row is in exactly one test set, and the same seed
always gives the same folds. `kFoldSplit` throws `std::invalid_argument` if `k < 2` or `k` is larger than the
number of samples (`k` equal to the number of samples, i.e. leave-one-out, is allowed).

## 4. Results
- `tests/test_kfold.cpp` checks:
  - Iris 5-fold: each fold has 120 train and 30 test rows, with 10 test rows per class.
  - Coverage: on 100 uniquely numbered rows, no row is in two test sets, train and test never share a row, and the test sets together cover all rows.
  - Same seed gives the same folds; a different seed gives different folds.
  - Bad `k` (1 and 151 on Iris) throws; `k = 150` is accepted.
- Wine loads as 178 rows and 13 features, with class counts 59 / 71 / 48.
- The loader now ignores a UTF-8 BOM and skips rows with a different number of columns, empty or non-numeric
  values, and `nan` / `inf` text.

## 5. Challenges (fill in as a team)
- 

## 6. Plan for Week 4
Connect `kFoldSplit` to the classifier and report mean accuracy across folds on Iris and Wine,
compare against scikit-learn, and compare k-fold results with the single 80/20 split.
