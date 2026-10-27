# Member 7 – Final Individual Report (Week 5)

**Name:** PETER GOWRI STEPHEN

**Registration number:** 25/U/0857

**Project:** Gaussian Naive Bayes Classifier from Scratch in C++ (Group 17)

**Role:** Integration, build system, evaluation, automatic checks

## 1. Work done
- Added `binaryScores` (log-odds of class 1 against class 0) to `evaluation.h/.cpp`.
- Extended `examples/main.cpp` with `--metrics` and `--full`, and balanced accuracy, kappa and AUC in single-split mode.
- Wrote `examples/benchmark.cpp` and the CMake target; measured speed on all datasets enlarged up to 1000 times.
- Kept CMake and the GitHub Actions workflow working with C++14 and C++17; final check of the whole repository from a clean clone.

## 2. Files
- `include/group17-gnb/evaluation.h`
- `src/evaluation.cpp`
- `examples/main.cpp`
- `examples/benchmark.cpp`
- `CMakeLists.txt`

## 3. Result
24 of 24 tests pass with both standards and no warnings; training and prediction time grow linearly with the data.

## 4. Testing
My files were built with C++14 and C++17 without warnings; the full project passes 24 of 24 tests (`ctest`).

## 5. Problems and solutions
Some Git problems occurred (wrong folder for files, merge conflicts, a missing reference file in the first automatic build). They were solved by working on a separate branch, adding files by name, and using the automatic check.

## 6. What I learned
Integrating seven people's work, and recovering from Git problems without losing files.

## 7. Contribution to the whole project
My work is one of the seven modules of the final program and is covered in the final report.

