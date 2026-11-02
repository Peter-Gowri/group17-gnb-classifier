# Member 2 – Final Individual Report (Week 5)

**Name:** Amujo Martha Erute



**Project:** Gaussian Naive Bayes Classifier from Scratch in C++ (Group 17)

**Role:** Training and saving the model

## 1. Work done
- Wrote `tests/test_synthetic.cpp`: 6,000 and 14,000 samples drawn from known Gaussians; training recovers priors 0.3 and 0.7 exactly, means within 0.1, variances within 6%, and the classifier is above 95% accurate.

## 2. Files
- `tests/test_synthetic.cpp`

## 3. Result
This is the first test that checks training against the truth rather than against another program.

## 4. Testing
My files were built with C++14 and C++17 without warnings; the full project passes 24 of 24 tests (`ctest`).

## 5. Problems and solutions
Some Git problems occurred (wrong folder for files, merge conflicts, a missing reference file in the first automatic build). They were solved by working on a separate branch, adding files by name, and using the automatic check.

## 6. What I learned
Explaining why random data needs tolerances, not exact equality.

## 7. Contribution to the whole project
My work is one of the seven modules of the final program and is covered in the final report.
