# Group 17 – Final Progress Report (Weeks 5 )

## Goal of the final stage
Finish the Gaussian Naive Bayes classifier, validate it on three datasets against scikit-learn, and prepare the final report, presentation and demonstration.

## Results
- Third dataset added: Breast Cancer (569 samples, 30 features, 2 classes).
- ROC AUC, full report printing, and score function for two-class problems added.
- Program options `--metrics` and `--full` added; benchmark program added.
- Automatic comparison with scikit-learn: all 15 compared numbers equal to within 4.4e-16.
- 24 test programs pass with C++14 and C++17, without warnings.
- Accuracy over 5-fold cross-validation: Iris 0.953, Wine 0.966, Breast Cancer 0.942.
- Speed: 569,000 rows × 30 features train in about 0.57 s.
- Final report, presentation outline, demo script and Q&A preparation written.

## Work by member
| Member | Work in this stage |
|---|---|
| 1 | Breast Cancer dataset and test of all three datasets |
| 2 | Synthetic-data test: recovery of known priors, means, variances |
| 3 | Extreme-value test: 1,000 features, large distances, ties |
| 4 | `binaryRocAuc`, `printFullReport`, AUC test |
| 5 | Cancer reference values and test, scikit-learn comparison script |
| 6 | Final report, presentation, demo script, Q&A, README |
| 7 | Score function, new program options, benchmark, CMake, final repository check |

## Problems and solutions
- Report files of some members were displaced after a pull; they are restored to `reports/week-NN` and members were told to add files by name only.
- Empty leftover files `gnb.hpp` and `gnb.cpp` removed.

## Remaining
Merge all pull requests in the order of the task guide, final clean-clone check, rehearse the presentation and demo.
