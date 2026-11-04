# group17-gnb-classifier
THIS IS THE MAIN REPO FOR THE OOP GROUP 17 PROJECT
# Group 17 – Gaussian Naive Bayes Classifier from Scratch in C++

A Gaussian Naive Bayes classifier written in C++ without any machine-learning library, and checked against scikit-learn.
It loads a CSV dataset, trains, predicts, evaluates (train/test split, k-fold cross-validation, repeated hold-out),
and can save and load a trained model.

## Folder structure
| Folder | Content |
|---|---|
| `include/group17-gnb/` | Header files: the shared types and the class declarations (`types.h`, `classifier.h`, `gaussian_nb.h`, `dataset.h`, `metrics.h`, `evaluation.h`) |
| `src/` | Implementations (`dataset.cpp`, `gnb_training.cpp`, `gnb_inference.cpp`, `gnb_save.cpp`, `gnb_load.cpp`, `metrics.cpp`, `evaluation.cpp`) |
| `examples/` | `main.cpp` (the program) and `data/` (`iris.csv`, `wine.csv`) |
| `tests/` | One test program per file (`test_*.cpp`), reference values from scikit-learn, and `generate_reference.py` |
| `reports/` | Weekly reports: `week-01/` ... `week-06/` |
| `.github/workflows/` | `build.yml`: GitHub builds and tests every pull request |

## Build and test
    mkdir build
    cd build
    cmake ..
    cmake --build .
    ctest --output-on-failure

On Windows with Visual Studio Code and MinGW, if `cmake` is not available, build one test by hand (from the repo folder):

    g++ -std=c++14 -Wall -Wextra -Iinclude -Itests --% -DDATA_DIR=\"examples/data\" tests/test_gnb.cpp src/dataset.cpp src/gnb_training.cpp src/gnb_inference.cpp src/gnb_save.cpp src/gnb_load.cpp src/metrics.cpp -o test_gnb
    .\test_gnb

To use the older compiler standard with CMake: `cmake .. -DCMAKE_CXX_STANDARD=14`.

## Run the program
    gnb_main [csv] [test_ratio] [seed]       one train/test split (default 0.2, seed 42)
    gnb_main [csv] --cv K [seed]             K-fold cross-validation
    gnb_main [csv] --runs N [test_ratio]     N random splits, mean and standard deviation
    gnb_main [csv] --summary                 describe the dataset
    gnb_main [csv] 0.2 42 --save model.txt   train and save the model
    gnb_main [csv] --load model.txt          test a saved model on every row of the csv
    add --smooth                             scikit-learn style variance smoothing

Examples:

    ./gnb_main ../examples/data/iris.csv
    ./gnb_main ../examples/data/wine.csv --cv 5 --smooth
    ./gnb_main ../examples/data/iris.csv --summary

CSV format: a header row, numbers in every column except the last, and the class label (text) in the last column.

## How it works (short)
For a sample x, every class c gets the score `log P(c) + sum over features of log N(x_j | mean_cj, variance_cj)`;
the class with the highest score is predicted. Priors, means and variances are computed from the training data;
a tiny epsilon is added to every variance so it is never 0. All work is done in log space to avoid underflow.
`predictProba` turns the scores into probabilities with a numerically safe softmax.

## Class design
`Classifier` is an abstract base class (pure virtual `fit`, `predict`, `predictProba`, `name`).
`GaussianNB` inherits from it, keeps its data private and exposes read-only getters.
See `reports/week-03/` for the class layout.

## Team and file ownership
| Member | Area | Main files |
|---|---|---|
| 1 | Data loading and summary | `dataset.h`, `dataset.cpp`, `data/*.csv` |
| 2 | Training and saving | `gnb_training.cpp`, `gnb_save.cpp` |
| 3 | Inference and loading | `gnb_inference.cpp`, `gnb_load.cpp` |
| 4 | Metrics | `metrics.h`, `metrics.cpp` |
| 5 | Testing and scikit-learn references | `tests/` |
| 6 | Reports and documentation | `reports/`, `README.md` |
| 7 | Integration, build, CI | `CMakeLists.txt`, `types.h`, `classifier.h`, `gaussian_nb.h`, `evaluation.*`, `examples/main.cpp`, `.github/` |

## Git workflow
1. `git checkout main` then `git pull origin main`
2. `git checkout -b memberN-weekW-topic`
3. Add only YOUR files by name (never `git add .`), `git commit -m "clear message"`, `git push origin <branch>`
4. Open a Pull Request on GitHub; wait for the green tick from the build check; a teammate reviews and merges.
5. Never edit a file that belongs to another member; ask them or the Member 7 to change the shared interface.

## Results (Gaussian Naive Bayes, variance smoothing like scikit-learn)
| Dataset | Test | Accuracy |
|---|---|---|
| Iris | 5-fold cross-validation | 0.9533 ± 0.0380 |
| Iris | 10 random splits | 0.9500 ± 0.0324 |
| Wine | 5-fold cross-validation | 0.9663 ± 0.0307 |
| Wine | 10 random splits | 0.9722 ± 0.0227 |

On the full data the model reproduces scikit-learn exactly (same priors, means, variances, predictions and confusion matrices).

## Final version (Week 5)

- Three datasets: Iris (150), Wine (178), Breast Cancer (569) in `examples/data/`.
- New program options: `--metrics` (one line of quality numbers) and `--full` (complete report with balanced accuracy, kappa, per-class table; ROC AUC for two classes).
- `gnb_benchmark`: measures training and prediction time on datasets enlarged up to 1000 times.
- `tests/compare_with_sklearn.py`: compares our program with scikit-learn (needs `pip install scikit-learn`); result in `reports/week-05/comparison_table.md`.
- 24 test programs; run them with `ctest --output-on-failure` in the build folder.
- Final report, presentation outline, demo script and Q&A preparation: `reports/week-05/`.
