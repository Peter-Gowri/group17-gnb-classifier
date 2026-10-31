# Demo Script (about 4 minutes)

Run before the presentation: build once and keep a terminal open in the `build` folder. Have the commands in a text file so they can be pasted.

## 0. Preparation (before the audience arrives)
    git clone https://github.com/Peter-Gowri/group17-gnb-classifier
    cd group17-gnb-classifier
    mkdir build
    cd build
    cmake ..
    cmake --build .

## 1. Show that everything is tested (30 s)
    ctest --output-on-failure
Say: "24 test programs, all pass. They also run automatically on every pull request with two C++ versions."
Expected last lines: `100% tests passed, 0 tests failed out of 24`.

## 2. Look at a dataset (20 s)
    ./gnb_main ../examples/data/iris.csv --summary
Say: "150 flowers, 4 measurements, 3 species, 50 each."

## 3. Train and test one split (40 s)
    ./gnb_main ../examples/data/iris.csv
Say: "80 percent for training, 20 percent for testing, never mixed. Accuracy about 0.97, with the confusion matrix showing the one mistake."

## 4. Honest quality: cross-validation (30 s)
    ./gnb_main ../examples/data/breast_cancer.csv --cv 5 --smooth
Say: "Every row is tested once on a model that never saw it. About 94 percent."

## 5. Full report (30 s)
    ./gnb_main ../examples/data/breast_cancer.csv --smooth --full
Say: "Accuracy, balanced accuracy, kappa, precision, recall, F1, per class."

## 6. Save and load a model (40 s)
    ./gnb_main ../examples/data/wine.csv --save wine.model
    ./gnb_main ../examples/data/wine.csv --load wine.model
Say: "The model is a readable text file. The loaded model gives the same results."

## 7. Comparison with scikit-learn (40 s)
    python ../tests/compare_with_sklearn.py ./gnb_main
Say: "Same numbers as scikit-learn, difference at most 4e-16."

## 8. Speed (30 s, optional)
    ./gnb_benchmark
Say: "Time grows in step with the data; half a million rows in about half a second."

## If something fails
- Program not found: you are not in the `build` folder; on Windows the programs may be in `build/Release` or end in `.exe`.
- Python script fails: scikit-learn is missing (`pip install scikit-learn`); show `reports/week-05/comparison_table.md` instead.
- Any other problem: show the saved output in `comparison_table.md` and the final report tables, and continue.
