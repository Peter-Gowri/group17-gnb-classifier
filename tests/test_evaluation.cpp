// test_evaluation.cpp -- MEMBER 7 (Week 3): cross-validation and repeated holdout
#include "group17-gnb/dataset.h"
#include "group17-gnb/evaluation.h"
#include "test_utils.h"

static int sumCm(const ConfusionMatrix& cm) {
    int n = 0;
    for (size_t a = 0; a < cm.size(); ++a)
        for (size_t b = 0; b < cm[a].size(); ++b) n += cm[a][b];
    return n;
}

int main() {
    Dataset iris = loadCSV(DATA_DIR "/iris.csv");
    Dataset wine = loadCSV(DATA_DIR "/wine.csv");

    // ---- 5-fold cross-validation on Iris ----
    EvalResult cv = crossValidate(iris, 5, 42);
    CHECK(cv.accuracies.size() == 5 && cv.macroF1s.size() == 5);
    CHECK(sumCm(cv.totalCm) == 150);  // every flower was tested exactly once
    for (int c = 0; c < 3; ++c) {
        int row = 0;
        for (int p = 0; p < 3; ++p) row += cv.totalCm[c][p];
        CHECK(row == 50);
    }
    CHECK(cv.accuracy.mean >= 0.90);  // scikit-learn gets about 0.947 with its own folds
    CHECK(cv.accuracy.stddev >= 0.0 && cv.accuracy.stddev < 0.1);

    // ---- same seed, same numbers ----
    EvalResult cv2 = crossValidate(iris, 5, 42);
    CHECK(cv2.accuracies == cv.accuracies);

    // ---- wine ----
    EvalResult cvw = crossValidate(wine, 5, 42);
    CHECK(sumCm(cvw.totalCm) == 178);
    CHECK(cvw.accuracy.mean >= 0.90);

    // ---- repeated holdout ----
    EvalResult rh = repeatedHoldout(iris, 10, 0.2, 1);
    CHECK(rh.accuracies.size() == 10);
    CHECK(sumCm(rh.totalCm) == 300);  // 10 runs x 30 test samples
    for (size_t i = 0; i < rh.accuracies.size(); ++i) CHECK(rh.accuracies[i] >= 0.8 && rh.accuracies[i] <= 1.0);
    CHECK(rh.accuracy.stddev > 0.0);  // different seeds give different splits, so the results vary

    // ---- bad arguments ----
    bool threw = false;
    try { crossValidate(iris, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { repeatedHoldout(iris, 0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    return finishTests("test_evaluation");
}
