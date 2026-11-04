// test_cancer.cpp -- MEMBER 5 (Week 5): third dataset (two classes), compared with scikit-learn
// Reference numbers live in reference_cancer.h, produced by tests/generate_reference.py.
#include "group17-gnb/dataset.h"
#include "group17-gnb/evaluation.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"
#include "reference_cancer.h"
#include "test_utils.h"

int main() {
    Dataset d = loadCSV(DATA_DIR "/breast_cancer.csv");
    CHECK((int)d.X.size() == refcancer::numSamples);
    CHECK((int)d.X[0].size() == refcancer::numFeatures);

    GaussianNB model(1e-9, true);  // scikit-learn default smoothing
    model.fit(d.X, d.y);
    CHECK_NEAR(model.effectiveEpsilon(), refcancer::effectiveEpsilon, 1e-9);

    // ---- what the model learned ----
    for (int c = 0; c < 2; ++c) {
        CHECK_NEAR(model.priors()[c], refcancer::priors[c], 1e-12);
        for (int j = 0; j < 30; ++j) {
            CHECK_NEAR(model.means()[c][j], refcancer::means[c][j], 1e-8);
            CHECK_NEAR(model.variances()[c][j], refcancer::variances[c][j], 1e-6);
        }
    }

    // ---- what it predicts, and every measure of quality ----
    Labels pred = model.predict(d.X);
    CHECK_NEAR(accuracy(d.y, pred), refcancer::accuracy, 1e-12);
    ConfusionMatrix cm = confusionMatrix(d.y, pred, 2);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) CHECK(cm[r][c] == refcancer::confusion[r][c]);
    CHECK_NEAR(balancedAccuracy(cm), refcancer::balancedAccuracy, 1e-12);
    CHECK_NEAR(cohenKappa(cm), refcancer::kappa, 1e-12);
    CHECK_NEAR(macroAverage(perClassMetrics(cm)).f1, refcancer::macroF1, 1e-12);
    CHECK_NEAR(binaryRocAuc(d.y, binaryScores(model, d.X)), refcancer::auc, 1e-9);

    // ---- probabilities of three samples ----
    for (int i = 0; i < 3; ++i) {
        Vector p = model.predictProba(d.X[refcancer::probaRows[i]]);
        for (int c = 0; c < 2; ++c) CHECK_NEAR(p[c], refcancer::proba[i][c], 1e-9);
    }

    // ---- unseen data ----
    EvalResult cv = crossValidate(d, 5, 42, 1e-9, true);
    CHECK(cv.accuracy.mean >= 0.88);
    EvalResult holdout = repeatedHoldout(d, 5, 0.2, 1, 1e-9, true);
    CHECK(holdout.accuracy.mean >= 0.88);

    // binaryScores refuses a model that is not binary
    Dataset iris = loadCSV(DATA_DIR "/iris.csv");
    GaussianNB three;
    three.fit(iris.X, iris.y);
    bool threw = false;
    try { binaryScores(three, iris.X); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    return finishTests("test_cancer");
}
