// test_wine.cpp -- MEMBER 5 (Week 3): second dataset, compared with scikit-learn
// Reference numbers live in reference_wine.h, produced by tests/generate_reference.py.
#include "group17-gnb/dataset.h"
#include "group17-gnb/evaluation.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"
#include "reference_wine.h"
#include "test_utils.h"

int main() {
    Dataset d = loadCSV(DATA_DIR "/wine.csv");
    CHECK((int)d.X.size() == refwine::numSamples);
    CHECK((int)d.X[0].size() == refwine::numFeatures);

    GaussianNB model(1e-9, true);  // scikit-learn default smoothing
    model.fit(d.X, d.y);
    CHECK_NEAR(model.effectiveEpsilon(), refwine::effectiveEpsilon, 1e-9);

    // ---- what the model learned ----
    for (int c = 0; c < 3; ++c) {
        CHECK_NEAR(model.priors()[c], refwine::priors[c], 1e-12);
        for (int j = 0; j < 13; ++j) {
            CHECK_NEAR(model.means()[c][j], refwine::means[c][j], 1e-8);
            CHECK_NEAR(model.variances()[c][j], refwine::variances[c][j], 1e-7);
        }
    }

    // ---- what it predicts ----
    Labels pred = model.predict(d.X);
    CHECK_NEAR(accuracy(d.y, pred), refwine::accuracy, 1e-12);
    ConfusionMatrix cm = confusionMatrix(d.y, pred, 3);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) CHECK(cm[r][c] == refwine::confusion[r][c]);

    // ---- scores and probabilities of three samples, one from each class ----
    for (int i = 0; i < 3; ++i) {
        Vector s = model.logPosteriors(d.X[refwine::probaRows[i]]);
        Vector p = model.predictProba(d.X[refwine::probaRows[i]]);
        for (int c = 0; c < 3; ++c) {
            CHECK_NEAR(s[c], refwine::jointLogLikelihood[i][c], 1e-6);
            CHECK_NEAR(p[c], refwine::proba[i][c], 1e-9);
        }
    }

    // ---- unseen data: several random splits and k-fold must all score well ----
    EvalResult holdout = repeatedHoldout(d, 5, 0.2, 1, 1e-9, true);
    CHECK(holdout.accuracy.mean >= 0.93);
    for (size_t i = 0; i < holdout.accuracies.size(); ++i) CHECK(holdout.accuracies[i] >= 0.85);
    EvalResult cv = crossValidate(d, 5, 42, 1e-9, true);
    CHECK(cv.accuracy.mean >= 0.93);  // scikit-learn 5-fold gives about 0.972 on its own folds
    return finishTests("test_wine");
}
