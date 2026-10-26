// test_gnb.cpp -- MEMBER 5 (Week 2): whole-model test against scikit-learn
// Reference numbers come from:  GaussianNB().fit(iris.data, iris.target)  in scikit-learn.
// scikit-learn adds var_smoothing * max(variance) = 3.0955026666666677e-09 to every variance.
// GaussianNB(1e-9, true) does exactly the same, so we compare like with like.
#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"
#include "test_utils.h"

int main() {
    Dataset d = loadCSV(DATA_DIR "/iris.csv");

    GaussianNB model(1e-9, true);
    model.fit(d.X, d.y);
    CHECK(model.isFitted() && model.numClasses() == 3 && model.numFeatures() == 4);
    CHECK_NEAR(model.effectiveEpsilon(), 3.0955026666666677e-09, 1e-15);

    // 1. log posteriors of the first 3 samples (scikit-learn _joint_log_likelihood)
    const double ref[3][3] = {{1.0626579418450113, -40.077976575228256, -56.84265356112999},
                              {0.42077237530916567, -38.307885710197624, -56.290205653301726},
                              {0.16932744659122023, -41.20670681767326, -58.84761962759697}};
    for (int i = 0; i < 3; ++i) {
        Vector s = model.logPosteriors(d.X[i]);
        for (int c = 0; c < 3; ++c) CHECK_NEAR(s[c], ref[i][c], 1e-6);
    }

    // 2. predictions on all 150 rows match scikit-learn: accuracy 0.96, confusion matrix below
    Labels pred = model.predict(d.X);
    CHECK_NEAR(accuracy(d.y, pred), 0.96, 1e-12);
    ConfusionMatrix cm = confusionMatrix(d.y, pred, 3);
    const int refCm[3][3] = {{50, 0, 0}, {0, 47, 3}, {0, 3, 47}};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) CHECK(cm[r][c] == refCm[r][c]);

    // 3. train/test split pipeline: model must generalise
    std::pair<Dataset, Dataset> s = trainTestSplit(d, 0.2, 42);
    GaussianNB m2;
    m2.fit(s.first.X, s.first.y);
    CHECK(accuracy(s.second.y, m2.predict(s.second.X)) >= 0.9);

    // 4. error handling
    GaussianNB unfitted;
    bool threw = false;
    try { unfitted.predict(d.X[0]); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { model.predict(Vector(3, 1.0)); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { GaussianNB g; g.fit(Matrix(), Labels()); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { GaussianNB g; g.fit(d.X, Labels(3, 0)); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // 5. a constant feature (variance 0) must not produce NaN or inf scores
    Matrix X = {{1.0, 5.0}, {1.2, 5.0}, {9.0, 5.0}, {9.1, 5.0}};
    Labels y = {0, 0, 1, 1};
    GaussianNB g;
    g.fit(X, y);
    Vector sc = g.logPosteriors(Vector{1.1, 5.0});
    CHECK(sc[0] == sc[0] && sc[1] == sc[1]);  // not NaN
    CHECK(g.predict(Vector{1.1, 5.0}) == 0 && g.predict(Vector{9.0, 5.0}) == 1);
    return finishTests("test_gnb");
}
