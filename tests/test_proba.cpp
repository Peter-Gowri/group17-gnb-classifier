// test_proba.cpp -- MEMBER 3 (Week 3): predictProba and numerical safety
// Reference rows come from scikit-learn:  GaussianNB().fit(iris).predict_proba(iris[[0, 70, 77, 133]])
#include <cmath>
#include <limits>

#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "test_utils.h"

int main() {
    Dataset iris = loadCSV(DATA_DIR "/iris.csv");
    GaussianNB model(1e-9, true);  // same smoothing as scikit-learn
    model.fit(iris.X, iris.y);

    // ---- match scikit-learn on four samples (two of them are uncertain cases) ----
    const int rows[4] = {0, 70, 77, 133};
    const double ref[4][3] = {{1.0, 1.35784265450975e-18, 7.11283511630315e-26},
                              {2.59153802825017e-130, 0.154494084943883, 0.845505915056117},
                              {1.16988122222792e-138, 0.0752691315885141, 0.924730868411486},
                              {2.68382582628632e-131, 0.712645144215529, 0.287354855784471}};
    const int refPred[4] = {0, 2, 2, 1};
    for (int i = 0; i < 4; ++i) {
        Vector p = model.predictProba(iris.X[rows[i]]);
        for (int c = 0; c < 3; ++c) CHECK_NEAR(p[c], ref[i][c], 1e-9);
        CHECK(model.predict(iris.X[rows[i]]) == refPred[i]);
    }

    // ---- for all 150 rows: probabilities are in [0,1], add up to 1, and the biggest one is the prediction ----
    Matrix all = model.predictProba(iris.X);
    CHECK(all.size() == 150);
    Labels pred = model.predict(iris.X);
    for (size_t i = 0; i < all.size(); ++i) {
        double sum = 0.0;
        int best = 0;
        for (int c = 0; c < 3; ++c) {
            CHECK(all[i][c] >= 0.0 && all[i][c] <= 1.0);
            sum += all[i][c];
            if (all[i][c] > all[i][best]) best = c;
        }
        CHECK_NEAR(sum, 1.0, 1e-12);
        CHECK(best == pred[i]);
    }

    // ---- an extreme outlier: scores are around -1e13, exp() of that is 0, but the result must still be valid ----
    Vector far(4, 1e6);
    Vector pf = model.predictProba(far);
    double sumFar = 0.0;
    for (int c = 0; c < 3; ++c) {
        CHECK(std::isfinite(pf[c]));
        sumFar += pf[c];
    }
    CHECK_NEAR(sumFar, 1.0, 1e-12);

    // ---- every class scores -infinity: fall back to the priors instead of returning NaN ----
    Matrix x;
    x.push_back(Vector(1, 1.0)); x.push_back(Vector(1, 1.0)); x.push_back(Vector(1, 3.0)); x.push_back(Vector(1, 3.0));
    Labels y;
    y.push_back(0); y.push_back(0); y.push_back(1); y.push_back(1);
    GaussianNB zero(0.0);  // no epsilon, so both variances are exactly 0
    zero.fit(x, y);
    Vector pz = zero.predictProba(Vector(1, 1e10));
    CHECK_NEAR(pz[0], 0.5, 1e-12);
    CHECK_NEAR(pz[1], 0.5, 1e-12);

    // ---- a class that never occurred has probability exactly 0 ----
    Matrix gx;
    gx.push_back(Vector(1, 1.0)); gx.push_back(Vector(1, 2.0)); gx.push_back(Vector(1, 8.0)); gx.push_back(Vector(1, 9.0));
    Labels gy;
    gy.push_back(0); gy.push_back(0); gy.push_back(2); gy.push_back(2);
    GaussianNB gap;
    gap.fit(gx, gy);
    Vector pg = gap.predictProba(Vector(1, 5.0));
    CHECK(pg[1] == 0.0);
    CHECK_NEAR(pg[0] + pg[2], 1.0, 1e-12);

    // ---- logGaussianPdf with variance 0 or negative stays finite ----
    CHECK(std::isfinite(GaussianNB::logGaussianPdf(0.0, 0.0, 0.0)));
    CHECK(std::isfinite(GaussianNB::logGaussianPdf(1.0, 0.0, 0.0)));
    CHECK(std::isfinite(GaussianNB::logGaussianPdf(1.0, 0.0, -5.0)));
    CHECK_NEAR(GaussianNB::logGaussianPdf(0.0, 0.0, 1.0), -0.9189385332, 1e-9);  // normal case unchanged

    // ---- errors ----
    GaussianNB unfitted;
    bool threw = false;
    try { unfitted.predictProba(Vector(4, 1.0)); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { model.predictProba(Vector(3, 1.0)); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    return finishTests("test_proba");
}
