// test_training_edge.cpp -- MEMBER 2 (Week 3): smoothing, missing classes and bad input
#include <limits>

#include "../include/group17-gnb/dataset.h"
#include "../include/group17-gnb/gaussian_nb.h"
#include "reference_values.h"
#include "test_utils.h"
#define DATA_DIR
#define DATA_DIR "examples/data"
#endif
int main() {
    Dataset iris = loadCSV(DATA_DIR "/iris.csv");

    // ---- relative smoothing = scikit-learn's var_smoothing: eps = 1e-9 * largest feature variance ----
    GaussianNB rel(1e-9, true);
    rel.fit(iris.X, iris.y);
    CHECK_NEAR(rel.effectiveEpsilon(), 3.0955026666666677e-09, 1e-15);
    CHECK_NEAR(rel.variances()[0][0], ref::variances[0][0] + 3.0955026666666677e-09, 1e-12);

    GaussianNB absolute;  // default: the epsilon is added as it is
    absolute.fit(iris.X, iris.y);
    CHECK_NEAR(absolute.effectiveEpsilon(), 1e-9, 1e-18);

    // ---- class counts ----
    CHECK(absolute.classCounts().size() == 3);
    for (int c = 0; c < 3; ++c) CHECK(absolute.classCounts()[c] == 50);

    // ---- a class id that never occurs (ids 0 and 2, no 1): prior 0, never predicted ----
    Matrix gx;
    gx.push_back(Vector(1, 1.0));
    gx.push_back(Vector(1, 2.0));
    gx.push_back(Vector(1, 8.0));
    gx.push_back(Vector(1, 9.0));
    Labels gy;
    gy.push_back(0); gy.push_back(0); gy.push_back(2); gy.push_back(2);
    GaussianNB gap;
    gap.fit(gx, gy);
    CHECK(gap.numClasses() == 3);
    CHECK_NEAR(gap.priors()[1], 0.0, 1e-15);
    CHECK(gap.classCounts()[1] == 0);
    for (double v = 0.0; v <= 10.0; v += 0.5) CHECK(gap.predict(Vector(1, v)) != 1);
    CHECK(gap.predict(Vector(1, 1.5)) == 0 && gap.predict(Vector(1, 8.5)) == 2);

    // ---- a class with a single sample has variance 0; epsilon keeps it usable ----
    Matrix sx;
    sx.push_back(Vector(1, 1.0));
    sx.push_back(Vector(1, 1.2));
    sx.push_back(Vector(1, 5.0));
    Labels sy;
    sy.push_back(0); sy.push_back(0); sy.push_back(1);
    GaussianNB single;
    single.fit(sx, sy);
    CHECK_NEAR(single.variances()[1][0], 1e-9, 1e-15);
    CHECK(single.predict(Vector(1, 5.0)) == 1 && single.predict(Vector(1, 1.1)) == 0);
    Vector sc = single.logPosteriors(Vector(1, 5.0));
    CHECK(sc[0] == sc[0] && sc[1] == sc[1]);  // not NaN

    // ---- a feature that never changes ----
    Matrix cx;
    double a[4] = {1, 2, 9, 10};
    for (int i = 0; i < 4; ++i) {
        Vector row;
        row.push_back(a[i]);
        row.push_back(5.0);
        cx.push_back(row);
    }
    Labels cy;
    cy.push_back(0); cy.push_back(0); cy.push_back(1); cy.push_back(1);
    GaussianNB constant;
    constant.fit(cx, cy);
    CHECK_NEAR(constant.variances()[0][1], 1e-9, 1e-15);
    CHECK_NEAR(constant.variances()[1][1], 1e-9, 1e-15);

    // ---- fitting again replaces the old model completely ----
    GaussianNB again;
    again.fit(iris.X, iris.y);
    CHECK(again.numClasses() == 3 && again.numFeatures() == 4);
    again.fit(sx, sy);
    CHECK(again.numClasses() == 2 && again.numFeatures() == 1 && again.priors().size() == 2);

    // ---- bad input: NaN, infinity, negative label; a failed fit leaves the model unfitted ----
    Matrix nanX = sx;
    nanX[1][0] = std::numeric_limits<double>::quiet_NaN();
    bool threw = false;
    try { GaussianNB g; g.fit(nanX, sy); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    Matrix infX = sx;
    infX[2][0] = std::numeric_limits<double>::infinity();
    threw = false;
    try { GaussianNB g; g.fit(infX, sy); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    Labels negY = sy;
    negY[0] = -1;
    threw = false;
    try { GaussianNB g; g.fit(sx, negY); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    Matrix ragged = sx;
    ragged[1].push_back(3.0);
    threw = false;
    try { GaussianNB g; g.fit(ragged, sy); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    GaussianNB broken;
    broken.fit(sx, sy);
    CHECK(broken.isFitted());
    try { broken.fit(nanX, sy); } catch (const std::invalid_argument&) {}
    CHECK(!broken.isFitted());
    return finishTests("test_training_edge");
}
