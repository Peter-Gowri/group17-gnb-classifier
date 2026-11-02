// test_extreme.cpp -- MEMBER 3 (Week 5): inference with extreme numbers must stay finite and valid
#include <cmath>
#include <limits>

#include "group17-gnb/gaussian_nb.h"
#include "test_utils.h"

static bool validProba(const Vector& p) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (!std::isfinite(p[i]) || p[i] < 0.0 || p[i] > 1.0) return false;
        s += p[i];
    }
    return std::fabs(s - 1.0) < 1e-9;
}

int main() {
    // ---- 1. a wide model: 1000 features, so the log scores are large negative numbers ----
    const int D = 1000;
    Matrix X;
    Labels y;
    for (int i = 0; i < 40; ++i) {
        Vector row(D);
        for (int j = 0; j < D; ++j) row[j] = (i % 2 == 0 ? 0.0 : 1.0) + 0.01 * ((i * 7 + j * 3) % 11);
        X.push_back(row);
        y.push_back(i % 2);
    }
    GaussianNB wide;
    wide.fit(X, y);
    Vector s = wide.logPosteriors(X[0]);
    CHECK(std::isfinite(s[0]) && std::isfinite(s[1]));
    CHECK(wide.predict(X[0]) == 0);
    CHECK(wide.predict(X[1]) == 1);
    CHECK(validProba(wide.predictProba(X[0])));
    CHECK(wide.predictProba(X[0])[0] > 0.99);  // a plain product of 1000 densities would have underflowed to 0

    // ---- 2. a sample very far away from both classes ----
    Vector far(D, 1e6);
    Vector sf = wide.logPosteriors(far);
    CHECK(std::isfinite(sf[0]) && std::isfinite(sf[1]));
    CHECK(validProba(wide.predictProba(far)));

    // ---- 3. so far away that the squared distance overflows: scores are -infinity, we get the priors back ----
    Vector huge(D, 1e200);
    Vector ph = wide.predictProba(huge);
    CHECK(validProba(ph));
    CHECK_NEAR(ph[0], wide.priors()[0], 1e-12);

    // ---- 4. tiny variances (a nearly constant feature) ----
    Matrix X2(6, Vector(2, 0.0));
    Labels y2(6, 0);
    for (int i = 0; i < 6; ++i) {
        X2[i][0] = (i < 3 ? 1.0 : 5.0);       // constant inside each class: variance 0 plus epsilon
        X2[i][1] = 0.1 * i;
        y2[i] = (i < 3 ? 0 : 1);
    }
    GaussianNB tiny(1e-9, false);
    tiny.fit(X2, y2);
    Vector st = tiny.logPosteriors(X2[0]);
    CHECK(std::isfinite(st[0]) && std::isfinite(st[1]));
    CHECK(tiny.predict(X2[0]) == 0 && tiny.predict(X2[5]) == 1);
    CHECK(validProba(tiny.predictProba(X2[0])));
    CHECK(tiny.predictProba(Vector(2, 0.0))[0] >= 0.0);  // an unusual point still gives a valid answer

    // ---- 5. the density function itself ----
    CHECK_NEAR(GaussianNB::logGaussianPdf(0.0, 0.0, 1.0), -0.9189385332046727, 1e-12);  // -0.5 * log(2 pi)
    CHECK(std::isfinite(GaussianNB::logGaussianPdf(1.0, 0.0, 0.0)));                     // zero variance is clamped
    CHECK(GaussianNB::logGaussianPdf(10.0, 0.0, 1.0) < GaussianNB::logGaussianPdf(1.0, 0.0, 1.0));  // farther = less likely

    // ---- 6. ties: identical classes give identical scores, the lower class id wins ----
    Matrix X3(4, Vector(1, 0.0));
    Labels y3(4, 0);
    y3[2] = 1; y3[3] = 1;
    X3[1][0] = 2.0; X3[3][0] = 2.0;
    GaussianNB same;
    same.fit(X3, y3);
    CHECK(same.predict(Vector(1, 1.0)) == 0);
    Vector pp = same.predictProba(Vector(1, 1.0));
    CHECK_NEAR(pp[0], 0.5, 1e-12);
    return finishTests("test_extreme");
}
