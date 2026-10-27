// test_auc.cpp -- MEMBER 4 (Week 5): ROC AUC and the full report
#include <sstream>

#include "group17-gnb/metrics.h"
#include "test_utils.h"

static Labels L(const int* a, int n) { return Labels(a, a + n); }
static Vector V(const double* a, int n) { return Vector(a, a + n); }

static bool throwsInvalid(const Labels& y, const Vector& s) {
    try { binaryRocAuc(y, s); } catch (const std::invalid_argument&) { return true; }
    return false;
}

int main() {
    // example from the scikit-learn documentation
    const int y1[4] = {0, 0, 1, 1};
    const double s1[4] = {0.1, 0.4, 0.35, 0.8};
    CHECK_NEAR(binaryRocAuc(L(y1, 4), V(s1, 4)), 0.75, 1e-15);

    // ties get half credit (value from scikit-learn roc_auc_score)
    const int y2[5] = {0, 1, 0, 1, 1};
    const double s2[5] = {0.5, 0.5, 0.2, 0.9, 0.5};
    CHECK_NEAR(binaryRocAuc(L(y2, 5), V(s2, 5)), 0.8333333333333333, 1e-15);

    // perfect, reversed, and no information
    const double perfect[4] = {0.1, 0.2, 0.8, 0.9};
    CHECK_NEAR(binaryRocAuc(L(y1, 4), V(perfect, 4)), 1.0, 1e-15);
    const double reversed[4] = {0.9, 0.8, 0.2, 0.1};
    CHECK_NEAR(binaryRocAuc(L(y1, 4), V(reversed, 4)), 0.0, 1e-15);
    const double same[4] = {0.5, 0.5, 0.5, 0.5};
    CHECK_NEAR(binaryRocAuc(L(y1, 4), V(same, 4)), 0.5, 1e-15);

    // the result does not depend on the order of the rows
    const int y3[4] = {1, 0, 1, 0};
    const double s3[4] = {0.35, 0.1, 0.8, 0.4};
    CHECK_NEAR(binaryRocAuc(L(y3, 4), V(s3, 4)), 0.75, 1e-15);

    // bad input
    CHECK(throwsInvalid(Labels(), Vector()));
    CHECK(throwsInvalid(L(y1, 4), V(s1, 3)));
    const int onlyZero[3] = {0, 0, 0};
    const double s0[3] = {0.1, 0.2, 0.3};
    CHECK(throwsInvalid(L(onlyZero, 3), V(s0, 3)));
    const int bad[3] = {0, 1, 2};
    CHECK(throwsInvalid(L(bad, 3), V(s0, 3)));

    // full report text
    ConfusionMatrix cm(2, std::vector<int>(2, 0));
    cm[0][0] = 8; cm[0][1] = 2; cm[1][0] = 1; cm[1][1] = 9;
    std::vector<std::string> names;
    names.push_back("neg");
    names.push_back("pos");
    std::ostringstream os;
    printFullReport(cm, names, os);
    CHECK(os.str().find("Samples: 20") != std::string::npos);
    CHECK(os.str().find("Accuracy:") != std::string::npos);
    CHECK(os.str().find("Balanced accuracy:") != std::string::npos);
    CHECK(os.str().find("Cohen's kappa:") != std::string::npos);
    CHECK(os.str().find("weighted avg") != std::string::npos);
    CHECK(os.str().find("0.8500") != std::string::npos);  // accuracy 17 / 20
    return finishTests("test_auc");
}
