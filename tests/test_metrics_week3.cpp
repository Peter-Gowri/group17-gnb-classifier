// test_metrics_week3.cpp -- MEMBER 4 (Week 3): weighted average, summary statistics, bounds checking
#include "group17-gnb/metrics.h"
#include "test_utils.h"

int main() {
    // cm = [[2,1,0],[0,1,1],[0,0,1]]; supports 3, 2, 1. Reference: scikit-learn average="weighted".
    Labels yTrue, yPred;
    int t[6] = {0, 0, 0, 1, 1, 2};
    int p[6] = {0, 0, 1, 1, 2, 2};
    for (int i = 0; i < 6; ++i) {
        yTrue.push_back(t[i]);
        yPred.push_back(p[i]);
    }
    std::vector<ClassMetrics> m = perClassMetrics(confusionMatrix(yTrue, yPred, 3));
    ClassMetrics w = weightedAverage(m);
    CHECK_NEAR(w.precision, 0.75, 1e-12);
    CHECK_NEAR(w.recall, 2.0 / 3.0, 1e-12);
    CHECK_NEAR(w.f1, 0.6777777777777779, 1e-12);
    CHECK(w.support == 6);
    // macro and weighted differ when classes have different sizes
    CHECK(std::fabs(macroAverage(m).f1 - w.f1) > 1e-6);
    // nothing to average
    CHECK_NEAR(weightedAverage(std::vector<ClassMetrics>()).f1, 0.0, 1e-12);

    // ---- summarize: sample standard deviation (n-1), as numpy.std(ddof=1) ----
    std::vector<double> v;
    v.push_back(1); v.push_back(2); v.push_back(3); v.push_back(4);
    Summary s = summarize(v);
    CHECK_NEAR(s.mean, 2.5, 1e-12);
    CHECK_NEAR(s.stddev, 1.2909944487358056, 1e-12);
    Summary one = summarize(std::vector<double>(1, 7.0));
    CHECK_NEAR(one.mean, 7.0, 1e-12);
    CHECK_NEAR(one.stddev, 0.0, 1e-12);
    bool threw = false;
    try { summarize(std::vector<double>()); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // ---- confusionMatrix refuses ids outside 0..numClasses-1 instead of writing outside the matrix ----
    Labels a, b;
    a.push_back(0); a.push_back(3);
    b.push_back(0); b.push_back(1);
    threw = false;
    try { confusionMatrix(a, b, 3); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
    Labels neg(1, -1), zero(1, 0);
    threw = false;
    try { confusionMatrix(zero, neg, 3); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { confusionMatrix(zero, Labels(2, 0), 3); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    return finishTests("test_metrics_week3");
}
