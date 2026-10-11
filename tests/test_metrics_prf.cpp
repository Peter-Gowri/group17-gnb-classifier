// test_metrics_prf.cpp --(Week 2): precision / recall / F1
#include <sstream>

#include "group17-gnb/metrics.h"
#include "test_utils.h"

int main() {
    // cm = [[1,1,0],[0,2,0],[1,0,1]]
    Labels yTrue = {0, 0, 1, 1, 2, 2};
    Labels yPred = {0, 1, 1, 1, 2, 0};
    ConfusionMatrix cm = confusionMatrix(yTrue, yPred, 3);
    std::vector<ClassMetrics> m = perClassMetrics(cm);

    CHECK_NEAR(m[0].precision, 0.5, 1e-12);        // 1 / (1+1)
    CHECK_NEAR(m[0].recall, 0.5, 1e-12);           // 1 / (1+1)
    CHECK_NEAR(m[0].f1, 0.5, 1e-12);
    CHECK_NEAR(m[1].precision, 2.0 / 3.0, 1e-12);  // 2 / 3
    CHECK_NEAR(m[1].recall, 1.0, 1e-12);
    CHECK_NEAR(m[1].f1, 0.8, 1e-12);
    CHECK_NEAR(m[2].precision, 1.0, 1e-12);
    CHECK_NEAR(m[2].recall, 0.5, 1e-12);
    CHECK_NEAR(m[2].f1, 2.0 / 3.0, 1e-12);
    CHECK(m[0].support == 2 && m[1].support == 2 && m[2].support == 2);

    ClassMetrics avg = macroAverage(m);
    CHECK_NEAR(avg.f1, (0.5 + 0.8 + 2.0 / 3.0) / 3.0, 1e-12);
    CHECK(avg.support == 6);

    // a class that is never predicted: precision must be 0, not NaN
    Labels t2 = {0, 0, 1, 1};
    Labels p2 = {0, 0, 0, 0};
    std::vector<ClassMetrics> m2 = perClassMetrics(confusionMatrix(t2, p2, 2));
    CHECK_NEAR(m2[1].precision, 0.0, 1e-12);
    CHECK_NEAR(m2[1].recall, 0.0, 1e-12);
    CHECK_NEAR(m2[1].f1, 0.0, 1e-12);
    CHECK_NEAR(m2[0].precision, 0.5, 1e-12);

    // the report prints without crashing and mentions the class names
    std::vector<std::string> names = {"a", "b", "c"};
    std::ostringstream out;
    printReport(cm, m, names, out);
    CHECK(out.str().find("precision") != std::string::npos);
    CHECK(out.str().find("macro avg") != std::string::npos);
    return finishTests("test_metrics_prf");
}
