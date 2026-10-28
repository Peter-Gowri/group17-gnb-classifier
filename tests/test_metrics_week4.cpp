// test_metrics_week4.cpp -- MEMBER 4 (Week 4): balanced accuracy, Cohen's kappa, printConfusionMatrix
#include <sstream>

#include "group17-gnb/metrics.h"
#include "reference_week4.h"
#include "test_utils.h"

int main() {
    // small imbalanced example, numbers from scikit-learn
    Labels yt(refweek4::smallTrue, refweek4::smallTrue + 10);
    Labels yp(refweek4::smallPred, refweek4::smallPred + 10);
    ConfusionMatrix cm = confusionMatrix(yt, yp, 3);
    CHECK_NEAR(balancedAccuracy(cm), refweek4::smallBalancedAccuracy, 1e-12);
    CHECK_NEAR(cohenKappa(cm), refweek4::smallKappa, 1e-12);

    // perfect and worst cases
    ConfusionMatrix perfect(2, std::vector<int>(2, 0));
    perfect[0][0] = 5; perfect[1][1] = 5;
    CHECK_NEAR(balancedAccuracy(perfect), 1.0, 1e-15);
    CHECK_NEAR(cohenKappa(perfect), 1.0, 1e-15);
    ConfusionMatrix wrong(2, std::vector<int>(2, 0));
    wrong[0][1] = 5; wrong[1][0] = 5;
    CHECK_NEAR(balancedAccuracy(wrong), 0.0, 1e-15);
    CHECK_NEAR(cohenKappa(wrong), -1.0, 1e-15);

    // a class that never occurs is ignored by balanced accuracy
    ConfusionMatrix gap(3, std::vector<int>(3, 0));
    gap[0][0] = 4; gap[1][1] = 2; gap[1][0] = 2;   // class 2 has no true samples
    CHECK_NEAR(balancedAccuracy(gap), (1.0 + 0.5) / 2.0, 1e-15);

    // only one class everywhere: kappa is defined as 1 (perfect) instead of NaN
    ConfusionMatrix one(1, std::vector<int>(1, 7));
    CHECK_NEAR(cohenKappa(one), 1.0, 1e-15);

    // empty matrices are errors
    bool threw = false;
    try { balancedAccuracy(ConfusionMatrix(2, std::vector<int>(2, 0))); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { cohenKappa(ConfusionMatrix(2, std::vector<int>(2, 0))); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // printed matrix contains the class names and the counts
    std::vector<std::string> names;
    names.push_back("cat"); names.push_back("dog"); names.push_back("bird");
    std::ostringstream os;
    printConfusionMatrix(cm, names, os);
    CHECK(os.str().find("cat") != std::string::npos);
    CHECK(os.str().find("bird") != std::string::npos);
    CHECK(os.str().find("rows = true class") != std::string::npos);
    return finishTests("test_metrics_week4");
}
