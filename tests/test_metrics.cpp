// test_metrics.cpp
#include "group17-gnb/metrics.h"
#include "test_utils.h"

int main() {
    Labels yTrue = {0, 0, 1, 1, 2, 2};
    Labels yPred = {0, 1, 1, 1, 2, 0};
    auto cm = confusionMatrix(yTrue, yPred, 3);

    CHECK(cm[0][0] == 1);  // true 0, predicted 0
    CHECK(cm[0][1] == 1);  // true 0, predicted 1
    CHECK(cm[1][1] == 2);
    CHECK(cm[2][2] == 1);
    CHECK(cm[2][0] == 1);
    CHECK(cm[1][0] == 0);
    CHECK_NEAR(accuracy(yTrue, yPred), 4.0 / 6.0, 1e-12);

    // Perfect predictions
    CHECK_NEAR(accuracy(yTrue, yTrue), 1.0, 1e-12);
    return finishTests("test_metrics");
}
