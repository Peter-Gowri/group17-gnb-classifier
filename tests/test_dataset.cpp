// test_dataset.cpp -- MEMBER 1
#include "group17-gnb/dataset.h"
#include "test_utils.h"

int main() {
    Dataset d = loadCSV(DATA_DIR "/iris.csv");
    CHECK(d.X.size() == 150);
    CHECK(d.y.size() == 150);
    CHECK(d.numClasses() == 3);
    CHECK(d.featureNames.size() == 4);
    CHECK(d.X[0].size() == 4);
    CHECK_NEAR(d.X[0][0], 5.1, 1e-9);
    CHECK(d.classNames[d.y[0]] == "setosa");
    CHECK(d.classNames[d.y[149]] == "virginica");
    return finishTests("test_dataset");
}
