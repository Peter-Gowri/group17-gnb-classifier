// test_datasets_final.cpp -- MEMBER 1 (Week 5): all three project datasets load correctly
#include <cmath>

#include "group17-gnb/dataset.h"
#include "test_utils.h"

// Checks size, class counts and that every value is a finite number.
static void checkDataset(const char* file, size_t rows, size_t features, const int* counts, int numClasses) {
    Dataset d = loadCSV(std::string(DATA_DIR) + "/" + file);
    CHECK(d.X.size() == rows);
    CHECK(d.y.size() == rows);
    CHECK(d.featureNames.size() == features);
    CHECK(d.numClasses() == numClasses);
    std::vector<int> got = countPerClass(d);
    for (int c = 0; c < numClasses; ++c) CHECK(got[c] == counts[c]);
    bool finite = true, rectangular = true;
    for (size_t i = 0; i < d.X.size(); ++i) {
        rectangular = rectangular && d.X[i].size() == features;
        for (size_t j = 0; j < d.X[i].size(); ++j) finite = finite && std::isfinite(d.X[i][j]);
    }
    CHECK(rectangular);
    CHECK(finite);
}

int main() {
    const int iris[3] = {50, 50, 50};
    const int wine[3] = {59, 71, 48};
    const int cancer[2] = {212, 357};
    checkDataset("iris.csv", 150, 4, iris, 3);
    checkDataset("wine.csv", 178, 13, wine, 3);
    checkDataset("breast_cancer.csv", 569, 30, cancer, 2);

    // details of the cancer file: first row, label order, mean of the first feature
    Dataset c = loadCSV(DATA_DIR "/breast_cancer.csv");
    CHECK_NEAR(c.X[0][0], 17.99, 1e-12);
    CHECK(c.classNames[0] == "malignant");  // first label seen gets id 0, as in scikit-learn
    CHECK(c.classNames[1] == "benign");
    CHECK(c.y[0] == 0 && c.y[568] == 1);
    CHECK(c.featureNames[0] == "mean_radius");
    CHECK_NEAR(featureStats(c)[0].mean, 14.127291739894552, 1e-9);
    return finishTests("test_datasets_final");
}
