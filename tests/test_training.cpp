// test_training.cpp   steven olanya
#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "reference_values.h"
#include "test_utils.h"

int main() {
    // Small hand-checkable example: 2 classes, 1 feature
    Matrix X = {{1.0}, {3.0}, {10.0}, {14.0}, {12.0}, {2.0}};
    Labels y = {0, 0, 1, 1, 1, 0};
    GaussianNB small(0.0);
    small.computePriors(y);
    small.computeMeans(X, y);
    CHECK_NEAR(small.priors()[0], 0.5, 1e-12);
    CHECK_NEAR(small.means()[0][0], 2.0, 1e-12);   // (1+3+2)/3
    CHECK_NEAR(small.means()[1][0], 12.0, 1e-12);  // (10+14+12)/3

    // Full Iris vs scikit-learn reference values
    Dataset d = loadCSV(DATA_DIR "/iris.csv");
    GaussianNB model(0.0);
    model.computePriors(d.y);
    model.computeMeans(d.X, d.y);
    model.computeVariances(d.X, d.y);
    for (int c = 0; c < 3; ++c) {
        CHECK_NEAR(model.priors()[c], ref::priors[c], 1e-9);
        for (int j = 0; j < 4; ++j) {
            CHECK_NEAR(model.means()[c][j], ref::means[c][j], 1e-9);
            CHECK_NEAR(model.variances()[c][j], ref::variances[c][j], 1e-9);
        }
    }
    return finishTests("test_training");
}
