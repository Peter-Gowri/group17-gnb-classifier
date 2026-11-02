// test_synthetic.cpp -- Martha Erute (Week 5): does fit() recover the truth?
// We create data from Gaussians whose mean and variance we know, then check that the trained model finds them again.
#include <cmath>
#include <random>

#include "group17-gnb/gaussian_nb.h"
#include "test_utils.h"

int main() {
    const int perClass[2] = {6000, 14000};           // unbalanced on purpose: priors 0.3 and 0.7
    const double mean[2][3] = {{0.0, 5.0, -3.0}, {4.0, 5.0, 3.0}};
    const double sd[2][3] = {{1.0, 2.0, 0.5}, {2.0, 2.0, 1.5}};

    std::mt19937 gen(2026);
    Matrix X;
    Labels y;
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < perClass[c]; ++i) {
            Vector row(3);
            for (int j = 0; j < 3; ++j) {
                std::normal_distribution<double> dist(mean[c][j], sd[c][j]);
                row[j] = dist(gen);
            }
            X.push_back(row);
            y.push_back(c);
        }

    GaussianNB model;
    model.fit(X, y);
    CHECK(model.numClasses() == 2 && model.numFeatures() == 3);
    CHECK_NEAR(model.priors()[0], 0.3, 1e-12);       // priors are exact counts
    CHECK_NEAR(model.priors()[1], 0.7, 1e-12);
    CHECK(model.classCounts()[0] == 6000 && model.classCounts()[1] == 14000);

    for (int c = 0; c < 2; ++c)
        for (int j = 0; j < 3; ++j) {
            CHECK_NEAR(model.means()[c][j], mean[c][j], 0.1);                      // statistical error is about 0.03
            CHECK_NEAR(model.variances()[c][j] / (sd[c][j] * sd[c][j]), 1.0, 0.06);  // within 6 percent
        }

    // The two classes differ in features 0 and 2, so the model should separate them well on fresh data.
    int correct = 0, total = 0;
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < 2000; ++i) {
            Vector row(3);
            for (int j = 0; j < 3; ++j) {
                std::normal_distribution<double> dist(mean[c][j], sd[c][j]);
                row[j] = dist(gen);
            }
            correct += (model.predict(row) == c);
            ++total;
        }
    CHECK(static_cast<double>(correct) / total > 0.95);

    // Probabilities of a typical sample of each class point to the right class
    CHECK(model.predictProba(Vector(mean[0], mean[0] + 3))[0] > 0.9);
    CHECK(model.predictProba(Vector(mean[1], mean[1] + 3))[1] > 0.9);
    return finishTests("test_synthetic");
}
