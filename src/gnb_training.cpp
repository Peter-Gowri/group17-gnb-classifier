// gnb_training.cpp steven Olanya
#include <algorithm>
#include <stdexcept>

#include "group17-gnb/gaussian_nb.h"

static int countClasses(const Labels& y) {
    if (y.empty()) throw std::invalid_argument("Empty label vector");
    return *std::max_element(y.begin(), y.end()) + 1;
}

void GaussianNB::computePriors(const Labels& y) {
    numClasses_ = countClasses(y);
    priors_.assign(numClasses_, 0.0);
    for (int label : y) priors_[label] += 1.0;
    for (double& p : priors_) p /= static_cast<double>(y.size());
}

void GaussianNB::computeMeans(const Matrix& X, const Labels& y) {
    if (X.empty() || X.size() != y.size()) throw std::invalid_argument("X and y size mismatch");
    numClasses_ = countClasses(y);
    numFeatures_ = static_cast<int>(X[0].size());

    means_.assign(numClasses_, Vector(numFeatures_, 0.0));
    std::vector<int> counts(numClasses_, 0);

    for (size_t i = 0; i < X.size(); ++i) {
        counts[y[i]]++;
        for (int j = 0; j < numFeatures_; ++j) means_[y[i]][j] += X[i][j];
    }
    for (int c = 0; c < numClasses_; ++c)
        for (int j = 0; j < numFeatures_; ++j)
            if (counts[c] > 0) means_[c][j] /= counts[c];
}

// Week 1 stretch goal: Member 2 may also submit this (needs computeMeans() called first).
void GaussianNB::computeVariances(const Matrix& X, const Labels& y) {
    if (means_.empty()) throw std::logic_error("Call computeMeans() before computeVariances()");
    variances_.assign(numClasses_, Vector(numFeatures_, 0.0));
    std::vector<int> counts(numClasses_, 0);

    for (size_t i = 0; i < X.size(); ++i) {
        counts[y[i]]++;
        for (int j = 0; j < numFeatures_; ++j) {
            double d = X[i][j] - means_[y[i]][j];
            variances_[y[i]][j] += d * d;
        }
    }
    for (int c = 0; c < numClasses_; ++c)
        for (int j = 0; j < numFeatures_; ++j) {
            if (counts[c] > 0) variances_[c][j] /= counts[c];  // population variance (same as sklearn)
            variances_[c][j] += epsilon_;                      // avoid divide-by-zero later
        }
}
