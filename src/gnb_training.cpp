// gnb_training.cpp -- MEMBER 2
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "group17-gnb/gaussian_nb.h"

static int countClasses(const Labels& y) {
    if (y.empty()) throw std::invalid_argument("Empty label vector");
    if (*std::min_element(y.begin(), y.end()) < 0) throw std::invalid_argument("Class ids must be >= 0");
    return *std::max_element(y.begin(), y.end()) + 1;
}

void GaussianNB::computePriors(const Labels& y) {
    numClasses_ = countClasses(y);
    counts_.assign(numClasses_, 0);
    for (size_t i = 0; i < y.size(); ++i) counts_[y[i]]++;
    priors_.assign(numClasses_, 0.0);
    for (int c = 0; c < numClasses_; ++c) priors_[c] = static_cast<double>(counts_[c]) / static_cast<double>(y.size());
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
            if (counts[c] > 0) means_[c][j] /= counts[c];  // a class with no samples keeps mean 0 (it is never used)
}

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
            if (counts[c] > 0) variances_[c][j] /= counts[c];  // population variance (same as scikit-learn)
            variances_[c][j] += effEpsilon_;                   // avoid divide-by-zero later
        }
}

// Largest variance of any single feature, measured over ALL training rows (what scikit-learn's var_smoothing uses).
static double maxFeatureVariance(const Matrix& X) {
    double best = 0.0;
    const double n = static_cast<double>(X.size());
    for (size_t j = 0; j < X[0].size(); ++j) {
        double mean = 0.0;
        for (size_t i = 0; i < X.size(); ++i) mean += X[i][j];
        mean /= n;
        double var = 0.0;
        for (size_t i = 0; i < X.size(); ++i) var += (X[i][j] - mean) * (X[i][j] - mean);
        best = std::max(best, var / n);
    }
    return best;
}

// Full training. Checks the input, then runs the three steps in order.
void GaussianNB::fit(const Matrix& X, const Labels& y) {
    fitted_ = false;  // a failed fit must not leave a half-trained model that looks usable
    if (X.empty()) throw std::invalid_argument("fit: X is empty");
    if (X.size() != y.size()) throw std::invalid_argument("fit: X and y have different sizes");
    if (X[0].empty()) throw std::invalid_argument("fit: samples have no features");
    for (size_t i = 0; i < X.size(); ++i) {
        if (X[i].size() != X[0].size()) throw std::invalid_argument("fit: rows have different lengths");
        if (y[i] < 0) throw std::invalid_argument("fit: class ids must be >= 0");
        for (size_t j = 0; j < X[i].size(); ++j)
            if (std::isnan(X[i][j]) || std::isinf(X[i][j])) throw std::invalid_argument("fit: X contains NaN or infinity");
    }
    effEpsilon_ = relative_ ? epsilon_ * maxFeatureVariance(X) : epsilon_;
    computePriors(y);
    computeMeans(X, y);
    computeVariances(X, y);
    fitted_ = true;
}