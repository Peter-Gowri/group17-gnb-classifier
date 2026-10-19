// gnb_inference.cpp -- NATURINDA MACKLINE
#include <cmath>
#include <limits>
#include <stdexcept>

#include "group17-gnb/gaussian_nb.h"

double GaussianNB::logGaussianPdf(double x, double mean, double var) {
    const double PI = 3.14159265358979323846;
    if (var < 1e-300) var = 1e-300;  // a zero (or negative) variance would give NaN; this keeps the result finite
    double diff = x - mean;
    return -0.5 * std::log(2.0 * PI * var) - (diff * diff) / (2.0 * var);
}

// Score for each class (log space, so we ADD instead of multiplying tiny probabilities).
Vector GaussianNB::logPosteriors(const Vector& x) const {
    if (!fitted_) throw std::logic_error("logPosteriors: call fit() first");
    if (static_cast<int>(x.size()) != numFeatures_)
        throw std::invalid_argument("logPosteriors: wrong number of features");

    Vector scores(numClasses_, 0.0);
    for (int c = 0; c < numClasses_; ++c) {
        if (priors_[c] <= 0.0) {  // class never seen in training: it can never win
            scores[c] = -std::numeric_limits<double>::infinity();
            continue;
        }
        double s = std::log(priors_[c]);
        for (int j = 0; j < numFeatures_; ++j) s += logGaussianPdf(x[j], means_[c][j], variances_[c][j]);
        scores[c] = s;
    }
    return scores;
}

int GaussianNB::predict(const Vector& x) const {
    Vector scores = logPosteriors(x);
    int best = 0;
    for (int c = 1; c < static_cast<int>(scores.size()); ++c)
        if (scores[c] > scores[best]) best = c;  // ties go to the lower class id
    return best;
}

Labels GaussianNB::predict(const Matrix& X) const {
    Labels out;
    out.reserve(X.size());
    for (size_t i = 0; i < X.size(); ++i) out.push_back(predict(X[i]));
    return out;
}

// Softmax of the log scores. We subtract the largest score first: exp(-1000) is 0 on a computer,
// but exp(score - largest) always has a term equal to exp(0) = 1, so the sum can never be 0.
Vector GaussianNB::predictProba(const Vector& x) const {
    Vector scores = logPosteriors(x);
    double largest = -std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < scores.size(); ++c)
        if (scores[c] > largest) largest = scores[c];
    if (std::isinf(largest)) return priors_;  // no class can explain x: fall back to the priors

    Vector p(scores.size(), 0.0);
    double sum = 0.0;
    for (size_t c = 0; c < scores.size(); ++c) {
        p[c] = std::exp(scores[c] - largest);  // exp(-inf) = 0 for classes that never occurred
        sum += p[c];
    }
    for (size_t c = 0; c < p.size(); ++c) p[c] /= sum;
    return p;
}

Matrix GaussianNB::predictProba(const Matrix& X) const {
    Matrix out;
    out.reserve(X.size());
    for (size_t i = 0; i < X.size(); ++i) out.push_back(predictProba(X[i]));
    return out;
}