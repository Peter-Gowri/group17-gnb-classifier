// gnb_inference.cpp -- MEMBER 3
#include <cmath>
#include <limits>
#include <stdexcept>

#include "group17-gnb/gaussian_nb.h"

double GaussianNB::logGaussianPdf(double x, double mean, double var) {
    const double PI = 3.14159265358979323846;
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
