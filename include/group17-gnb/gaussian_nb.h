// gaussian_nb.h -- 
// Members 2 and 3 implement it in separate .cpp files so you never edit the same file.
#pragma once
#include "types.h"

class GaussianNB {
public:
    explicit GaussianNB(double varEpsilon = 1e-9) : epsilon_(varEpsilon) {}

    // --- Member 2: training (src/gnb_training.cpp) ---
    void computePriors(const Labels& y);                      // priors_[c] = count(c) / n
    void computeMeans(const Matrix& X, const Labels& y);      // means_[c][j]
    void computeVariances(const Matrix& X, const Labels& y);  // variances_[c][j] (+ epsilon)

    // --- Member 3: inference (src/gnb_inference.cpp) ---
    // log N(x | mean, var) = -0.5*log(2*pi*var) - (x-mean)^2 / (2*var)
    static double logGaussianPdf(double x, double mean, double var);

    // --- Coming in later weeks ---
    // void   fit(const Matrix& X, const Labels& y);
    // int    predict(const Vector& x) const;
    // Vector logPosteriors(const Vector& x) const;

    // Read-only access (used by tests)
    const Vector& priors() const { return priors_; }
    const Matrix& means() const { return means_; }
    const Matrix& variances() const { return variances_; }

private:
    double epsilon_;
    int numClasses_ = 0;
    int numFeatures_ = 0;
    Vector priors_;     // [class]
    Matrix means_;      // [class][feature]
    Matrix variances_;  // [class][feature]
};
