// gaussian_nb.h -- PETER GOWRI STEPHEN owns this declaration (the contract).
// Member 2 implements training in src/gnb_training.cpp,
// Member 3 implements inference in src/gnb_inference.cpp.
#pragma once
#include "classifier.h"

class GaussianNB : public Classifier {   // Week 3: inherits the Classifier contract
public:
    // varEpsilon: small number added to every variance so it is never 0.
    // relativeSmoothing = false: add varEpsilon as it is.
    // relativeSmoothing = true : add varEpsilon * (largest feature variance of the training data).
    //                            This is exactly what scikit-learn's var_smoothing does.
    explicit GaussianNB(double varEpsilon = 1e-9, bool relativeSmoothing = false)
        : epsilon_(varEpsilon), relative_(relativeSmoothing), effEpsilon_(varEpsilon) {}

    // ---- Member 2: training (src/gnb_training.cpp) ----
    // Validates input, then computes priors, means and variances. Throws std::invalid_argument on bad input
    // (empty data, size mismatch, ragged rows, NaN/infinity, negative class ids). A failed fit leaves the model unfitted.
    void fit(const Matrix& X, const Labels& y) override;
    void computePriors(const Labels& y);                      // priors_[c] = count(c) / n, also fills counts_
    void computeMeans(const Matrix& X, const Labels& y);      // means_[c][j]
    void computeVariances(const Matrix& X, const Labels& y);  // variances_[c][j] (+ effective epsilon)

    // ---- Member 3: inference (src/gnb_inference.cpp) ----
    // log N(x | mean, var) = -0.5*log(2*pi*var) - (x-mean)^2 / (2*var).  var is never allowed below 1e-300.
    static double logGaussianPdf(double x, double mean, double var);
    // One score per class: log P(c) + sum_j log N(x_j | mean_cj, var_cj). Higher = more likely.
    // Throws std::logic_error if fit() was not called, std::invalid_argument if x has the wrong length.
    Vector logPosteriors(const Vector& x) const;
    int    predict(const Vector& x) const override;   // class id with the highest score
    Labels predict(const Matrix& X) const override;   // one prediction per row
    // Week 3: probabilities that add up to 1 (softmax of the log scores, computed in a numerically safe way).
    // If no class can explain the sample at all (every score is -infinity) the priors are returned.
    Vector predictProba(const Vector& x) const override;
    Matrix predictProba(const Matrix& X) const override;

    // ---- Week 4: saving and loading a trained model (plain text file, see src/gnb_save.cpp for the format) ----
    // save: Member 2 (src/gnb_save.cpp). Throws std::logic_error if the model is not fitted,
    //       std::runtime_error if the file cannot be written.
    void save(const std::string& path) const;
    // load: Member 3 (src/gnb_load.cpp). Throws std::runtime_error if the file is missing or damaged.
    //       A failed load leaves the model exactly as it was.
    void load(const std::string& path);

    // Read-only access (used by tests and reports)
    // isFitted(), numClasses(), numFeatures() are inherited from Classifier
    std::string name() const override { return "GaussianNB"; }
    double effectiveEpsilon() const { return effEpsilon_; }          // the epsilon really added in the last fit
    const std::vector<int>& classCounts() const { return counts_; }  // training samples per class
    const Vector& priors() const { return priors_; }
    const Matrix& means() const { return means_; }
    const Matrix& variances() const { return variances_; }

private:
    double epsilon_;      // the value given to the constructor
    bool relative_;       // scale epsilon by the largest feature variance?
    double effEpsilon_;   // epsilon actually used by computeVariances
    // fitted_, numClasses_, numFeatures_ now live in Classifier (protected)
    std::vector<int> counts_;  // [class]
    Vector priors_;            // [class]
    Matrix means_;             // [class][feature]
    Matrix variances_;         // [class][feature]
};

 
