# Week 2 Contribution – logPosteriors() and predict()

**Member:** Naturinda Mackline
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 2
**Task:** Inference — logPosteriors() and predict() (Dataset: Iris)

## 1. Introduction

Week 1 delivered `logGaussianPdf()`, the log of the Gaussian density function. Week 2's task was to turn that single building block, together with the priors/means/variances a fitted model already holds, into an actual class prediction — the `logPosteriors()` and `predict()` methods.

## 2. The Scoring Formula

For a sample **x** and class c, the log-space posterior score is:

    score(c) = log(prior[c]) + sum over features j of logGaussianPdf(x[j], mean[c][j], variance[c][j])

The class with the highest score is the prediction. Working in log-space, rather than multiplying raw probabilities, avoids numerical underflow when combining several small per-feature likelihoods — the same reasoning behind the Week 1 math derivation.

## 3. Implementation: `logPosteriors()`

```cpp
Vector GaussianNB::logPosteriors(const Vector& x) const {
    if (!fitted_) throw std::logic_error("logPosteriors: call fit() first");
    if (static_cast<int>(x.size()) != numFeatures_)
        throw std::invalid_argument("logPosteriors: wrong number of features");

    Vector scores(numClasses_, 0.0);
    for (int c = 0; c < numClasses_; ++c) {
        if (priors_[c] <= 0.0) {
            scores[c] = -std::numeric_limits<double>::infinity();
            continue;
        }
        double s = std::log(priors_[c]);
        for (int j = 0; j < numFeatures_; ++j) s += logGaussianPdf(x[j], means_[c][j], variances_[c][j]);
        scores[c] = s;
    }
    return scores;
}
```

Two guards run before any score is computed: `fitted_` must be true (calling this on an untrained model is a logic error, not a bad input), and the sample must have exactly as many features as the model was trained on.

A class whose prior is 0 — meaning it never appeared in the training data — is given a score of `-infinity` explicitly, rather than letting `std::log(0.0)` propagate the same value implicitly. This is a deliberate choice: it documents the intent directly in the code, and it skips the otherwise-wasted work of computing that class's per-feature Gaussian densities, since the class can never win regardless of what those densities turn out to be.

## 4. Implementation: `predict()`

```cpp
int GaussianNB::predict(const Vector& x) const {
    Vector scores = logPosteriors(x);
    int best = 0;
    for (int c = 1; c < static_cast<int>(scores.size()); ++c)
        if (scores[c] > scores[best]) best = c;
    return best;
}

Labels GaussianNB::predict(const Matrix& X) const {
    Labels out;
    out.reserve(X.size());
    for (size_t i = 0; i < X.size(); ++i) out.push_back(predict(X[i]));
    return out;
}
```

`predict(const Vector&)` does a straightforward linear scan over the scores, tracking the best class seen so far. Using a strict `>` comparison (rather than `>=`) means a tie keeps the earlier (lower) class id rather than switching to a later one — a deliberate, consistent tie-breaking rule, matching the convention scikit-learn's own `argmax`-based prediction uses. The matrix overload simply calls the single-sample version once per row, so the tie-breaking and error-handling behaviour is identical whether predicting one sample or many.

## 5. Importance to the Classifier

This module is where the classifier actually becomes a classifier — everything in Weeks 1 and 2 before this point (loading, splitting, fitting) produces statistics; `logPosteriors()` and `predict()` are what turn those statistics into an answer for a new, unseen sample. Correct error handling here (the `fitted_` check, the feature-count check) is also what lets Lyndon's whole-model test catch misuse — like predicting from an untrained model — as a clean, expected exception rather than undefined behaviour.

## 6. Summary

1. `logPosteriors()` computes one log-space score per class: log prior plus the sum of per-feature log Gaussian densities.
2. A class with zero prior is explicitly scored as `-infinity`, documenting intent and skipping unnecessary computation.
3. `predict()` returns the class with the highest score, breaking ties toward the lower class id.
4. Both methods validate the model is fitted and the input has the right number of features before doing any work.

## References

1. scikit-learn developers. (n.d.). *Naive Bayes*. scikit-learn documentation. https://scikit-learn.org/stable/modules/naive_bayes.html
2. cppreference.com. (n.d.). *std::numeric_limits*, *std::log* — C++ Standard Library reference. https://en.cppreference.com/

## AI-Use Declaration

- Tool: Claude (Anthropic)
- Purpose: Implemented `logPosteriors()` and `predict()` in `gnb_inference.cpp`, and reviewed the tie-breaking and zero-prior handling against scikit-learn's conventions.
- Reason: To ensure predictions are well-defined for edge cases (an unseen class, a tie between two classes) rather than left to undefined or inconsistent behaviour.
