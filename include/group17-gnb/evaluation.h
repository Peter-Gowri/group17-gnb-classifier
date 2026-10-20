// evaluation.h -- MEMBER 7 (Week 3): repeated testing, so one lucky or unlucky split cannot fool us.
#pragma once
#include <iostream>

#include "metrics.h"
#include "types.h"

struct EvalResult {
    std::vector<double> accuracies;  // one value per fold / run
    std::vector<double> macroF1s;
    Summary accuracy;                // mean and standard deviation of accuracies
    Summary macroF1;
    ConfusionMatrix totalCm;         // confusion matrices of all test sets added together
};

// Stratified k-fold cross-validation: train on k-1 folds, test on the remaining one, repeat k times.
EvalResult crossValidate(const Dataset& data, int k = 5, unsigned seed = 42, double epsilon = 1e-9,
                         bool relativeSmoothing = false);

// 'runs' independent train/test splits, using seeds firstSeed, firstSeed+1, ...
EvalResult repeatedHoldout(const Dataset& data, int runs = 10, double testRatio = 0.2, unsigned firstSeed = 1,
                           double epsilon = 1e-9, bool relativeSmoothing = false);

void printEvalResult(const EvalResult& r, const std::string& title, const std::vector<std::string>& classNames,
                     std::ostream& out = std::cout);
