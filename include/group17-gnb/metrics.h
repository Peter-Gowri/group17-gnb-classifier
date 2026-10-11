// metrics.h -- 
#pragma once
#include <iostream>

#include "types.h"

using ConfusionMatrix = std::vector<std::vector<int> >;  // cm[trueClass][predictedClass]

struct ClassMetrics {
    double precision;  // TP / (TP + FP)   0 if the class was never predicted
    double recall;     // TP / (TP + FN)   0 if the class never occurs
    double f1;         // 2PR / (P + R)    0 if P + R == 0
    int support;       // number of true samples of this class
};

ConfusionMatrix confusionMatrix(const Labels& yTrue, const Labels& yPred, int numClasses);
double accuracy(const Labels& yTrue, const Labels& yPred);

// Week 2
std::vector<ClassMetrics> perClassMetrics(const ConfusionMatrix& cm);
ClassMetrics macroAverage(const std::vector<ClassMetrics>& m);  // plain mean over classes (support = total)
void printReport(const ConfusionMatrix& cm, const std::vector<ClassMetrics>& m,
                 const std::vector<std::string>& classNames, std::ostream& out = std::cout);
