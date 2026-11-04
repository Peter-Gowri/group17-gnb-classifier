// metrics.h -- MEMBER 4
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

// Throws std::invalid_argument if the sizes differ, std::out_of_range if a label is not in 0..numClasses-1.
ConfusionMatrix confusionMatrix(const Labels& yTrue, const Labels& yPred, int numClasses);
double accuracy(const Labels& yTrue, const Labels& yPred);

std::vector<ClassMetrics> perClassMetrics(const ConfusionMatrix& cm);
ClassMetrics macroAverage(const std::vector<ClassMetrics>& m);  // plain mean over classes (support = total)
void printReport(const ConfusionMatrix& cm, const std::vector<ClassMetrics>& m,
                 const std::vector<std::string>& classNames, std::ostream& out = std::cout);

// Week 3
ClassMetrics weightedAverage(const std::vector<ClassMetrics>& m);  // mean weighted by support (support = total)

struct Summary {
    double mean;
    double stddev;  // sample standard deviation (divides by n-1); 0 when there is only one value
};
Summary summarize(const std::vector<double>& values);  // throws std::invalid_argument if values is empty

// ---- Week 4 (Member 4) ----
// Balanced accuracy = mean recall over the classes that really occur (classes with support 0 are ignored).
// Same as scikit-learn balanced_accuracy_score. Useful when the classes have very different sizes.
double balancedAccuracy(const ConfusionMatrix& cm);
// Cohen's kappa = (po - pe) / (1 - pe): agreement between truth and prediction beyond chance.
// 1 = perfect, 0 = no better than chance. If pe == 1 (only one class everywhere) returns 1 when po == 1, else 0.
double cohenKappa(const ConfusionMatrix& cm);
// Prints the confusion matrix with class names, rows = true class, columns = predicted class.
void printConfusionMatrix(const ConfusionMatrix& cm, const std::vector<std::string>& classNames,
                          std::ostream& out = std::cout);

// ---- Week 5 (Member 4) ----
// Area under the ROC curve for two classes. yTrue holds 0 and 1 (1 = positive class); score is any number where a higher
// value means "more likely class 1". AUC = probability that a random positive sample gets a higher score than a random
// negative one; equal scores count one half (same as scikit-learn roc_auc_score).
// Throws std::invalid_argument if the sizes differ, a label is not 0 or 1, or one of the two classes is missing.
double binaryRocAuc(const Labels& yTrue, const Vector& score);
// One complete evaluation block: accuracy, balanced accuracy, kappa, confusion matrix, per-class table,
// macro and weighted averages.
void printFullReport(const ConfusionMatrix& cm, const std::vector<std::string>& classNames,
                     std::ostream& out = std::cout);
