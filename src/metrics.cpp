// metrics.cpp 
#include "group17-gnb/metrics.h"

#include <stdexcept>

ConfusionMatrix confusionMatrix(const Labels& yTrue, const Labels& yPred, int numClasses) {
    if (yTrue.size() != yPred.size()) throw std::invalid_argument("yTrue and yPred size mismatch");
    ConfusionMatrix cm(numClasses, std::vector<int>(numClasses, 0));
    for (size_t i = 0; i < yTrue.size(); ++i) cm[yTrue[i]][yPred[i]]++;
    return cm;
}

double accuracy(const Labels& yTrue, const Labels& yPred) {
    if (yTrue.size() != yPred.size() || yTrue.empty()) throw std::invalid_argument("Bad input sizes");
    int correct = 0;
    for (size_t i = 0; i < yTrue.size(); ++i)
        if (yTrue[i] == yPred[i]) ++correct;
    return static_cast<double>(correct) / static_cast<double>(yTrue.size());
}