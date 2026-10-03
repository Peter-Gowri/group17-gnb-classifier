// metrics.h 
#pragma once
#include "types.h"

using ConfusionMatrix = std::vector<std::vector<int>>;  // cm[trueClass][predictedClass]

ConfusionMatrix confusionMatrix(const Labels& yTrue, const Labels& yPred, int numClasses);
double accuracy(const Labels& yTrue, const Labels& yPred);
