// dataset.h -- Amujo martha
#pragma once
#include <utility>

#include "types.h"

// Reads a CSV: features in every column but the last, class label in the last column.
// Label text is mapped to ids 0..K-1 in order of first appearance.
// Rows with missing/non-numeric values are skipped. Throws std::runtime_error if the file can't be opened.
Dataset loadCSV(const std::string& path, bool hasHeader = true);

// Prints the first n rows (features + class name) to stdout.
void printHead(const Dataset& data, int n = 5);

// Stratified split: every class is split in the same proportion, so train and test both contain all classes.
// testRatio must be strictly between 0 and 1. The same seed always gives the same split.
// Returns {train, test}; both keep classNames and featureNames.
std::pair<Dataset, Dataset> trainTestSplit(const Dataset& data, double testRatio = 0.2, unsigned seed = 42);
