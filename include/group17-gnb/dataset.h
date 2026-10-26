// dataset.h -- NATURINDA MACKLINE
#pragma once
#include <iostream>
#include <utility>

#include "types.h"

// Reads a CSV: features in every column but the last, class label in the last column.
// Label text is mapped to ids 0..K-1 in order of first appearance.
// Skipped rows: missing or non-numeric values, blank lines, and rows with a different number of columns than the others.
// A UTF-8 byte-order mark at the start of the file (added by Excel) is ignored.
// Throws std::runtime_error if the file can't be opened.
Dataset loadCSV(const std::string& path, bool hasHeader = true);

// Prints the first n rows (features + class name) to stdout.
void printHead(const Dataset& data, int n = 5);

// Stratified split: every class is split in the same proportion, so train and test both contain all classes.
// testRatio must be strictly between 0 and 1. The same seed always gives the same split.
// Returns {train, test}; both keep classNames and featureNames.
std::pair<Dataset, Dataset> trainTestSplit(const Dataset& data, double testRatio = 0.2, unsigned seed = 42);

// Week 3: stratified k-fold. Returns k pairs {train, test}. Every row is in exactly one test set,
// and the class proportions in the folds stay close to the full data.
// Throws std::invalid_argument if k < 2 or k is larger than the number of samples.
std::vector<std::pair<Dataset, Dataset> > kFoldSplit(const Dataset& data, int k = 5, unsigned seed = 42);

// ---- Week 4 (Member 1) ----
struct FeatureStats {
    double min, max, mean, stddev;  // stddev: sample standard deviation (n-1), 0 when there is one row
};
// One entry per feature. Throws std::invalid_argument if the dataset has no rows.
std::vector<FeatureStats> featureStats(const Dataset& data);
// Number of rows of each class (index = class id).
std::vector<int> countPerClass(const Dataset& data);
// Prints rows/features/classes, the class balance and a min/max/mean/std table.
void printSummary(const Dataset& data, std::ostream& out = std::cout);
// Writes the dataset as a CSV that loadCSV can read back (header row, label text in the last column named "class").
// Numbers keep 15 significant digits. Throws std::runtime_error if the file cannot be written.
void saveCSV(const Dataset& data, const std::string& path);
