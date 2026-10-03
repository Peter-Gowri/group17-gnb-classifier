// dataset.h -- MEMBER 1
#pragma once
#include "types.h"

// Reads a CSV: features in every column but the last, class label in the last column.
// Label text is mapped to ids 0..K-1 in order of first appearance.
// Rows with missing/non-numeric values are skipped. Throws std::runtime_error if the file can't be opened.
Dataset loadCSV(const std::string& path, bool hasHeader = true);

// Prints the first n rows (features + class name) to stdout.
void printHead(const Dataset& data, int n = 5);
