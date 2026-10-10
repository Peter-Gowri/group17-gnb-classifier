// dataset.h -- MEMBER 1
#pragma once
#include "types.h"

// Reads a CSV: features in every column but the last, class label in the last column.
// Label text is mapped to ids 0..K-1 in order of first appearance.
// Week 2: input is validated. Instead of skipping bad rows, it throws
// std::runtime_error (with the line number) when:
//   - the file can't be opened
//   - the file is empty (no data rows)
//   - a row has the wrong number of columns
//   - a feature value is empty, non-numeric or not finite
//   - a class label is missing
// Blank lines are ignored. Callers should catch std::runtime_error.
Dataset loadCSV(const std::string& path, bool hasHeader = true);

// Prints the first n rows (features + class name) to stdout.
void printHead(const Dataset& data, int n = 5);
