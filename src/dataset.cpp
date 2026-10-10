#include "group17-gnb/dataset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static std::vector<std::string> splitLine(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) out.push_back(trim(cell));
    const std::string t = trim(line);
    if (!t.empty() && t.back() == ',') out.push_back("");  // keep empty last cell
    return out;
}

// Week 2: input validation. Instead of crashing or silently skipping rows,
// loadCSV throws std::runtime_error with the line number for:
//   - a file that cannot be opened
//   - an empty file (no data rows)
//   - a malformed row (wrong number of columns)
//   - a non-numeric, empty or non-finite feature value
//   - a missing class label
Dataset loadCSV(const std::string& path, bool hasHeader) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    Dataset data;
    std::string line;
    size_t lineNo = 0;
    size_t expectedCols = 0;  // 0 = not known yet

    if (hasHeader && std::getline(file, line)) {
        ++lineNo;
        auto cols = splitLine(line);
        expectedCols = cols.size();
        for (size_t i = 0; i + 1 < cols.size(); ++i) data.featureNames.push_back(cols[i]);
    }

    while (std::getline(file, line)) {
        ++lineNo;
        if (trim(line).empty()) continue;  // blank lines are fine
        auto cells = splitLine(line);
        const std::string where = "Line " + std::to_string(lineNo) + ": ";

        if (cells.size() < 2)
            throw std::runtime_error(where + "need at least one feature column and a label column");
        if (expectedCols == 0) expectedCols = cells.size();
        if (cells.size() != expectedCols)
            throw std::runtime_error(where + "malformed row, expected " + std::to_string(expectedCols) +
                                     " columns but found " + std::to_string(cells.size()));

        Vector row;
        for (size_t i = 0; i + 1 < cells.size(); ++i) {
            size_t used = 0;
            double v = 0.0;
            try {
                v = std::stod(cells[i], &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (cells[i].empty() || used != cells[i].size() || !std::isfinite(v))
                throw std::runtime_error(where + "column " + std::to_string(i + 1) +
                                         " is not a valid number: '" + cells[i] + "'");
            row.push_back(v);
        }

        const std::string& label = cells.back();
        if (label.empty()) throw std::runtime_error(where + "missing class label");

        auto it = std::find(data.classNames.begin(), data.classNames.end(), label);
        int id = static_cast<int>(it - data.classNames.begin());
        if (it == data.classNames.end()) data.classNames.push_back(label);

        data.X.push_back(row);
        data.y.push_back(id);
    }

    if (data.X.empty())
        throw std::runtime_error("Dataset is empty: no data rows found in " + path);
    return data;
}

void printHead(const Dataset& data, int n) {
    int rows = std::min<int>(n, static_cast<int>(data.X.size()));
    for (int i = 0; i < rows; ++i) {
        for (double v : data.X[i]) std::cout << v << "\t";
        std::cout << "-> " << data.classNames[data.y[i]] << "\n";
    }
}