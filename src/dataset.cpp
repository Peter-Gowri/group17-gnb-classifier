// dataset.cpp -- MEMBER 1
#include "group17-gnb/dataset.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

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
    return out;
}

Dataset loadCSV(const std::string& path, bool hasHeader) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    Dataset data;
    std::string line;

    if (hasHeader && std::getline(file, line)) {
        auto cols = splitLine(line);
        for (size_t i = 0; i + 1 < cols.size(); ++i) data.featureNames.push_back(cols[i]);
    }

    while (std::getline(file, line)) {
        if (trim(line).empty()) continue;
        auto cells = splitLine(line);
        if (cells.size() < 2) continue;

        Vector row;
        bool ok = true;
        for (size_t i = 0; i + 1 < cells.size(); ++i) {
            try {
                size_t used = 0;
                double v = std::stod(cells[i], &used);
                if (used != cells[i].size()) ok = false;  // e.g. "3.4abc"
                row.push_back(v);
            } catch (...) {
                ok = false;  // empty or non-numeric -> missing value
            }
            if (!ok) break;
        }
        const std::string& label = cells.back();
        if (!ok || label.empty()) continue;  // skip rows with missing values

        auto it = std::find(data.classNames.begin(), data.classNames.end(), label);
        int id = static_cast<int>(it - data.classNames.begin());
        if (it == data.classNames.end()) data.classNames.push_back(label);

        data.X.push_back(row);
        data.y.push_back(id);
    }
    return data;
}

void printHead(const Dataset& data, int n) {
    int rows = std::min<int>(n, static_cast<int>(data.X.size()));
    for (int i = 0; i < rows; ++i) {
        for (double v : data.X[i]) std::cout << v << "\t";
        std::cout << "-> " << data.classNames[data.y[i]] << "\n";
    }
}
