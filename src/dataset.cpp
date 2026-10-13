// dataset.cpp -- MEMBER 1
#include "group17-gnb/dataset.h"

#include <algorithm>
#include <cmath>
#include <random>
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

std::pair<Dataset, Dataset> trainTestSplit(const Dataset& data, double testRatio, unsigned seed) {
    if (testRatio <= 0.0 || testRatio >= 1.0) throw std::invalid_argument("testRatio must be between 0 and 1");
    if (data.X.empty() || data.X.size() != data.y.size())
        throw std::invalid_argument("Dataset is empty or X and y sizes differ");

    // 1. Group row numbers by class
    std::vector<std::vector<size_t> > byClass(data.numClasses());
    for (size_t i = 0; i < data.y.size(); ++i) byClass[data.y[i]].push_back(i);

    // 2. Shuffle each class, send the first part to test and the rest to train
    std::mt19937 rng(seed);
    std::vector<size_t> trainIdx, testIdx;
    for (size_t c = 0; c < byClass.size(); ++c) {
        std::vector<size_t>& idx = byClass[c];
        std::shuffle(idx.begin(), idx.end(), rng);
        size_t nTest = 0;
        if (idx.size() >= 2) {
            nTest = static_cast<size_t>(std::lround(static_cast<double>(idx.size()) * testRatio));
            nTest = std::max<size_t>(1, std::min<size_t>(nTest, idx.size() - 1));  // keep >=1 in each part
        }
        for (size_t k = 0; k < idx.size(); ++k) (k < nTest ? testIdx : trainIdx).push_back(idx[k]);
    }

    // 3. Mix the classes together again
    std::shuffle(trainIdx.begin(), trainIdx.end(), rng);
    std::shuffle(testIdx.begin(), testIdx.end(), rng);

    // 4. Build the two datasets
    Dataset train, test;
    train.classNames = test.classNames = data.classNames;
    train.featureNames = test.featureNames = data.featureNames;
    for (size_t k = 0; k < trainIdx.size(); ++k) {
        train.X.push_back(data.X[trainIdx[k]]);
        train.y.push_back(data.y[trainIdx[k]]);
    }
    for (size_t k = 0; k < testIdx.size(); ++k) {
        test.X.push_back(data.X[testIdx[k]]);
        test.y.push_back(data.y[testIdx[k]]);
    }
    return std::make_pair(train, test);
}
