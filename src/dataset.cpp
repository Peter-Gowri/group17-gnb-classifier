// dataset.cpp -- MEMBER 1
#include "group17-gnb/dataset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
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

// Excel saves "CSV UTF-8" files with 3 invisible bytes at the start. They would stick to the first column name.
static void stripBOM(std::string& s) {
    if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF && static_cast<unsigned char>(s[1]) == 0xBB &&
        static_cast<unsigned char>(s[2]) == 0xBF)
        s.erase(0, 3);
}

Dataset loadCSV(const std::string& path, bool hasHeader) {
    std::ifstream file(path.c_str());
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    Dataset data;
    std::string line;
    bool firstLine = true;
    bool haveExpected = false;
    size_t expectedFeatures = 0;

    while (std::getline(file, line)) {
        if (firstLine) stripBOM(line);
        bool isHeader = firstLine && hasHeader;
        firstLine = false;
        if (trim(line).empty()) continue;

        std::vector<std::string> cells = splitLine(line);
        if (isHeader) {
            for (size_t i = 0; i + 1 < cells.size(); ++i) data.featureNames.push_back(cells[i]);
            if (cells.size() >= 2) {
                expectedFeatures = cells.size() - 1;
                haveExpected = true;
            }
            continue;
        }
        if (cells.size() < 2) continue;
        if (haveExpected && cells.size() - 1 != expectedFeatures) continue;  // ragged row

        Vector row;
        bool ok = true;
        for (size_t i = 0; i + 1 < cells.size() && ok; ++i) {
            try {
                size_t used = 0;
                double v = std::stod(cells[i], &used);
                if (used != cells[i].size() || std::isnan(v) || std::isinf(v)) ok = false;  // "3.4abc", "nan", "inf"
                row.push_back(v);
            } catch (...) {
                ok = false;  // empty or non-numeric -> missing value
            }
        }
        const std::string& label = cells.back();
        if (!ok || label.empty()) continue;  // skip rows with missing values

        if (!haveExpected) {
            expectedFeatures = cells.size() - 1;
            haveExpected = true;
        }
        std::vector<std::string>::iterator it = std::find(data.classNames.begin(), data.classNames.end(), label);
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
        for (size_t j = 0; j < data.X[i].size(); ++j) std::cout << data.X[i][j] << "\t";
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

std::vector<std::pair<Dataset, Dataset> > kFoldSplit(const Dataset& data, int k, unsigned seed) {
    if (data.X.empty() || data.X.size() != data.y.size())
        throw std::invalid_argument("Dataset is empty or X and y sizes differ");
    if (k < 2 || static_cast<size_t>(k) > data.X.size())
        throw std::invalid_argument("kFoldSplit: k must be between 2 and the number of samples");

    // 1. Group row numbers by class and shuffle each class
    std::vector<std::vector<size_t> > byClass(data.numClasses());
    for (size_t i = 0; i < data.y.size(); ++i) byClass[data.y[i]].push_back(i);
    std::mt19937 rng(seed);

    // 2. Deal the rows out to the folds like cards. The counter keeps going from one class to the next,
    //    so every class AND the whole data set are spread evenly (fold sizes differ by at most 1).
    std::vector<int> foldOf(data.X.size(), 0);
    int next = 0;
    for (size_t c = 0; c < byClass.size(); ++c) {
        std::shuffle(byClass[c].begin(), byClass[c].end(), rng);
        for (size_t i = 0; i < byClass[c].size(); ++i) {
            foldOf[byClass[c][i]] = next;
            next = (next + 1) % k;
        }
    }

    // 3. Visit the rows in random order so the classes are mixed inside each fold
    std::vector<size_t> order(data.X.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);

    // 4. Fold f: rows dealt to f are the test set, all other rows are the training set
    std::vector<std::pair<Dataset, Dataset> > folds(k);
    for (int f = 0; f < k; ++f) {
        Dataset& train = folds[f].first;
        Dataset& test = folds[f].second;
        train.classNames = test.classNames = data.classNames;
        train.featureNames = test.featureNames = data.featureNames;
        for (size_t o = 0; o < order.size(); ++o) {
            size_t i = order[o];
            Dataset& target = (foldOf[i] == f) ? test : train;
            target.X.push_back(data.X[i]);
            target.y.push_back(data.y[i]);
        }
    }
    return folds;
}
