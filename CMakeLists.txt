#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <random>

using namespace std;

// Step 1: Load CSV into raw rows of strings
vector<vector<string>> loadCSV(const string& filename) {
    vector<vector<string>> data;
    ifstream file(filename);
    string line;

    while (getline(file, line)) {
        vector<string> row;
        stringstream ss(line);
        string cell;
        while (getline(ss, cell, ',')) {
            row.push_back(cell);
        }
        data.push_back(row);
    }
    return data;
}

// Step 2: Convert raw string rows into numeric features (X) and labels (y)
void parseData(const vector<vector<string>>& rawData,
               vector<vector<double>>& X,
               vector<int>& y,
               bool hasHeader = true) {
    size_t start = hasHeader ? 1 : 0;

    for (size_t i = start; i < rawData.size(); i++) {
        const vector<string>& row = rawData[i];
        vector<double> features;

        // All columns except the last = features
        for (size_t j = 0; j < row.size() - 1; j++) {
            if (row[j].empty()) {
                features.push_back(-9999); // sentinel for "missing"
            } else {
                features.push_back(stod(row[j]));
            }
        }

        // Last column = label
        int label = stoi(row.back());

        X.push_back(features);
        y.push_back(label);
    }
}

// Step 3: Replace missing values (-9999) with the column's mean
void imputeMissing(vector<vector<double>>& X, double sentinel = -9999) {
    int numFeatures = X[0].size();

    for (int f = 0; f < numFeatures; f++) {
        double sum = 0;
        int count = 0;

        for (auto& row : X) {
            if (row[f] != sentinel) {
                sum += row[f];
                count++;
            }
        }
        double mean = (count > 0) ? sum / count : 0;

        for (auto& row : X) {
            if (row[f] == sentinel) {
                row[f] = mean;
            }
        }
    }
}

// Step 4: Split into training and testing sets
void trainTestSplit(const vector<vector<double>>& X, const vector<int>& y,
                     vector<vector<double>>& X_train, vector<int>& y_train,
                     vector<vector<double>>& X_test, vector<int>& y_test,
                     double testRatio = 0.2, unsigned seed = 42) {
    int n = X.size();
    vector<int> indices(n);
    for (int i = 0; i < n; i++) indices[i] = i;

    mt19937 rng(seed);
    shuffle(indices.begin(), indices.end(), rng);

    int testCount = (int)(n * testRatio);
    for (int i = 0; i < n; i++) {
        int idx = indices[i];
        if (i < testCount) {
            X_test.push_back(X[idx]);
            y_test.push_back(y[idx]);
        } else {
            X_train.push_back(X[idx]);
            y_train.push_back(y[idx]);
        }
    }
}

// Putting it together
int main() {
    // Step A: Load the raw file
    vector<vector<string>> rawData = loadCSV("dataset.csv");

    // Step B: Convert to numbers
    vector<vector<double>> X;
    vector<int> y;
    parseData(rawData, X, y, true); // true = file has a header row

    // Step C: Fix missing values
    imputeMissing(X);

    // Step D: Split into train/test
    vector<vector<double>> X_train, X_test;
    vector<int> y_train, y_test;
    trainTestSplit(X, y, X_train, y_train, X_test, y_test, 0.2);

    cout << "Total rows: " << X.size() << "\n";
    cout << "Training rows: " << X_train.size() << "\n";
    cout << "Testing rows: " << X_test.size() << "\n";

    return 0;
}