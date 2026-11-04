// benchmark.cpp -- PETER GOWRI (Week 5). How long do training and prediction take?
// Usage:  gnb_benchmark [repeats]       (default 5; the median of the repeats is reported)
// Each dataset is copied several times to make it bigger, so we can see how the time grows with the number of rows.
// The numbers depend on the computer; use them to compare sizes with each other, not as absolute values.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"

#ifndef DATA_DIR
#define DATA_DIR "examples/data"
#endif

typedef std::chrono::steady_clock Clock;

static double millisSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// the dataset repeated 'times' times (the labels are repeated too)
static Dataset enlarge(const Dataset& d, int times) {
    Dataset big = d;
    big.X.clear();
    big.y.clear();
    for (int t = 0; t < times; ++t)
        for (size_t i = 0; i < d.X.size(); ++i) {
            big.X.push_back(d.X[i]);
            big.y.push_back(d.y[i]);
        }
    return big;
}

int main(int argc, char** argv) {
    int repeats = argc > 1 ? std::atoi(argv[1]) : 5;
    if (repeats < 1) repeats = 1;
    const char* files[3] = {"iris.csv", "wine.csv", "breast_cancer.csv"};
    const int factors[4] = {1, 10, 100, 1000};

    std::cout << "Median of " << repeats << " runs, times in milliseconds\n\n";
    std::cout << std::left << std::setw(20) << "dataset" << std::right << std::setw(10) << "rows" << std::setw(10) << "features"
              << std::setw(14) << "fit (ms)" << std::setw(18) << "predict all (ms)" << std::setw(18) << "per sample (us)" << "\n";
    double sink = 0.0;  // keeps the compiler from removing the work
    for (int f = 0; f < 3; ++f) {
        Dataset base = loadCSV(std::string(DATA_DIR) + "/" + files[f]);
        for (int k = 0; k < 4; ++k) {
            Dataset d = enlarge(base, factors[k]);
            std::vector<double> fitTimes, predTimes;
            for (int r = 0; r < repeats; ++r) {
                GaussianNB model(1e-9, true);
                Clock::time_point t0 = Clock::now();
                model.fit(d.X, d.y);
                fitTimes.push_back(millisSince(t0));
                t0 = Clock::now();
                Labels p = model.predict(d.X);
                predTimes.push_back(millisSince(t0));
                sink += p[0];
            }
            double fitMs = median(fitTimes), predMs = median(predTimes);
            std::cout << std::left << std::setw(20) << files[f] << std::right << std::setw(10) << d.X.size() << std::setw(10)
                      << d.X[0].size() << std::fixed << std::setprecision(3) << std::setw(14) << fitMs << std::setw(18) << predMs
                      << std::setw(18) << 1000.0 * predMs / static_cast<double>(d.X.size()) << "\n";
        }
    }
    if (sink < 0) std::cout << sink;  // never true
    return 0;
}
