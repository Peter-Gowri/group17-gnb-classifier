// main.cpp --  Week 2: full pipeline  load -> split -> fit -> predict -> report.
// Usage:  gnb_main [csv_path] [test_ratio] [seed]
#include <cstdlib>
#include <iostream>

#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"

int main(int argc, char** argv) {
    std::string path = (argc > 1) ? argv[1] : "examples/data/iris.csv";
    double testRatio = (argc > 2) ? std::atof(argv[2]) : 0.2;
    unsigned seed = (argc > 3) ? static_cast<unsigned>(std::atoi(argv[3])) : 42u;
    try {
        Dataset data = loadCSV(path);
        std::cout << "Loaded " << data.X.size() << " samples, " << data.featureNames.size() << " features, "
                  << data.numClasses() << " classes\n";

        std::pair<Dataset, Dataset> split = trainTestSplit(data, testRatio, seed);
        std::cout << "Train: " << split.first.X.size() << "  Test: " << split.second.X.size() << "  (seed " << seed
                  << ")\n\n";

        GaussianNB model;
        model.fit(split.first.X, split.first.y);
        Labels pred = model.predict(split.second.X);

        ConfusionMatrix cm = confusionMatrix(split.second.y, pred, data.numClasses());
        std::cout << "Accuracy: " << accuracy(split.second.y, pred) << "\n\n";
        printReport(cm, perClassMetrics(cm), data.classNames);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
