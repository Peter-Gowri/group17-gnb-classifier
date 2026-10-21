// main.cpp -- MEMBER 7. Full pipeline: load -> split -> fit -> predict -> report.
// Usage:
//   gnb_main [csv] [test_ratio] [seed]     one train/test split (default 0.2 and 42)
//   gnb_main [csv] --cv K [seed]           K-fold cross-validation
//   gnb_main [csv] --runs N [test_ratio]   N different random splits (seeds 1..N)
// Add --smooth to use scikit-learn style relative variance smoothing.
#include <cstdlib>
#include <iostream>

#include "group17-gnb/dataset.h"
#include "group17-gnb/evaluation.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"

int main(int argc, char** argv) {
    std::vector<std::string> pos;  // arguments that are not flags
    int cvK = 0, runs = 0;
    bool smooth = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cv" && i + 1 < argc) cvK = std::atoi(argv[++i]);
        else if (a == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (a == "--smooth") smooth = true;
        else pos.push_back(a);
    }
    std::string path = pos.size() > 0 ? pos[0] : "examples/data/iris.csv";
    double testRatio = pos.size() > 1 ? std::atof(pos[1].c_str()) : 0.2;
    unsigned seed = pos.size() > 2 ? static_cast<unsigned>(std::atoi(pos[2].c_str())) : 42u;
    if (cvK > 0 && pos.size() > 1) seed = static_cast<unsigned>(std::atoi(pos[1].c_str()));  // --cv K [seed]

    try {
        Dataset data = loadCSV(path);
        std::cout << "Loaded " << data.X.size() << " samples, " << data.featureNames.size() << " features, "
                  << data.numClasses() << " classes\n\n";

        if (cvK > 0) {
            printEvalResult(crossValidate(data, cvK, seed, 1e-9, smooth),
                            std::to_string(cvK) + "-fold cross-validation (seed " + std::to_string(seed) + ")",
                            data.classNames);
        } else if (runs > 0) {
            printEvalResult(repeatedHoldout(data, runs, testRatio, 1, 1e-9, smooth),
                            std::to_string(runs) + " random splits, test ratio " + std::to_string(testRatio),
                            data.classNames);
        } else {
            std::pair<Dataset, Dataset> split = trainTestSplit(data, testRatio, seed);
            std::cout << "Train: " << split.first.X.size() << "  Test: " << split.second.X.size() << "  (seed " << seed
                      << ")\n\n";
            GaussianNB model(1e-9, smooth);
            model.fit(split.first.X, split.first.y);
            Labels pred = model.predict(split.second.X);

            ConfusionMatrix cm = confusionMatrix(split.second.y, pred, data.numClasses());
            std::cout << "Accuracy: " << accuracy(split.second.y, pred) << "\n\n";
            printReport(cm, perClassMetrics(cm), data.classNames);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
