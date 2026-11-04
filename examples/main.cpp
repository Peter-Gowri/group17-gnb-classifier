// main.cpp -- PETER GOWRI  Full pipeline: load -> split -> fit -> predict -> report.
// Usage:
//   gnb_main [csv] [test_ratio] [seed]     one train/test split (default 0.2 and 42)
//   gnb_main [csv] --cv K [seed]           K-fold cross-validation
//   gnb_main [csv] --runs N [test_ratio]   N different random splits (seeds 1..N)
// Add --smooth to use scikit-learn style relative variance smoothing.
// Week 4 options:
//   gnb_main [csv] --summary               describe the dataset (rows, class balance, min/max/mean/std) and stop
//   gnb_main [csv] [ratio] [seed] --save F train on the training part, then save the model to file F
//   gnb_main [csv] --load F                load the model in F and test it on every row of the csv (no training)
// Week 5 options:
//   gnb_main [csv] --metrics               train and test on ALL rows and print one machine-readable line:
//                                          accuracy,balanced_accuracy,kappa,macro_f1,auc   (auc is NA unless 2 classes)
//   add --full                             use the complete report (accuracy, balanced accuracy, kappa, tables) 
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "group17-gnb/dataset.h"
#include "group17-gnb/evaluation.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"

int main(int argc, char** argv) {
    std::vector<std::string> pos;  // arguments that are not flags
    int cvK = 0, runs = 0;
    bool smooth = false, summary = false, metrics = false, full = false;
    std::string savePath, loadPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cv" && i + 1 < argc) cvK = std::atoi(argv[++i]);
        else if (a == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (a == "--smooth") smooth = true;
        else if (a == "--summary") summary = true;
        else if (a == "--metrics") metrics = true;
        else if (a == "--full") full = true;
        else if (a == "--save" && i + 1 < argc) savePath = argv[++i];
        else if (a == "--load" && i + 1 < argc) loadPath = argv[++i];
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

        if (summary) {
            printSummary(data);
            return 0;
        }

        if (metrics) {
            GaussianNB model(1e-9, true);  // same smoothing as scikit-learn, so the numbers can be compared
            model.fit(data.X, data.y);
            Labels pred = model.predict(data.X);
            ConfusionMatrix cm = confusionMatrix(data.y, pred, data.numClasses());
            std::cout.precision(15);
            std::cout << "METRICS," << accuracy(data.y, pred) << "," << balancedAccuracy(cm) << "," << cohenKappa(cm) << ","
                      << macroAverage(perClassMetrics(cm)).f1 << ",";
            if (data.numClasses() == 2) std::cout << binaryRocAuc(data.y, binaryScores(model, data.X)) << "\n";
            else std::cout << "NA\n";
            return 0;
        }

        if (!loadPath.empty()) {
            GaussianNB model;
            model.load(loadPath);
            if (model.numFeatures() != static_cast<int>(data.X[0].size()))
                throw std::runtime_error("the model expects " + std::to_string(model.numFeatures()) +
                                         " features but the csv has " + std::to_string(data.X[0].size()));
            if (model.numClasses() != data.numClasses())
                throw std::runtime_error("the model has " + std::to_string(model.numClasses()) + " classes but the csv has " +
                                         std::to_string(data.numClasses()));
            Labels pred = model.predict(data.X);
            ConfusionMatrix cm = confusionMatrix(data.y, pred, data.numClasses());
            std::cout << "Loaded model from " << loadPath << ", tested on all " << data.X.size() << " rows\n\n";
            std::cout << "Accuracy: " << accuracy(data.y, pred) << "\n";
            std::cout << "Balanced accuracy: " << balancedAccuracy(cm) << "   Cohen's kappa: " << cohenKappa(cm) << "\n\n";
            printReport(cm, perClassMetrics(cm), data.classNames);
        } else if (cvK > 0) {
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
            std::cout << "Accuracy: " << accuracy(split.second.y, pred) << "\n";
            std::cout << "Balanced accuracy: " << balancedAccuracy(cm) << "   Cohen's kappa: " << cohenKappa(cm) << "\n\n";
            if (full) printFullReport(cm, data.classNames);
            else printReport(cm, perClassMetrics(cm), data.classNames);
            if (data.numClasses() == 2)
                std::cout << "\nROC AUC: " << binaryRocAuc(split.second.y, binaryScores(model, split.second.X)) << "\n";
            if (!savePath.empty()) {
                model.save(savePath);
                std::cout << "\nModel saved to " << savePath << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
