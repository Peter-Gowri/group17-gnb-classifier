// demo.cpp -- Martha
// A demonstration that needs NO command-line arguments: just run it.
// It trains the classifier on Iris, Wine and Breast Cancer, shows every prediction on the test samples,
// predicts a few new flowers, and writes everything also to the file demo_output.txt.
//
// Build and run (from the repository folder):   see run_demo.bat (Windows) or run_demo.sh (Linux / macOS)
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"

#ifndef DATA_DIR
#define DATA_DIR "examples/data"
#endif

// Train on 80% of the file, then show the prediction for EVERY test sample.
static void demoDataset(std::ostream& out, const std::string& title, const std::string& file) {
    Dataset data = loadCSV(std::string(DATA_DIR) + "/" + file);
    out << "==================================================================\n";
    out << title << "  (" << data.X.size() << " samples, " << data.featureNames.size() << " features, "
        << data.numClasses() << " classes)\n";
    out << "==================================================================\n";

    std::pair<Dataset, Dataset> split = trainTestSplit(data, 0.2, 42);
    const Dataset& train = split.first;
    const Dataset& test = split.second;
    out << "Training samples: " << train.X.size() << "   Test samples: " << test.X.size() << "   (seed 42)\n\n";

    GaussianNB model(1e-9, true);  // same smoothing rule as scikit-learn
    model.fit(train.X, train.y);
    Labels pred = model.predict(test.X);

    out << "Predictions on the test samples (the model has never seen these):\n";
    out << std::left << std::setw(8) << "sample" << std::setw(18) << "true class" << std::setw(18) << "predicted class"
        << std::setw(12) << "confidence" << "result\n";
    out << std::fixed << std::setprecision(4);
    int correct = 0;
    for (size_t i = 0; i < test.X.size(); ++i) {
        Vector p = model.predictProba(test.X[i]);
        bool ok = pred[i] == test.y[i];
        correct += ok ? 1 : 0;
        out << std::left << std::setw(8) << (i + 1) << std::setw(18) << data.classNames[test.y[i]] << std::setw(18)
            << data.classNames[pred[i]] << std::setw(12) << p[pred[i]] << (ok ? "correct" : "WRONG") << "\n";
    }
    out << "\nCorrect: " << correct << " of " << test.X.size() << "   Accuracy: " << accuracy(test.y, pred) << "\n\n";

    ConfusionMatrix cm = confusionMatrix(test.y, pred, data.numClasses());
    out << "Confusion matrix (rows = true class, columns = predicted class):\n";
    for (size_t a = 0; a < cm.size(); ++a) {
        out << "  " << std::left << std::setw(16) << data.classNames[a] << std::right;
        for (size_t b = 0; b < cm.size(); ++b) out << std::setw(5) << cm[a][b];
        out << "\n";
    }
    out << "\n";
}

// Classify some new flowers typed directly into the program (trained on all 150 Iris rows).
static void demoNewFlowers(std::ostream& out) {
    Dataset iris = loadCSV(std::string(DATA_DIR) + "/iris.csv");
    GaussianNB model(1e-9, true);
    model.fit(iris.X, iris.y);

    out << "==================================================================\n";
    out << "New flowers (trained on all 150 Iris samples)\n";
    out << "==================================================================\n";
    out << "Measurements: sepal length, sepal width, petal length, petal width\n\n";

    const double flowers[4][4] = {{5.1, 3.5, 1.4, 0.2}, {6.5, 3.0, 5.5, 2.0}, {5.9, 3.0, 5.1, 1.8}, {6.0, 2.8, 4.3, 1.3}};
    out << std::fixed << std::setprecision(4);
    for (int f = 0; f < 4; ++f) {
        Vector x(flowers[f], flowers[f] + 4);
        Vector p = model.predictProba(x);
        int c = model.predict(x);
        out << "Flower " << (f + 1) << ": " << x[0] << ", " << x[1] << ", " << x[2] << ", " << x[3] << "\n";
        out << "  Predicted class: " << iris.classNames[c] << "\n";
        for (size_t k = 0; k < p.size(); ++k) out << "    " << std::left << std::setw(16) << iris.classNames[k] << p[k] << "\n";
        out << "\n";
    }
}

int main() {
    try {
        std::ostringstream out;
        out << "Group 17 -- Gaussian Naive Bayes classifier, demonstration\n\n";
        demoDataset(out, "IRIS", "iris.csv");
        demoDataset(out, "WINE", "wine.csv");
        demoDataset(out, "BREAST CANCER", "breast_cancer.csv");
        demoNewFlowers(out);

        std::cout << out.str();
        std::ofstream file("demo_output.txt");
        if (file) {
            file << out.str();
            std::cout << "(This output was also saved in the file demo_output.txt)\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
