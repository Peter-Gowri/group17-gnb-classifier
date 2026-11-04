// evaluation.cpp -- PETER GOWRI(Weeks 3 and 5)
#include "group17-gnb/evaluation.h"

#include <iomanip>
#include <stdexcept>

#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"

// Train on 'train', test on 'test', and record the numbers in r.
static void addRun(EvalResult& r, const Dataset& train, const Dataset& test, int numClasses, double eps, bool rel) {
    GaussianNB model(eps, rel);
    model.fit(train.X, train.y);
    Labels pred = model.predict(test.X);

    ConfusionMatrix cm = confusionMatrix(test.y, pred, numClasses);
    r.accuracies.push_back(accuracy(test.y, pred));
    r.macroF1s.push_back(macroAverage(perClassMetrics(cm)).f1);
    for (int a = 0; a < numClasses; ++a)
        for (int b = 0; b < numClasses; ++b) r.totalCm[a][b] += cm[a][b];
}

static EvalResult startResult(int numClasses) {
    EvalResult r;
    r.totalCm = ConfusionMatrix(numClasses, std::vector<int>(numClasses, 0));
    r.accuracy.mean = r.accuracy.stddev = r.macroF1.mean = r.macroF1.stddev = 0.0;
    return r;
}

static void finishResult(EvalResult& r) {
    r.accuracy = summarize(r.accuracies);
    r.macroF1 = summarize(r.macroF1s);
}

EvalResult crossValidate(const Dataset& data, int k, unsigned seed, double epsilon, bool relativeSmoothing) {
    std::vector<std::pair<Dataset, Dataset> > folds = kFoldSplit(data, k, seed);  // throws on a bad k
    EvalResult r = startResult(data.numClasses());
    for (size_t f = 0; f < folds.size(); ++f)
        addRun(r, folds[f].first, folds[f].second, data.numClasses(), epsilon, relativeSmoothing);
    finishResult(r);
    return r;
}

EvalResult repeatedHoldout(const Dataset& data, int runs, double testRatio, unsigned firstSeed, double epsilon,
                           bool relativeSmoothing) {
    if (runs < 1) throw std::invalid_argument("repeatedHoldout: runs must be at least 1");
    EvalResult r = startResult(data.numClasses());
    for (int i = 0; i < runs; ++i) {
        std::pair<Dataset, Dataset> s = trainTestSplit(data, testRatio, firstSeed + static_cast<unsigned>(i));
        addRun(r, s.first, s.second, data.numClasses(), epsilon, relativeSmoothing);
    }
    finishResult(r);
    return r;
}

void printEvalResult(const EvalResult& r, const std::string& title, const std::vector<std::string>& classNames,
                     std::ostream& out) {
    out << title << "\n";
    out << "  " << std::setw(6) << "run" << std::setw(11) << "accuracy" << std::setw(11) << "macro F1" << "\n";
    out << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < r.accuracies.size(); ++i)
        out << "  " << std::setw(6) << (i + 1) << std::setw(11) << r.accuracies[i] << std::setw(11) << r.macroF1s[i] << "\n";
    out << "  " << std::setw(6) << "mean" << std::setw(11) << r.accuracy.mean << std::setw(11) << r.macroF1.mean << "\n";
    out << "  " << std::setw(6) << "std" << std::setw(11) << r.accuracy.stddev << std::setw(11) << r.macroF1.stddev << "\n\n";

    out << "Confusion matrix, all test sets added together (rows = true class, columns = predicted class)\n";
    for (size_t a = 0; a < r.totalCm.size(); ++a) {
        out << "  " << std::setw(12) << std::left << classNames[a] << std::right;
        for (size_t b = 0; b < r.totalCm.size(); ++b) out << std::setw(6) << r.totalCm[a][b];
        out << "\n";
    }
}

// ---------------- Week 5 ----------------
Vector binaryScores(const GaussianNB& model, const Matrix& X) {
    if (model.numClasses() != 2) throw std::invalid_argument("binaryScores: the model must have exactly two classes");
    Vector s(X.size(), 0.0);
    for (size_t i = 0; i < X.size(); ++i) {
        Vector lp = model.logPosteriors(X[i]);
        s[i] = lp[1] - lp[0];
    }
    return s;
}
