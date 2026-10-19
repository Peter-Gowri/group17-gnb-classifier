// metrics.cpp
#include "group17-gnb/metrics.h"

#include <iomanip>
#include <stdexcept>

ConfusionMatrix confusionMatrix(const Labels& yTrue, const Labels& yPred, int numClasses) {
    if (yTrue.size() != yPred.size()) throw std::invalid_argument("yTrue and yPred size mismatch");
    ConfusionMatrix cm(numClasses, std::vector<int>(numClasses, 0));
    for (size_t i = 0; i < yTrue.size(); ++i) cm[yTrue[i]][yPred[i]]++;
    return cm;
}

double accuracy(const Labels& yTrue, const Labels& yPred) {
    if (yTrue.size() != yPred.size() || yTrue.empty()) throw std::invalid_argument("Bad input sizes");
    int correct = 0;
    for (size_t i = 0; i < yTrue.size(); ++i)
        if (yTrue[i] == yPred[i]) ++correct;
    return static_cast<double>(correct) / static_cast<double>(yTrue.size());
}

std::vector<ClassMetrics> perClassMetrics(const ConfusionMatrix& cm) {
    int k = static_cast<int>(cm.size());
    std::vector<ClassMetrics> out(k);
    for (int c = 0; c < k; ++c) {
        int tp = cm[c][c];
        int predicted = 0, actual = 0;  // column sum, row sum
        for (int r = 0; r < k; ++r) predicted += cm[r][c];
        for (int p = 0; p < k; ++p) actual += cm[c][p];
        ClassMetrics m;
        m.precision = predicted > 0 ? static_cast<double>(tp) / predicted : 0.0;
        m.recall = actual > 0 ? static_cast<double>(tp) / actual : 0.0;
        m.f1 = (m.precision + m.recall) > 0.0 ? 2.0 * m.precision * m.recall / (m.precision + m.recall) : 0.0;
        m.support = actual;
        out[c] = m;
    }
    return out;
}

ClassMetrics macroAverage(const std::vector<ClassMetrics>& m) {
    ClassMetrics avg = {0.0, 0.0, 0.0, 0};
    if (m.empty()) return avg;
    for (size_t i = 0; i < m.size(); ++i) {
        avg.precision += m[i].precision;
        avg.recall += m[i].recall;
        avg.f1 += m[i].f1;
        avg.support += m[i].support;
    }
    avg.precision /= m.size();
    avg.recall /= m.size();
    avg.f1 /= m.size();
    return avg;
}

void printReport(const ConfusionMatrix& cm, const std::vector<ClassMetrics>& m,
                 const std::vector<std::string>& classNames, std::ostream& out) {
    int k = static_cast<int>(cm.size());
    out << "Confusion matrix (rows = true class, columns = predicted class)\n";
    for (int r = 0; r < k; ++r) {
        out << "  " << std::setw(12) << std::left << classNames[r] << std::right;
        for (int c = 0; c < k; ++c) out << std::setw(5) << cm[r][c];
        out << "\n";
    }
    out << "\n  " << std::setw(12) << std::left << "class" << std::right << std::setw(11) << "precision"
        << std::setw(9) << "recall" << std::setw(9) << "f1" << std::setw(9) << "support" << "\n";
    out << std::fixed << std::setprecision(3);
    for (int c = 0; c < k; ++c)
        out << "  " << std::setw(12) << std::left << classNames[c] << std::right << std::setw(11) << m[c].precision
            << std::setw(9) << m[c].recall << std::setw(9) << m[c].f1 << std::setw(9) << m[c].support << "\n";
    ClassMetrics avg = macroAverage(m);
    out << "  " << std::setw(12) << std::left << "macro avg" << std::right << std::setw(11) << avg.precision
        << std::setw(9) << avg.recall << std::setw(9) << avg.f1 << std::setw(9) << avg.support << "\n";
}
