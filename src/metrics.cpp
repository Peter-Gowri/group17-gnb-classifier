// metrics.cpp -- MEMBER 4
#include "group17-gnb/metrics.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>

ConfusionMatrix confusionMatrix(const Labels& yTrue, const Labels& yPred, int numClasses) {
    if (yTrue.size() != yPred.size()) throw std::invalid_argument("yTrue and yPred size mismatch");
    ConfusionMatrix cm(numClasses, std::vector<int>(numClasses, 0));
    for (size_t i = 0; i < yTrue.size(); ++i) {
        if (yTrue[i] < 0 || yTrue[i] >= numClasses || yPred[i] < 0 || yPred[i] >= numClasses)
            throw std::out_of_range("confusionMatrix: class id outside 0..numClasses-1");
        cm[yTrue[i]][yPred[i]]++;
    }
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

ClassMetrics weightedAverage(const std::vector<ClassMetrics>& m) {
    ClassMetrics avg = {0.0, 0.0, 0.0, 0};
    int total = 0;
    for (size_t i = 0; i < m.size(); ++i) total += m[i].support;
    if (total == 0) return avg;
    for (size_t i = 0; i < m.size(); ++i) {
        double w = static_cast<double>(m[i].support) / total;  // a class with more samples counts for more
        avg.precision += w * m[i].precision;
        avg.recall += w * m[i].recall;
        avg.f1 += w * m[i].f1;
    }
    avg.support = total;
    return avg;
}

Summary summarize(const std::vector<double>& values) {
    if (values.empty()) throw std::invalid_argument("summarize: no values");
    Summary s = {0.0, 0.0};
    for (size_t i = 0; i < values.size(); ++i) s.mean += values[i];
    s.mean /= static_cast<double>(values.size());
    if (values.size() > 1) {
        double sq = 0.0;
        for (size_t i = 0; i < values.size(); ++i) sq += (values[i] - s.mean) * (values[i] - s.mean);
        s.stddev = std::sqrt(sq / static_cast<double>(values.size() - 1));
    }
    return s;
}

// ---------------- Week 4 ----------------
static int totalOf(const ConfusionMatrix& cm) {
    int n = 0;
    for (size_t r = 0; r < cm.size(); ++r)
        for (size_t c = 0; c < cm[r].size(); ++c) n += cm[r][c];
    return n;
}

double balancedAccuracy(const ConfusionMatrix& cm) {
    double sum = 0.0;
    int used = 0;
    for (size_t c = 0; c < cm.size(); ++c) {
        int actual = 0;
        for (size_t p = 0; p < cm[c].size(); ++p) actual += cm[c][p];
        if (actual == 0) continue;  // class never occurs: ignore it
        sum += static_cast<double>(cm[c][c]) / actual;
        ++used;
    }
    if (used == 0) throw std::invalid_argument("balancedAccuracy: empty confusion matrix");
    return sum / used;
}

double cohenKappa(const ConfusionMatrix& cm) {
    int n = totalOf(cm);
    if (n == 0) throw std::invalid_argument("cohenKappa: empty confusion matrix");
    double nn = static_cast<double>(n);
    double correct = 0.0, chance = 0.0;
    for (size_t c = 0; c < cm.size(); ++c) {
        double rowSum = 0.0, colSum = 0.0;
        for (size_t k = 0; k < cm.size(); ++k) {
            rowSum += cm[c][k];
            colSum += cm[k][c];
        }
        correct += cm[c][c];
        chance += rowSum * colSum;
    }
    double po = correct / nn;
    double pe = chance / (nn * nn);
    if (1.0 - pe < 1e-15) return po >= 1.0 - 1e-15 ? 1.0 : 0.0;
    return (po - pe) / (1.0 - pe);
}

void printConfusionMatrix(const ConfusionMatrix& cm, const std::vector<std::string>& classNames, std::ostream& out) {
    size_t k = cm.size();
    size_t width = 8;
    for (size_t i = 0; i < classNames.size(); ++i) width = std::max(width, classNames[i].size() + 1);
    out << "Confusion matrix (rows = true class, columns = predicted class)\n";
    out << std::setw(static_cast<int>(width)) << " ";
    for (size_t c = 0; c < k; ++c)
        out << std::setw(static_cast<int>(width)) << (c < classNames.size() ? classNames[c] : std::to_string(c));
    out << "\n";
    for (size_t r = 0; r < k; ++r) {
        out << std::setw(static_cast<int>(width)) << (r < classNames.size() ? classNames[r] : std::to_string(r));
        for (size_t c = 0; c < k; ++c) out << std::setw(static_cast<int>(width)) << cm[r][c];
        out << "\n";
    }
}

// ---------------- Week 5 ----------------
double binaryRocAuc(const Labels& yTrue, const Vector& score) {
    if (yTrue.size() != score.size() || yTrue.empty()) throw std::invalid_argument("binaryRocAuc: bad input sizes");
    size_t n = yTrue.size();
    double nPos = 0.0, nNeg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (yTrue[i] == 1) nPos += 1.0;
        else if (yTrue[i] == 0) nNeg += 1.0;
        else throw std::invalid_argument("binaryRocAuc: labels must be 0 or 1");
    }
    if (nPos == 0.0 || nNeg == 0.0) throw std::invalid_argument("binaryRocAuc: both classes must occur");

    // rank the scores (1 = smallest); equal scores share the average of their ranks
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&score](size_t a, size_t b) { return score[a] < score[b]; });
    double rankSumPos = 0.0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && score[order[j + 1]] == score[order[i]]) ++j;
        double avgRank = (static_cast<double>(i + 1) + static_cast<double>(j + 1)) / 2.0;
        for (size_t k = i; k <= j; ++k)
            if (yTrue[order[k]] == 1) rankSumPos += avgRank;
        i = j + 1;
    }
    return (rankSumPos - nPos * (nPos + 1.0) / 2.0) / (nPos * nNeg);
}

void printFullReport(const ConfusionMatrix& cm, const std::vector<std::string>& classNames, std::ostream& out) {
    int n = totalOf(cm);
    if (n == 0) throw std::invalid_argument("printFullReport: empty confusion matrix");
    int correct = 0;
    for (size_t c = 0; c < cm.size(); ++c) correct += cm[c][c];
    out << std::fixed << std::setprecision(4);
    out << "Samples: " << n << "\n";
    out << "Accuracy:          " << static_cast<double>(correct) / n << "\n";
    out << "Balanced accuracy: " << balancedAccuracy(cm) << "\n";
    out << "Cohen's kappa:     " << cohenKappa(cm) << "\n\n";
    out.unsetf(std::ios::floatfield);
    printReport(cm, perClassMetrics(cm), classNames, out);
    ClassMetrics w = weightedAverage(perClassMetrics(cm));
    out << std::fixed << std::setprecision(3);
    out << "  " << std::setw(12) << std::left << "weighted avg" << std::right << std::setw(11) << w.precision << std::setw(9)
        << w.recall << std::setw(9) << w.f1 << std::setw(9) << w.support << "\n";
    out.unsetf(std::ios::floatfield);
}
