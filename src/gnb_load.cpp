// gnb_load.cpp -- MEMBER 3 (Week 4). Reads a model written by GaussianNB::save (format: see src/gnb_save.cpp).
// Everything is read into temporary variables and checked first, so a damaged file never leaves
// the model half-loaded.
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "group17-gnb/gaussian_nb.h"

namespace {
[[noreturn]] void bad(const std::string& path, const std::string& why) {
    throw std::runtime_error("load: '" + path + "' is not a valid model file (" + why + ")");
}

void expectWord(std::istream& in, const char* word, const std::string& path) {
    std::string w;
    if (!(in >> w) || w != word) bad(path, std::string("expected '") + word + "'");
}

void readMatrix(std::istream& in, Matrix& m, int rows, int cols, bool positive, const std::string& path) {
    m.assign(rows, Vector(cols, 0.0));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            double v;
            if (!(in >> v) || !std::isfinite(v)) bad(path, "missing or non-numeric value");
            if (positive && v <= 0.0) bad(path, "variance must be positive");
            m[r][c] = v;
        }
}
}  // namespace

void GaussianNB::load(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) throw std::runtime_error("load: cannot open '" + path + "'");

    std::string magic;
    int version = 0;
    if (!(in >> magic >> version) || magic != "GNB-MODEL") bad(path, "missing GNB-MODEL header");
    if (version != 1) bad(path, "unsupported version");

    int K = 0, D = 0, rel = 0;
    double eps = 0.0, eff = 0.0;
    expectWord(in, "classes", path);
    if (!(in >> K) || K < 1) bad(path, "bad number of classes");
    expectWord(in, "features", path);
    if (!(in >> D) || D < 1) bad(path, "bad number of features");
    expectWord(in, "epsilon", path);
    if (!(in >> eps) || !std::isfinite(eps) || eps < 0.0) bad(path, "bad epsilon");
    expectWord(in, "relative", path);
    if (!(in >> rel) || (rel != 0 && rel != 1)) bad(path, "bad relative flag");
    expectWord(in, "effective", path);
    if (!(in >> eff) || !std::isfinite(eff) || eff < 0.0) bad(path, "bad effective epsilon");

    std::vector<int> counts(K, 0);
    expectWord(in, "counts", path);
    for (int c = 0; c < K; ++c)
        if (!(in >> counts[c]) || counts[c] < 0) bad(path, "bad class count");

    Vector priors(K, 0.0);
    expectWord(in, "priors", path);
    double sum = 0.0;
    for (int c = 0; c < K; ++c) {
        if (!(in >> priors[c]) || !std::isfinite(priors[c]) || priors[c] < 0.0 || priors[c] > 1.0)
            bad(path, "bad prior");
        sum += priors[c];
    }
    if (std::fabs(sum - 1.0) > 1e-6) bad(path, "priors do not add up to 1");

    Matrix means, variances;
    expectWord(in, "means", path);
    readMatrix(in, means, K, D, false, path);
    expectWord(in, "variances", path);
    readMatrix(in, variances, K, D, true, path);

    // everything is valid: now (and only now) change the model
    epsilon_ = eps;
    relative_ = (rel == 1);
    effEpsilon_ = eff;
    numClasses_ = K;
    numFeatures_ = D;
    counts_ = counts;
    priors_ = priors;
    means_ = means;
    variances_ = variances;
    fitted_ = true;
}
