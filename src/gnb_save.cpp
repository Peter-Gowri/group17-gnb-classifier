// gnb_save.cpp -- MEMBER 2 (Week 4). Writes a trained GaussianNB to a text file.
//
// File format (one value group per line, numbers written with 17 digits so they come back exactly):
//   GNB-MODEL 1
//   classes <K> features <D>
//   epsilon <e> relative <0|1> effective <e2>
//   counts <K integers>
//   priors <K numbers>
//   means                      <- followed by K lines of D numbers
//   variances                  <- followed by K lines of D numbers
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "group17-gnb/gaussian_nb.h"

void GaussianNB::save(const std::string& path) const {
    if (!fitted_) throw std::logic_error("save: the model is not fitted, nothing to save");
    std::ofstream out(path.c_str());
    if (!out) throw std::runtime_error("save: cannot open '" + path + "' for writing");
    out << std::setprecision(17);

    out << "GNB-MODEL 1\n";
    out << "classes " << numClasses_ << " features " << numFeatures_ << "\n";
    out << "epsilon " << epsilon_ << " relative " << (relative_ ? 1 : 0) << " effective " << effEpsilon_ << "\n";

    out << "counts";
    for (int c = 0; c < numClasses_; ++c) out << " " << counts_[c];
    out << "\n";

    out << "priors";
    for (int c = 0; c < numClasses_; ++c) out << " " << priors_[c];
    out << "\n";

    out << "means\n";
    for (int c = 0; c < numClasses_; ++c) {
        for (int j = 0; j < numFeatures_; ++j) out << (j ? " " : "") << means_[c][j];
        out << "\n";
    }
    out << "variances\n";
    for (int c = 0; c < numClasses_; ++c) {
        for (int j = 0; j < numFeatures_; ++j) out << (j ? " " : "") << variances_[c][j];
        out << "\n";
    }
    out.flush();
    if (!out) throw std::runtime_error("save: writing to '" + path + "' failed");
}