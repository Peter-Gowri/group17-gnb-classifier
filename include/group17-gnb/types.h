// types.h -- MEMBER 7. Shared types used by everyone. Do not change without telling the group.
#pragma once
#include <string>
#include <vector>

using Vector = std::vector<double>;  // one sample, or one column
using Matrix = std::vector<Vector>;  // Matrix[i][j] = sample i, feature j
using Labels = std::vector<int>;     // class ids: 0, 1, 2, ...

struct Dataset {
    Matrix X;
    Labels y;
    std::vector<std::string> classNames;    // classNames[id] = label text
    std::vector<std::string> featureNames;
    int numClasses() const { return static_cast<int>(classNames.size()); }
};
