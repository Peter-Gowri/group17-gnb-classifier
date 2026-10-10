#include "group17-gnb/split.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>

SplitIndices stratifiedSplitIndices(const std::vector<int>& labels,
                                    double testRatio, unsigned int seed) {
    if (labels.empty())
        throw std::invalid_argument("split: labels are empty");
    if (!(testRatio > 0.0 && testRatio < 1.0))
        throw std::invalid_argument("split: testRatio must be between 0 and 1");

    std::map<int, std::vector<std::size_t>> byClass;
    for (std::size_t i = 0; i < labels.size(); ++i)
        byClass[labels[i]].push_back(i);

    std::mt19937 rng(seed);
    SplitIndices out;

    for (auto& entry : byClass) {
        std::vector<std::size_t>& idx = entry.second;
        std::shuffle(idx.begin(), idx.end(), rng);

        const std::size_t n = idx.size();
        std::size_t nTest = static_cast<std::size_t>(std::lround(n * testRatio));
        if (n < 2) {
            nTest = 0;
        } else {
            nTest = std::max<std::size_t>(nTest, 1);
            nTest = std::min<std::size_t>(nTest, n - 1);
        }
        out.test.insert(out.test.end(), idx.begin(), idx.begin() + nTest);
        out.train.insert(out.train.end(), idx.begin() + nTest, idx.end());
    }
    return out;
}