#ifndef GROUP17_GNB_SPLIT_H
#define GROUP17_GNB_SPLIT_H

#include <cstddef>
#include <vector>

struct SplitIndices {
    std::vector<std::size_t> train;
    std::vector<std::size_t> test;
};

// Stratified split: groups rows by class, shuffles each class with
// std::mt19937(seed), then sends round(classSize * testRatio) rows of
// each class to the test set. testRatio must be between 0 and 1.
SplitIndices stratifiedSplitIndices(const std::vector<int>& labels,
                                    double testRatio = 0.2,
                                    unsigned int seed = 42);

// Picks rows by index, e.g. selectRows(data.X, split.train)
template <typename T>
std::vector<T> selectRows(const std::vector<T>& v,
                          const std::vector<std::size_t>& idx) {
    std::vector<T> out;
    out.reserve(idx.size());
    for (std::size_t i : idx) out.push_back(v.at(i));
    return out;
}

#endif