// test_split.cpp - unit tests for the stratified train/test split
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include "group17-gnb/split.h"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++failures;                                                \
            std::cerr << "FAIL line " << __LINE__ << ": " #cond "\n";  \
        }                                                              \
    } while (0)

// Iris-shaped labels: 3 classes x 50 rows = 150
static std::vector<int> irisLabels() {
    std::vector<int> l;
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 50; ++i) l.push_back(c);
    return l;
}

// The headline test: 0.2 ratio gives 40 train / 10 test per class
static void testClassBalance() {
    const std::vector<int> labels = irisLabels();
    const SplitIndices s = stratifiedSplitIndices(labels, 0.2, 42);
    CHECK(s.train.size() == 120);
    CHECK(s.test.size() == 30);

    std::map<int, int> train, test;
    for (std::size_t i : s.train) ++train[labels[i]];
    for (std::size_t i : s.test) ++test[labels[i]];
    for (int c = 0; c < 3; ++c) {
        CHECK(train[c] == 40);
        CHECK(test[c] == 10);
    }
}

// No row is lost or duplicated
static void testNoOverlapFullCoverage() {
    const SplitIndices s = stratifiedSplitIndices(irisLabels(), 0.2, 7);
    std::set<std::size_t> all(s.train.begin(), s.train.end());
    all.insert(s.test.begin(), s.test.end());
    CHECK(all.size() == 150);
    CHECK(s.train.size() + s.test.size() == 150);
}

// Seed and ratio are real parameters
static void testSeedAndRatio() {
    const std::vector<int> labels = irisLabels();
    const SplitIndices a = stratifiedSplitIndices(labels, 0.2, 42);
    const SplitIndices b = stratifiedSplitIndices(labels, 0.2, 42);
    const SplitIndices c = stratifiedSplitIndices(labels, 0.2, 43);
    CHECK(a.test == b.test);  // same seed -> same split
    CHECK(a.test != c.test);  // different seed -> different split
    CHECK(stratifiedSplitIndices(labels, 0.4, 42).test.size() == 60);
}

static void testBadArguments() {
    bool threw = false;
    try { stratifiedSplitIndices(irisLabels(), 0.0, 1); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    threw = false;
    try { stratifiedSplitIndices(irisLabels(), 1.0, 1); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    threw = false;
    try { stratifiedSplitIndices(std::vector<int>(), 0.2, 1); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

int main() {
    testClassBalance();
    testNoOverlapFullCoverage();
    testSeedAndRatio();
    testBadArguments();
    if (failures == 0) std::cout << "All split tests passed\n";
    return failures == 0 ? 0 : 1;
}