// test_split.cpp -- MEMBER 1 (Week 2): trainTestSplit + loader edge cases
#include <cstdio>
#include <fstream>

#include "group17-gnb/dataset.h"
#include "test_utils.h"

static int countClass(const Labels& y, int c) {
    int n = 0;
    for (size_t i = 0; i < y.size(); ++i)
        if (y[i] == c) ++n;
    return n;
}

int main() {
    Dataset d = loadCSV(DATA_DIR "/iris.csv");
    std::pair<Dataset, Dataset> s = trainTestSplit(d, 0.2, 42);
    const Dataset& train = s.first;
    const Dataset& test = s.second;

    // sizes: 150 rows, 20% -> 30 test, 120 train
    CHECK(train.X.size() == 120 && train.y.size() == 120);
    CHECK(test.X.size() == 30 && test.y.size() == 30);
    // stratified: 10 of each class in test, 40 of each in train
    for (int c = 0; c < 3; ++c) {
        CHECK(countClass(test.y, c) == 10);
        CHECK(countClass(train.y, c) == 40);
    }
    // names are kept
    CHECK(train.classNames == d.classNames && test.featureNames == d.featureNames);
    // each row keeps its own label (setosa rows have petal_length < 2 in Iris)
    for (size_t i = 0; i < test.X.size(); ++i) CHECK((test.y[i] == 0) == (test.X[i][2] < 2.0));

    // same seed -> same split; different seed -> different split
    std::pair<Dataset, Dataset> again = trainTestSplit(d, 0.2, 42);
    CHECK(again.second.X == test.X);
    std::pair<Dataset, Dataset> other = trainTestSplit(d, 0.2, 7);
    CHECK(other.second.X != test.X);

    // bad ratios throw
    bool threw = false;
    try { trainTestSplit(d, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { trainTestSplit(d, 1.0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // loader edge cases: missing value, text in a number column, blank line, extra spaces
    {
        std::ofstream f("tmp_edge_cases.csv");
        f << "a,b,label\n1.0,2.0,x\n,3.0,x\n4.0,abc,y\n\n 5.0 , 6.0 , y \n7.0,8.0,x\n";
    }
    Dataset e = loadCSV("tmp_edge_cases.csv");
    std::remove("tmp_edge_cases.csv");
    CHECK(e.X.size() == 3);  // only rows 1, 5 and 7.0 survive
    CHECK(e.numClasses() == 2);
    CHECK_NEAR(e.X[1][0], 5.0, 1e-12);
    CHECK(e.classNames[e.y[1]] == "y");

    // missing file throws
    threw = false;
    try { loadCSV("no_such_file.csv"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    return finishTests("test_split");
}
