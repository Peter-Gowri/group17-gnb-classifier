// test_kfold.cpp -- MEMBER 1 (Week 3): k-fold, second dataset, loader robustness
#include <cstdio>
#include <fstream>
#include <set>

#include "group17-gnb/dataset.h"
#include "test_utils.h"

static int countClass(const Labels& y, int c) {
    int n = 0;
    for (size_t i = 0; i < y.size(); ++i)
        if (y[i] == c) ++n;
    return n;
}

int main() {
    // ---- k-fold on Iris: 5 folds of 30 test / 120 train, 10 of each class per test fold ----
    Dataset iris = loadCSV(DATA_DIR "/iris.csv");
    std::vector<std::pair<Dataset, Dataset> > folds = kFoldSplit(iris, 5, 42);
    CHECK(folds.size() == 5);
    for (size_t f = 0; f < folds.size(); ++f) {
        CHECK(folds[f].first.X.size() == 120 && folds[f].second.X.size() == 30);
        for (int c = 0; c < 3; ++c) {
            CHECK(countClass(folds[f].second.y, c) == 10);
            CHECK(countClass(folds[f].first.y, c) == 40);
        }
        CHECK(folds[f].first.classNames == iris.classNames);
    }

    // ---- every row is in exactly one test set (rows made unique on purpose: X[i] = {i}) ----
    Dataset s;
    s.classNames.push_back("a");
    s.classNames.push_back("b");
    for (int i = 0; i < 100; ++i) {
        s.X.push_back(Vector(1, static_cast<double>(i)));
        s.y.push_back(i % 2);
    }
    std::vector<std::pair<Dataset, Dataset> > sf = kFoldSplit(s, 4, 1);
    std::set<int> seen;
    for (size_t f = 0; f < sf.size(); ++f) {
        std::set<int> testRows;
        for (size_t r = 0; r < sf[f].second.X.size(); ++r) {
            int v = static_cast<int>(sf[f].second.X[r][0]);
            CHECK(seen.insert(v).second);               // never in two test sets
            testRows.insert(v);
            CHECK(sf[f].second.y[r] == v % 2);          // the row kept its own label
        }
        for (size_t r = 0; r < sf[f].first.X.size(); ++r)
            CHECK(testRows.count(static_cast<int>(sf[f].first.X[r][0])) == 0);  // train and test never share a row
        CHECK(sf[f].first.X.size() + sf[f].second.X.size() == 100);
    }
    CHECK(seen.size() == 100);  // together the test sets cover all rows

    // ---- same seed -> same folds, different seed -> different folds ----
    std::vector<std::pair<Dataset, Dataset> > again = kFoldSplit(iris, 5, 42);
    CHECK(again[0].second.X == folds[0].second.X);
    CHECK(kFoldSplit(iris, 5, 7)[0].second.X != folds[0].second.X);

    // ---- bad k ----
    bool threw = false;
    try { kFoldSplit(iris, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { kFoldSplit(iris, 151); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    CHECK(kFoldSplit(iris, 150).size() == 150);  // leave-one-out is allowed

    // ---- second dataset: wine ----
    Dataset wine = loadCSV(DATA_DIR "/wine.csv");
    CHECK(wine.X.size() == 178 && wine.y.size() == 178);
    CHECK(wine.X[0].size() == 13 && wine.featureNames.size() == 13);
    CHECK(wine.numClasses() == 3 && wine.classNames[0] == "class_0");
    CHECK(countClass(wine.y, 0) == 59 && countClass(wine.y, 1) == 71 && countClass(wine.y, 2) == 48);
    CHECK_NEAR(wine.X[0][12], 1065.0, 1e-9);

    // ---- loader robustness: BOM at the start, a row with too many columns, nan/inf text ----
    {
        std::ofstream f("tmp_bom.csv", std::ios::binary);
        f << "\xEF\xBB\xBF";
        f << "a,b,label\n1,2,x\n3,4,y\n5,6,7,x\n8,9,x\n1,nan,x\n2,inf,y\n";
    }
    Dataset b = loadCSV("tmp_bom.csv");
    std::remove("tmp_bom.csv");
    CHECK(b.featureNames.size() == 2 && b.featureNames[0] == "a");  // the BOM did not stick to the name
    CHECK(b.X.size() == 3);                                          // ragged, nan and inf rows were skipped
    return finishTests("test_kfold");
}
