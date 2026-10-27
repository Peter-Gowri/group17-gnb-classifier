// test_summary.cpp --  (Week 4): dataset summary and saveCSV
#include <cmath>
#include <cstdio>
#include <sstream>

#include "group17-gnb/dataset.h"
#include "reference_week4.h"
#include "test_utils.h"

int main() {
    Dataset d = loadCSV(DATA_DIR "/iris.csv");

    // statistics against numpy (sample standard deviation)
    std::vector<FeatureStats> st = featureStats(d);
    CHECK(st.size() == 4);
    for (int j = 0; j < 4; ++j) {
        CHECK_NEAR(st[j].min, refweek4::irisMin[j], 1e-12);
        CHECK_NEAR(st[j].max, refweek4::irisMax[j], 1e-12);
        CHECK_NEAR(st[j].mean, refweek4::irisMean[j], 1e-12);
        CHECK_NEAR(st[j].stddev, refweek4::irisStd[j], 1e-12);
    }

    std::vector<int> counts = countPerClass(d);
    CHECK(counts.size() == 3);
    CHECK(counts[0] == 50 && counts[1] == 50 && counts[2] == 50);

    // one row: std is 0, not NaN
    Dataset one;
    one.X = Matrix(1, Vector(2, 3.0));
    one.y = Labels(1, 0);
    one.classNames = std::vector<std::string>(1, "a");
    one.featureNames = std::vector<std::string>(2, "f");
    CHECK_NEAR(featureStats(one)[0].stddev, 0.0, 1e-15);

    // empty dataset is rejected
    bool threw = false;
    try { featureStats(Dataset()); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // the printed summary mentions the basics
    std::ostringstream os;
    printSummary(d, os);
    CHECK(os.str().find("Rows: 150") != std::string::npos);
    CHECK(os.str().find("setosa") != std::string::npos);
    CHECK(os.str().find("petal_length") != std::string::npos);

    // saveCSV -> loadCSV gives the same data back
    const std::string tmp = "test_summary_roundtrip.csv";
    saveCSV(d, tmp);
    Dataset back = loadCSV(tmp);
    std::remove(tmp.c_str());
    CHECK(back.X.size() == d.X.size());
    CHECK(back.numClasses() == 3);
    CHECK(back.featureNames == d.featureNames);
    bool same = back.X.size() == d.X.size();
    for (size_t i = 0; same && i < d.X.size(); ++i) {
        same = back.y[i] == d.y[i] && back.classNames[back.y[i]] == d.classNames[d.y[i]];
        for (int j = 0; j < 4; ++j) same = same && std::fabs(back.X[i][j] - d.X[i][j]) < 1e-12;
    }
    CHECK(same);

    // unwritable path
    threw = false;
    try { saveCSV(d, "no_such_folder_xyz/out.csv"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    return finishTests("test_summary");
}
