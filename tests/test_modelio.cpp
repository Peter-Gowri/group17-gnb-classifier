// test_modelio.cpp -- MEMBER 5 (Week 4): save -> load round trip, and Week 4 metrics on the full datasets
#include <cstdio>
#include <fstream>
#include <iterator>

#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/metrics.h"
#include "reference_week4.h"
#include "test_utils.h"

// Trains on the whole file, saves, loads into a new model and checks that both models are identical.
static void roundTrip(const char* csv, bool relative, double expectedBalanced, double expectedKappa) {
    Dataset d = loadCSV(std::string(DATA_DIR) + "/" + csv);
    GaussianNB a(1e-9, relative);
    a.fit(d.X, d.y);
    const std::string path = "test_modelio_tmp.txt";
    a.save(path);
    GaussianNB b;  // a different constructor setting: load must overwrite it
    b.load(path);
    std::remove(path.c_str());

    CHECK(b.isFitted());
    CHECK(b.numClasses() == a.numClasses() && b.numFeatures() == a.numFeatures());
    CHECK(b.effectiveEpsilon() == a.effectiveEpsilon());  // exactly equal: 17 digits are saved
    for (int c = 0; c < a.numClasses(); ++c) {
        CHECK(b.priors()[c] == a.priors()[c]);
        CHECK(b.classCounts()[c] == a.classCounts()[c]);
        for (int j = 0; j < a.numFeatures(); ++j) {
            CHECK(b.means()[c][j] == a.means()[c][j]);
            CHECK(b.variances()[c][j] == a.variances()[c][j]);
        }
    }
    Labels pa = a.predict(d.X), pb = b.predict(d.X);
    CHECK(pa == pb);
    Matrix qa = a.predictProba(d.X), qb = b.predictProba(d.X);
    bool sameProba = qa.size() == qb.size();
    for (size_t i = 0; sameProba && i < qa.size(); ++i)
        for (size_t c = 0; c < qa[i].size(); ++c) sameProba = sameProba && qa[i][c] == qb[i][c];
    CHECK(sameProba);

    // Week 4 metrics on the predictions of the loaded model, against scikit-learn
    ConfusionMatrix cm = confusionMatrix(d.y, pb, d.numClasses());
    CHECK_NEAR(balancedAccuracy(cm), expectedBalanced, 1e-12);
    CHECK_NEAR(cohenKappa(cm), expectedKappa, 1e-12);
}

int main() {
    roundTrip("iris.csv", true, refweek4::irisBalancedAccuracy, refweek4::irisKappa);
    roundTrip("wine.csv", true, refweek4::wineBalancedAccuracy, refweek4::wineKappa);

    // a loaded model keeps its settings: loading a model that was fitted with relative smoothing
    // reports the same effective epsilon as the original, and can be saved again to an identical file
    Dataset d = loadCSV(std::string(DATA_DIR) + "/iris.csv");
    GaussianNB a(1e-9, true);
    a.fit(d.X, d.y);
    a.save("test_modelio_1.txt");
    GaussianNB b;
    b.load("test_modelio_1.txt");
    b.save("test_modelio_2.txt");
    std::ifstream f1("test_modelio_1.txt"), f2("test_modelio_2.txt");
    std::string s1((std::istreambuf_iterator<char>(f1)), std::istreambuf_iterator<char>());
    std::string s2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());
    CHECK(!s1.empty());
    CHECK(s1 == s2);
    f1.close();
    f2.close();
    std::remove("test_modelio_1.txt");
    std::remove("test_modelio_2.txt");
    return finishTests("test_modelio");
}
