// test_load.cpp -- MEMBER 3 (Week 4): GaussianNB::load
#include <cstdio>
#include <stdexcept>
#include <fstream>

#include "group17-gnb/gaussian_nb.h"
#include "test_utils.h"

static void writeFile(const std::string& path, const std::string& text) {
    std::ofstream f(path.c_str());
    f << text;
}

static bool loadThrows(GaussianNB& m, const std::string& text) {
    const std::string p = "test_load_tmp.txt";
    writeFile(p, text);
    bool threw = false;
    try { m.load(p); } catch (const std::runtime_error&) { threw = true; }
    std::remove(p.c_str());
    return threw;
}

static const char* GOOD =
    "GNB-MODEL 1\nclasses 2 features 1\nepsilon 1e-09 relative 0 effective 1e-09\n"
    "counts 2 2\npriors 0.5 0.5\nmeans\n2\n12\nvariances\n1\n4\n";

int main() {
    const std::string p = "test_load_good.txt";
    writeFile(p, GOOD);
    GaussianNB m;
    m.load(p);
    std::remove(p.c_str());
    CHECK(m.isFitted());
    CHECK(m.numClasses() == 2 && m.numFeatures() == 1);
    CHECK_NEAR(m.priors()[0], 0.5, 1e-15);
    CHECK_NEAR(m.means()[1][0], 12.0, 1e-15);
    CHECK_NEAR(m.variances()[1][0], 4.0, 1e-15);
    CHECK(m.classCounts()[0] == 2);
    CHECK_NEAR(m.effectiveEpsilon(), 1e-9, 1e-20);
    // the loaded model can predict: 2.5 is near class 0, 11 is near class 1
    CHECK(m.predict(Vector(1, 2.5)) == 0);
    CHECK(m.predict(Vector(1, 11.0)) == 1);

    // missing file
    GaussianNB a;
    bool threw = false;
    try { a.load("no_such_model_file.txt"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    CHECK(!a.isFitted());

    // damaged files: every one must throw and leave a fitted model untouched
    CHECK(loadThrows(m, ""));
    CHECK(loadThrows(m, "WRONG 1\n"));
    CHECK(loadThrows(m, "GNB-MODEL 2\n"));
    CHECK(loadThrows(m, "GNB-MODEL 1\nclasses 0 features 1\n"));
    CHECK(loadThrows(m, "GNB-MODEL 1\nclasses 2 features 1\nepsilon 1e-09 relative 0 effective 1e-09\ncounts 2 2\npriors 0.5 0.5\nmeans\n2\n12\nvariances\n1\n"));  // truncated
    CHECK(loadThrows(m, "GNB-MODEL 1\nclasses 2 features 1\nepsilon 1e-09 relative 0 effective 1e-09\ncounts 2 2\npriors 0.9 0.5\nmeans\n2\n12\nvariances\n1\n4\n"));  // priors != 1
    CHECK(loadThrows(m, "GNB-MODEL 1\nclasses 2 features 1\nepsilon 1e-09 relative 0 effective 1e-09\ncounts 2 2\npriors 0.5 0.5\nmeans\n2\n12\nvariances\n1\n-4\n"));  // negative variance
    CHECK(loadThrows(m, "GNB-MODEL 1\nclasses 2 features 1\nepsilon 1e-09 relative 0 effective 1e-09\ncounts 2 2\npriors 0.5 0.5\nmeans\n2\nabc\nvariances\n1\n4\n"));  // text instead of number
    CHECK(m.isFitted());
    CHECK_NEAR(m.means()[1][0], 12.0, 1e-15);
    CHECK(m.predict(Vector(1, 11.0)) == 1);
    return finishTests("test_load");
}
