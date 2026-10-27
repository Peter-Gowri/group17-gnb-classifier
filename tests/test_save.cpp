// test_save.cpp -- MEMBER 2 (Week 4): GaussianNB::save
#include <cstdio>
#include <stdexcept>
#include <fstream>
#include <sstream>

#include "group17-gnb/dataset.h"
#include "group17-gnb/gaussian_nb.h"
#include "test_utils.h"

int main() {
    // saving an unfitted model is an error
    GaussianNB empty;
    bool threw = false;
    try { empty.save("never_written.txt"); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw);
    { std::ifstream f("never_written.txt"); CHECK(!f); }

    // small hand-checkable model: 2 classes, 1 feature, values 1,3 (class 0) and 10,14 (class 1)
    Matrix X(4, Vector(1, 0.0));
    X[0][0] = 1; X[1][0] = 3; X[2][0] = 10; X[3][0] = 14;
    Labels y(4, 0);
    y[2] = 1; y[3] = 1;
    GaussianNB m(1e-9, false);
    m.fit(X, y);

    const std::string path = "test_save_model.txt";
    m.save(path);
    std::ifstream in(path.c_str());
    CHECK(static_cast<bool>(in));
    std::string line;
    std::getline(in, line);
    CHECK(line == "GNB-MODEL 1");
    std::getline(in, line);
    CHECK(line == "classes 2 features 1");
    std::string rest, all;
    while (std::getline(in, line)) all += line + "\n";
    CHECK(all.find("counts 2 2") != std::string::npos);
    CHECK(all.find("priors 0.5 0.5") != std::string::npos);
    CHECK(all.find("means\n2\n12\n") != std::string::npos);   // class means 2 and 12
    CHECK(all.find("variances\n") != std::string::npos);
    in.close();
    std::remove(path.c_str());

    // a folder that does not exist cannot be written
    threw = false;
    try { m.save("no_such_folder_xyz/model.txt"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);

    // saving does not change the model
    CHECK(m.isFitted());
    CHECK_NEAR(m.means()[1][0], 12.0, 1e-12);
    return finishTests("test_save");
}