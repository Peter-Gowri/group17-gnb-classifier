// test_oop.cpp -- Week 3: checks inheritance, polymorphism and encapsulation of GaussianNB / Classifier.
#include <memory>
#include <type_traits>
#include "test_utils.h"
#include "group17-gnb/gaussian_nb.h"
#include "group17-gnb/dataset.h"

#ifndef DATA_DIR
#define DATA_DIR "examples/data"
#endif

// Works with ANY classifier: it only knows the Classifier interface (polymorphism).
static double accuracyOf(Classifier& c, const Dataset& d) {
    c.fit(d.X, d.y);
    Labels p = c.predict(d.X);
    int ok = 0;
    for (size_t i = 0; i < p.size(); ++i) ok += (p[i] == d.y[i]);
    return static_cast<double>(ok) / p.size();
}

int main() {
    // inheritance
    CHECK((std::is_base_of<Classifier, GaussianNB>::value));
    CHECK((std::is_abstract<Classifier>::value));
    CHECK((!std::is_abstract<GaussianNB>::value));

    Dataset iris = loadCSV(std::string(DATA_DIR) + "/iris.csv");
    CHECK(iris.X.size() == 150);

    // polymorphism: base pointer -> derived behaviour, deleted safely through the base
    std::unique_ptr<Classifier> c(new GaussianNB(1e-9, true));
    CHECK(c->name() == "GaussianNB");
    CHECK(!c->isFitted());
    CHECK_NEAR(accuracyOf(*c, iris), 0.96, 1e-12);   // same result as using GaussianNB directly
    CHECK(c->isFitted());
    CHECK(c->numClasses() == 3 && c->numFeatures() == 4);
    Vector p = c->predictProba(iris.X[0]);
    double s = 0; for (double v : p) s += v;
    CHECK_NEAR(s, 1.0, 1e-12);

    // encapsulation: bad input is rejected by the class itself and leaves it unfitted
    GaussianNB m;
    bool threw = false;
    try { m.fit(Matrix(), Labels()); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    CHECK(!m.isFitted());
    return finishTests("test_oop");
}
