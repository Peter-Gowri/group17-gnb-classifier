// test_dataset_validation.cpp - loadCSV input validation (Week 2)
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "group17-gnb/dataset.h"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++failures;                                                \
            std::cerr << "FAIL line " << __LINE__ << ": " #cond "\n";  \
        }                                                              \
    } while (0)

static std::string writeTemp(const std::string& name, const std::string& text) {
    std::ofstream f(name);
    f << text;
    return name;
}

static bool loadThrows(const std::string& path, bool header = false) {
    try {
        loadCSV(path, header);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

int main() {
    // missing file
    CHECK(loadThrows("no_such_file.csv"));

    // empty file, and a file with only blank lines
    CHECK(loadThrows(writeTemp("v_empty.csv", "")));
    CHECK(loadThrows(writeTemp("v_blank.csv", "\n  \n\n")));

    // malformed row: second row has the wrong number of columns
    CHECK(loadThrows(writeTemp("v_cols.csv", "1.0,2.0,a\n1.0,b\n")));

    // non-numeric feature, empty feature, nan feature, missing label
    CHECK(loadThrows(writeTemp("v_text.csv", "1.0,2.0,a\n1.0,abc,b\n")));
    CHECK(loadThrows(writeTemp("v_gap.csv", "1.0,,a\n")));
    CHECK(loadThrows(writeTemp("v_nan.csv", "1.0,nan,a\n")));
    CHECK(loadThrows(writeTemp("v_nolabel.csv", "1.0,2.0,\n")));

    // a good file still loads (header, blank line and spaces are fine)
    Dataset d = loadCSV(writeTemp("v_ok.csv",
        "f1,f2,species\n5.1,3.5,setosa\n\n4.9, 3.0 ,setosa\n7.0,3.2,versicolor\n"), true);
    CHECK(d.X.size() == 3);
    CHECK(d.y.size() == 3);
    CHECK(d.classNames.size() == 2);

    const char* files[] = {"v_empty.csv", "v_blank.csv", "v_cols.csv", "v_text.csv",
                           "v_gap.csv", "v_nan.csv", "v_nolabel.csv", "v_ok.csv"};
    for (const char* f : files) std::remove(f);

    if (failures == 0) std::cout << "All dataset validation tests passed\n";
    return failures == 0 ? 0 : 1;
}