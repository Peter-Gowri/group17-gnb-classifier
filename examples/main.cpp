// main.cpp -- MEMBER 7. Week 1: load Iris and print a summary.
#include <iostream>
#include <map>

#include "group17-gnb/dataset.h"

int main(int argc, char** argv) {
    std::string path = (argc > 1) ? argv[1] : "examples/data/iris.csv";
    try {
        Dataset data = loadCSV(path);
        std::cout << "Loaded " << data.X.size() << " samples, "
                  << (data.X.empty() ? 0 : data.X[0].size()) << " features, "
                  << data.numClasses() << " classes\n\nFirst rows:\n";
        printHead(data, 5);

        std::map<int, int> counts;
        for (int label : data.y) counts[label]++;
        std::cout << "\nClass counts:\n";
        for (auto& [id, n] : counts) std::cout << "  " << data.classNames[id] << ": " << n << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }