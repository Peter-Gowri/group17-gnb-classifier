# Individual Report – Week 1

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

| | |
|---|---|
| **Name** | AMUJO MARTHA ERUTE|
| **Registration number** |25/U/O8685/PS |
| **Group** | 17 – Gaussian Naive Bayes in C++ |
| **Member number** | 1 |
| **Role** | Data loading and preprocessing |
| **Branch** | marthaerute-data-loading |
| **Week** | 1 |

## 1. Objective

Write the part of the program that reads a dataset from a CSV file into the shared `Dataset` structure, so that the other members can train and test the classifier on real data (the Iris dataset: 150 samples, 4 features, 3 classes).

## 2. What I implemented

| Item | Description |
|---|---|
| `include/group17-gnb/dataset.h` | Declarations (the "menu") of the functions I provide: `loadCSV` and `printHead`. |
| `src/dataset.cpp` | The implementation of both functions. |
| `loadCSV(path, hasHeader)` | Reads a CSV file. Every column except the last holds a feature; the last column is the class label. Returns a `Dataset`. |
| `printHead(data, n)` | Prints the first n rows (features and class name) so the loaded data can be checked by eye. |
| `examples/data/iris.csv` | The Iris dataset used for all tests. |
| `tests/test_dataset.cpp` | Unit test for the loader. |

## 3. How it works

The program opens the file and, if `hasHeader` is true, reads the first line as the feature names (all column names except the last). Then it reads the file line by line. Each line is split at the commas. The first columns are converted from text to numbers with `std::stod` and put into one row of `X`. The last column is the class label, a word such as "setosa".

Models work with numbers, not words, so each label is given an id (0, 1, 2, ...) in the order it first appears in the file. The first label seen becomes 0, the next new label becomes 1, and so on. The word for each id is stored in `classNames`, so `classNames[y[i]]` gives back the original text. `y[i]` holds the id for sample i.

Following the shared conventions of the project: `X[i][j]` is sample i, feature j; class ids run from 0 to K-1; the data is returned in the `Dataset` struct defined in `types.h`.

If the file cannot be opened, the function throws `std::runtime_error` with a clear message instead of failing silently.

## 4. Testing and results

| Check | Expected / result | Status |
|---|---|---|
| Number of samples loaded | 150 rows in `X` and 150 labels in `y` | PASS |
| Number of classes | 3 | PASS |
| Number of features | 4 feature names; every row has 4 values | PASS |
| First value of the first row | 5.1 | PASS |
| Class of the first and last sample | setosa (first), virginica (last) | PASS |
| Compiles with `g++ -std=c++14` and `-std=c++17` | No errors or warnings | PASS |

## 5. Files submitted and Git record

- `include/group17-gnb/dataset.h`
- `src/dataset.cpp`
- `examples/data/iris.csv`
- `tests/test_dataset.cpp`

| Item | Answer |
|---|---|
| Branch created from latest main | Yes |
| Only my own files were changed (checked with `git status`) | Yes, after restarting on a clean branch |
| Tests passed before pushing | Yes |
| Pull request link | |
| Reviewed and merged by | |

## 6. Challenges I faced and how I solved them

- **Git and CMakeLists.txt.** My first branch ended up with a merge conflict in `CMakeLists.txt`, because loader code was pasted into the build file and files from another member's branch were pulled into mine. Some of my files were also empty. The simplest and safest fix was to restart: I backed up my work in a separate folder, created a new branch from the latest `main`, and added only my own files, by name.
- **File location.** The header files were first placed directly in `include/` instead of `include/group17-gnb/`, which gave the compiler error "No such file or directory" and a red squiggle in VS Code. Moving them into the right folder fixed it.
- **Compiling with g++ in PowerShell.** The quotes in the `-DDATA_DIR=...` option were mangled, giving errors about stray `\` characters. Using `g++ --%` (stop parsing) and running each command on its own line fixed it.
- **VS Code highlighting.** A "Select a Kit" popup and a red squiggle under `DATA_DIR` appeared in the editor. These come from CMake and from a macro that is only defined when building with the test command, so they did not mean my code was wrong.

## 7. What I learned

- Machine learning programs need data in numbers, so text labels have to be converted into class ids.
- A header file declares what a function does and the `.cpp` file contains how it does it.
- Git basics: creating a branch, adding files by name (never `git add .`), committing, pushing, opening a pull request, and why you should never edit other people's files.
- How to read a compiler error message and find the real cause, such as a file in the wrong folder.

## 8. Plan for Week 2

Add the stratified train/test split (`trainTestSplit`) and make the loader handle messy data: blank lines, missing values, rows with the wrong number of columns, and the invisible marker Excel adds at the start of a CSV file.

Name: ____________AMUJO MARTHA ERUTE__________    Reg. No.: ______25/U/08685/PS______
