# Individual Report – Week 4

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

| | |
|---|---|
| **Name** | PETER GOWRI STEPHEN |
| **Registration number** | 25/U/0857 |
| **Group** | 17 – Gaussian Naive Bayes in C++ |
| **Member number** | 7 |
| **Role** | Integration, build and automatic checks |
| **Branch** | member7-week4-integration (and member7-week4-cleanup) |
| **Week** | 4 |

## 1. Objective

Connect the Week 4 features to the program, make the build and the compiler standard configurable, add automatic checks on GitHub, and remove the empty placeholder files.

## 2. What I implemented

| Item | Description |
|---|---|
| `gaussian_nb.h` | Declarations of `save` and `load` (pull request 1, merged first so that everybody can compile against them). |
| `CMakeLists.txt` | The C++ standard can be chosen: `cmake .. -DCMAKE_CXX_STANDARD=14` (17 is the default). |
| `examples/main.cpp` | New options `--summary`, `--save FILE`, `--load FILE`; the report now shows balanced accuracy and kappa. |
| `.github/workflows/build.yml` | GitHub builds the project in C++14 and C++17 and runs all tests on every push and pull request. |
| Cleanup pull request | Deletes the empty files `include/group17-gnb/gnb.hpp` and `src/gnb.cpp`. |

## 3. How it works

The header goes first because it is the contract: Members 2 and 3 implement `save` and `load` against it. `main.cpp` is merged last, because it calls functions from Members 1, 2, 3 and 4.

`--load` tests a saved model on every row of a CSV without training. Before predicting, the program checks that the model and the CSV have the same number of features and classes and prints a clear error if not (for example a model trained on Iris used with the Wine file).

The CI file tells GitHub to run `cmake`, build, and `ctest` for C++14 and C++17. A red cross on a pull request means something is broken before it reaches `main`.

The full CMake build had never been run before this week. It was run for the first time in C++14 and C++17: 19 of 19 tests pass and there are no warnings.

## 4. Testing and results

| Check | Expected / result | Status |
|---|---|---|
| Full CMake build and ctest, C++14 | 19 of 19 tests pass, no warnings | PASS |
| Full CMake build and ctest, C++17 | 19 of 19 tests pass, no warnings | PASS |
| `gnb_main iris.csv --summary` | Prints rows, class balance, statistics table | PASS |
| `gnb_main iris.csv 0.2 42 --smooth --save m.txt`, then `--load m.txt` | Accuracy 0.96 on all rows; balanced accuracy 0.96; kappa 0.94 | PASS |
| Model of Iris used with the Wine csv | Error message about 4 versus 13 features, exit code 1 | PASS |
| Missing model file | Error message, exit code 1 | PASS |

## 5. Files submitted and Git record

- `include/group17-gnb/gaussian_nb.h`
- `CMakeLists.txt`
- `examples/main.cpp`
- `.github/workflows/build.yml`
- (deleted) include/group17-gnb/gnb.hpp
- (deleted) src/gnb.cpp

| Item | Answer |
|---|---|
| Branch created from latest main | Yes |
| Only my own files were changed (checked with `git status`) | Yes |
| Tests passed before pushing | Yes |

## 6. Challenges I faced and how I solved them

- The standard was fixed to C++17 inside `CMakeLists.txt`, so the command-line option had no effect; the line now only sets 17 when nothing was chosen.
- Merge order again: five pull requests depend on each other. I wrote the order in the task guide and reviewed each pull request in that order.
- Deleting the placeholder files in a separate pull request keeps the history clear and makes it easy to undo.

## 7. What I learned

- Automatic checks (continuous integration) catch mistakes before they reach the main branch.
- A build that was never run is not a working build: run everything on a clean machine.

## 8. Plan for Week 5

Check the whole repository on a clean clone, update the README results with Member 6, and prepare the presentation demo.

Name: PETER GOWRI STEPHEN    Reg. No.: 25/U/0857   
