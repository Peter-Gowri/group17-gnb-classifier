**Individual Report – Week 1**

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

|                         |                                                     |
|-------------------------|-----------------------------------------------------|
| **Name**                | PETER GOWRI STEPHEN                                 |
| **Registration number** | 25/U/0857                                           |
| **Group**               | 17 – Gaussian Naive Bayes in C++                    |
| **Member number**       | 7                                                   |
| **Role**                | Integration, project structure and shared interface |
| **Branch**              | member7-week1-structure                             |
| **Week**                | 1                                                   |

**1. Objective**

Set up the shared project skeleton so that all seven members can write code in separate files without breaking each other, and define the shared types and the GaussianNB class interface that everyone programs against.

**2. What I implemented**

| **Item**                          | **Description**                                                                                                                             |
|-----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Folder structure                  | include/group17-gnb, src, tests, examples, reports, plus README.md.                                                                         |
| include/group17-gnb/types.h       | Shared types: Vector, Matrix, Labels and the Dataset struct (X, y, classNames, featureNames, numClasses()).                                 |
| include/group17-gnb/gaussian_nb.h | First version of the GaussianNB class declaration: constructor, computePriors, computeMeans, computeVariances and the private data members. |
| CMakeLists.txt                    | Build file that compiles every file in src/ and one test program per tests/test\_\*.cpp, and passes the data folder path to the tests.      |
| examples/main.cpp                 | First small program that links the pieces together.                                                                                         |

**3. How it works**

A project written by seven people needs agreements before code. Header files (.h) act as the "menu": they list what each class offers without showing how it is done. Because types.h and gaussian_nb.h exist from day one, Member 1 can write the loader, Members 2 and 3 can write training and inference, and Member 4 can write the metrics at the same time, without waiting for each other.

Conventions agreed and written into the code comments: class ids are 0 to K-1; X\[i\]\[j\] means sample i, feature j; means and variances are stored as \[class\]\[feature\]; the confusion matrix is cm\[true\]\[predicted\]; all random operations use a fixed seed (42); probabilities are handled in log space to avoid underflow.

CMake uses file globbing, so a new .cpp file in src/ or tests/ is picked up automatically after re-running cmake. Each test is its own executable so that one failing test does not hide the others.

**4. Testing and results**

| **Check**                                                              | **Expected / result** | **Status**                        |
|------------------------------------------------------------------------|-----------------------|-----------------------------------|
| types.h and gaussian_nb.h compile with g++ (-std=c++14 and -std=c++17) | No errors             | PASS                              |
| Include path group17-gnb/types.h resolves from src/ and tests/         | Found                 | PASS (after fixing file location) |
| Repository structure visible on GitHub after push                      | All folders present   | PASS                              |

**5. Files submitted and Git record**

- include/group17-gnb/types.h

- include/group17-gnb/gaussian_nb.h

- CMakeLists.txt

- examples/main.cpp

- README.md

| **Item**                                                 | **Answer** |
|----------------------------------------------------------|------------|
| Branch created from latest main                          | Yes        |
| Only my own files were changed (checked with git status) | Yes        |
| Tests passed before pushing                              | Yes        |
| Pull request link                                        |            |
| Reviewed and merged by                                   |            |

**6. Challenges I faced and how I solved them**

- I first put gaussian_nb.h directly in include/ instead of include/group17-gnb/. The compiler reported "types.h: No such file or directory" and VS Code showed a red squiggle under the include line. I moved both files into include/group17-gnb/ (Move-Item) and the error disappeared.

- My terminal was opened one folder above the repository, so Git said "not a git repository". I used cd to enter group17-gnb-classifier before running any Git command.

- The first push failed with "Could not resolve host: github.com" because my internet had dropped. The commit was safe locally, so I reconnected and pushed again.

- I also helped teammates with their Git problems (a merge conflict in CMakeLists.txt, files placed in the wrong folder, one member's files committed from another branch). The rule I gave everyone: edit only your own files, add files by name (never git add .), and never paste code into CMakeLists.txt.

**7. What I learned**

- A header file is a contract. Agreeing on it early is what lets seven people work in parallel.

- Folder names matter: a file in the wrong folder gives confusing compiler errors.

- Git basics: branches, add by file name, commit, push, pull request, and how to recover from a failed push or a merge conflict without losing work.

**8. Plan for Week 2**

Add the Week 2 interface (fit, logPosteriors, predict), connect every member's code in main.cpp, and coordinate the merge order of the pull requests.

Name: PETER GOWRI STEPHEN Reg. No.: 25/U/0857 Signature: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_
