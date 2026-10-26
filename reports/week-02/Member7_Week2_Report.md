**Individual Report – Week 2**

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

|                         |                                               |
|-------------------------|-----------------------------------------------|
| **Name**                | PETER GOWRI STEPHEN                           |
| **Registration number** | 25/U/0857                                     |
| **Group**               | 17 – Gaussian Naive Bayes in C++              |
| **Member number**       | 7                                             |
| **Role**                | Integration, interface and end-to-end program |
| **Branch**              | member7-week2-integration                     |
| **Week**                | 2                                             |

**1. Objective**

Keep the shared interface consistent and connect every member's work into one running program that loads data, splits it, trains, predicts and reports.

**2. What I implemented**

| **Item**                | **Description**                                                                                                                                                                  |
|-------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| gaussian_nb.h (updated) | Contract extended with fit(), logPosteriors(), predict() for one sample and for a matrix, and read-only accessors (priors, means, variances, isFitted, numClasses, numFeatures). |
| examples/main.cpp       | End-to-end program: loadCSV, trainTestSplit, fit, predict, confusionMatrix, perClassMetrics, printReport. Accepts a CSV path, test ratio and seed.                               |
| Merge coordination      | Merge order for the pull requests and a plan to remove the empty placeholder files.                                                                                              |

**3. How it works**

Because seven people write code at once, the header files are a contract: each member implements their functions against gaussian_nb.h, dataset.h and metrics.h. This week gaussian_nb.h gained fit(), logPosteriors() and predict() so that Members 2 and 3 could work in separate .cpp files, and a fitted flag so that predict refuses to run before training.

main.cpp ties everything together in this order: load the CSV, split into train and test, fit the model on the training part, predict the test part, build the confusion matrix and print the report. It avoids C++17-only syntax because some teammates use an older MinGW compiler (GCC 6.3).

The merge order matters: interface first, then Members 1 to 4, then the integration test. The empty placeholder files gnb.hpp and src/gnb.cpp should be deleted in a separate small pull request.

**4. Testing and results**

| **Check**                                          | **Expected / result**                            | **Status** |
|----------------------------------------------------|--------------------------------------------------|------------|
| All 7 test programs, compiled with C++14 and C++17 | All PASS                                         | PASS       |
| gnb_main on Iris (test ratio 0.2, seed 42)         | Accuracy 0.966667, 29 of 30 test samples correct | PASS       |
| Build with -Wall -Wextra                           | No warnings                                      | PASS       |

**5. Files submitted and Git record**

- include/group17-gnb/gaussian_nb.h

- examples/main.cpp

| **Item**                                                 | **Answer** |
|----------------------------------------------------------|------------|
| Branch created from latest main                          | Yes        |
| Only my own files were changed (checked with git status) | Yes        |
| Tests passed before pushing                              | Yes        |
| Pull request link                                        |            |
| Reviewed and merged by                                   |            |

**6. Challenges I faced and how I solved them**

- Several teammates replaced files that already existed from Week 1. Git showed them as "modified", which confused people. I explained that this is normal: the new file has the same name, so Git records a change instead of a new file.

- One teammate got "Your local changes to gaussian_nb.h would be overwritten by merge" because they had edited my file. We copied their file as a backup, ran git restore on it, pulled again, and agreed that nobody edits a file they do not own.

- Empty placeholder files (a 0-byte test_gnb.cpp, gnb.hpp, src/gnb.cpp) would clutter the repository and could break the CMake test glob. test_gnb.cpp was assigned to Member 5 to fill in; the other two will be deleted in a cleanup pull request.

- On PowerShell, g++ commands with quotes were mangled. Using g++ --% (stop-parsing) and running each command on its own line fixed it.

**7. What I learned**

- An integration role is mostly about order: which pull request must be merged before which.

- A compiler warning can reveal a real bug, e.g. member initialisation order, so keeping the build warning-free is worth it.

- Supporting an older compiler (C++14) means avoiding newer syntax, which is a real-world constraint.

**8. Plan for Week 3**

Add cross-validation and repeated testing, a second dataset (Wine), variance smoothing that matches scikit-learn, and the OOP structure requested by the lecturer.

Name: PETER GOWRI STEPHEN Reg. No.: 25/U/0857 Signature: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_
