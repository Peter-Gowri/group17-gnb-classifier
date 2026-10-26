**Individual Report – Week 1**

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

|                         |                                           |
|-------------------------|-------------------------------------------|
| **Name**                | DAVID MARK KIYINGI                        |
| **Registration number** |                                           |
| **Group**               | 17 – Gaussian Naive Bayes in C++          |
| **Member number**       | 5                                         |
| **Role**                | Testing and scikit-learn reference values |
| **Branch**              | member5-week1-testing                     |
| **Week**                | 1                                         |

**1. Objective**

Create the testing framework for the whole project and the correct reference numbers from scikit-learn, so that every other member can check their own code against known-good answers.

**2. What I implemented**

| **Item**                 | **Description**                                                                                                                                                                                                 |
|--------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| tests/test_utils.h       | A tiny test library with no external dependency: CHECK(condition), CHECK_NEAR(a, b, tolerance) for decimal numbers, and finishTests(name), which prints PASS or FAIL and returns the exit code that ctest uses. |
| tests/reference_values.h | The Iris priors, class means and class variances computed with scikit-learn (GaussianNB), stored as C++ arrays.                                                                                                 |
| Test conventions         | One test program per file named test\_\*.cpp, each with its own main(); CMake builds each as its own executable and registers it with ctest.                                                                    |

**3. How it works**

A test compares what our code produces with a value we trust. For Gaussian Naive Bayes the trusted source is scikit-learn. I ran GaussianNB().fit(iris.data, iris.target) in Python and copied the numbers (priors, means and variances for the 3 classes and 4 features) into reference_values.h. The C++ tests of Members 2, 3 and 4 include this file, so nobody needs Python to run the tests.

Decimal numbers cannot be compared with ==, because 0.1 + 0.2 is not exactly 0.3 in a computer. CHECK_NEAR(a, b, tol) passes when the two numbers differ by less than tol (for example 1e-9). Every failed check prints the line number and the two values, so the author can find the problem quickly.

The framework is only a header file, so there is nothing extra to install, and it works with the older MinGW compiler some teammates use.

**4. Testing and results**

| **Check**                                                               | **Expected / result**                                | **Status** |
|-------------------------------------------------------------------------|------------------------------------------------------|------------|
| test_utils.h compiles in a test program (g++ -std=c++14 and -std=c++17) | No errors or warnings                                | PASS       |
| CHECK and CHECK_NEAR report failures with the line number               | A deliberately wrong check prints FAIL and returns 1 | PASS       |
| reference_values.h priors                                               | Three priors of 1/3 each (50 of 150)                 | PASS       |
| Members 2, 3 and 4 tests use the helpers                                | Compile and run                                      | PASS       |

**5. Files submitted and Git record**

- tests/test_utils.h

- tests/reference_values.h

| **Item**                                                 | **Answer** |
|----------------------------------------------------------|------------|
| Branch created from latest main                          | Yes        |
| Only my own files were changed (checked with git status) | Yes        |
| Tests passed before pushing                              | Yes        |
| Pull request link                                        |            |
| Reviewed and merged by                                   |            |

**6. Challenges I faced and how I solved them**

- Learning how to push to a branch for the first time (git checkout -b, git add by file name, git commit, git push origin branch-name) and then opening a pull request on GitHub.

- Understanding why decimal numbers need a tolerance: comparing with == made a first draft test fail even though the values looked the same.

- Making sure the reference numbers have enough digits (about 15) so that the comparison tolerance can be small.

**7. What I learned**

- How a unit test works and why a trusted reference matters.

- How to get exact reference numbers from scikit-learn and how to store them in a C++ header.

- The basics of Git: branch, add, commit, push, pull request.

**8. Plan for Week 2**

Write the whole-model test that compares our classifier with scikit-learn on Iris, and test how the model behaves with bad input.

Name: DAVID MARK KIYINGI 
