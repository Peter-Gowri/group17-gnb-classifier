**Individual Report – Week 2**

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

|                         |                                     |
|-------------------------|-------------------------------------|
| **Name**                | DAVID MARK KIYINGI                  |
| **Registration number** |                                     |
| **Group**               | 17 – Gaussian Naive Bayes in C++    |
| **Member number**       | 5                                   |
| **Role**                | Testing and scikit-learn comparison |
| **Branch**              | member5-week2-model-test            |
| **Week**                | 2                                   |

**1. Objective**

Prove the whole model is correct by comparing it with scikit-learn, and test how it behaves on bad input.

**2. What I implemented**

| **Item**           | **Description**                                                                   |
|--------------------|-----------------------------------------------------------------------------------|
| tests/test_gnb.cpp | Whole-model test; replaces the empty placeholder file that was in the repository. |

**3. How it works**

The reference numbers were produced by running GaussianNB().fit(iris.data, iris.target) in scikit-learn: the joint log likelihoods of the first three samples, the predictions for all 150 samples, the accuracy (0.96) and the confusion matrix \[\[50,0,0\],\[0,47,3\],\[0,3,47\]\]. These are written into the C++ test, so it needs no Python to run.

scikit-learn adds 3.0955e-09 (var_smoothing times the largest variance) to each variance, while our default epsilon is 1e-9. To compare like with like, the test builds the model with scikit-learn's smoothing. A second check trains on an 80/20 split and requires an accuracy of at least 0.9. Further checks confirm that bad input throws the right exceptions and that a constant feature does not produce NaN.

**4. Testing and results**

| **Check**                                                             | **Expected / result**       | **Status** |
|-----------------------------------------------------------------------|-----------------------------|------------|
| Log posteriors, 3 samples x 3 classes                                 | Within 1e-6 of scikit-learn | PASS       |
| Accuracy on all 150 samples                                           | 0.96                        | PASS       |
| Confusion matrix                                                      | Identical to scikit-learn   | PASS       |
| 80/20 split accuracy                                                  | At least 0.9 (actual 0.967) | PASS       |
| Predict before fit; wrong feature count; empty fit; mismatched labels | Correct exception each time | PASS       |
| Constant feature                                                      | No NaN                      | PASS       |

**5. Files submitted and Git record**

- tests/test_gnb.cpp

| **Item**                                                 | **Answer** |
|----------------------------------------------------------|------------|
| Branch created from latest main                          | Yes        |
| Only my own files were changed (checked with git status) | Yes        |
| Tests passed before pushing                              | Yes        |
| Pull request link                                        |            |
| Reviewed and merged by                                   |            |

**6. Challenges I faced and how I solved them**

- The first comparison with scikit-learn failed in the last decimals, because scikit-learn adds var_smoothing times the largest variance while our model added a fixed 1e-9. Reading the scikit-learn documentation showed why, and the test now uses matching smoothing.

- test_gnb.cpp was an empty 0-byte file in the repository. An empty test file would break the CMake test build, so replacing it with a real test was important. Because the file already existed, Git showed it as "modified", which is normal.

- This test needs the work of Members 1, 2, 3 and 4, so it could only be run after their pull requests were merged. I compiled it with a minimal g++ command including their source files to check it earlier.

**7. What I learned**

- A model is not correct just because it runs: it has to match an independent reference.

- Tests for bad input (exceptions) are as important as tests for good input.

- Small implementation details, like the smoothing definition, change numbers in the last digits and must be matched when comparing libraries.

**8. Plan for Week 3**

Add a second reference dataset (Wine) and a script that regenerates the reference values automatically.

Name: DAVID MARK KIYINGI 
