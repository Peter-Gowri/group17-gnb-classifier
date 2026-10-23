**Individual Report – Week 3**

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

|                         |                                                  |
|-------------------------|--------------------------------------------------|
| **Name**                | PETER GOWRI STEPHEN                              |
| **Registration number** | 25/U/0857                                        |
| **Group**               | 17 – Gaussian Naive Bayes in C++                 |
| **Member number**       | 7                                                |
| **Role**                | Integration, repeated evaluation and OOP design  |
| **Branch**              | member7-week3-evaluation (and member7-week3-oop) |
| **Week**                | 3                                                |

**1. Objective**

Extend the shared interface (smoothing, probabilities), add cross-validation and repeated testing to the program, and restructure the model into a class hierarchy so that inheritance, polymorphism and encapsulation are documented for the lecturer.

**2. What I implemented**

| **Item**                                                             | **Description**                                                                                                       |
|----------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| gaussian_nb.h (pull request A)                                       | New constructor option relativeSmoothing, classCounts(), effectiveEpsilon() and predictProba() declarations.          |
| evaluation.h / evaluation.cpp (pull request B)                       | crossValidate, repeatedHoldout and printEvalResult.                                                                   |
| examples/main.cpp                                                    | New options: --cv K \[seed\], --runs N \[test_ratio\], --smooth.                                                      |
| tests/test_evaluation.cpp                                            | Tests for the evaluation functions.                                                                                   |
| classifier.h + gaussian_nb.h + tests/test_oop.cpp (OOP pull request) | Abstract base class Classifier; GaussianNB now inherits from it; test of inheritance, polymorphism and encapsulation. |

**3. How it works**

The header is the contract between members, so it goes first in its own small pull request: Members 2 and 3 cannot compile their Week 3 code without it. The evaluation module is the glue. For every fold it trains a fresh GaussianNB, predicts the test rows, builds a confusion matrix and records accuracy and macro F1. At the end it reports the mean and standard deviation (Member 4's summarize) and the sum of all confusion matrices. repeatedHoldout does the same with different random splits using seeds 1, 2, 3, and so on.

Relative smoothing: scikit-learn adds var_smoothing times the largest feature variance to every variance. GaussianNB(1e-9, true) does exactly the same, which is why our numbers agree with scikit-learn to many decimals.

main.cpp selects the mode from its arguments: a CSV path for a single split, --cv K for k-fold, --runs N for repeated hold-out, --smooth for relative smoothing. Pull request B must be merged after Member 1 (kFoldSplit) and Member 4 (summarize).

OOP restructuring: the lecturer asked for inheritance, polymorphism and encapsulation to be documented. The code had encapsulation and overloading but no inheritance, so I added an abstract class Classifier and made GaussianNB inherit from it. Nothing else changed and every test still passes.

**3.1 Class layout (inheritance and access specifiers)**

```
+--------------------------------------+
|  Classifier   <<abstract base>>      |
+--------------------------------------+
| # fitted_  # numClasses_             |
| # numFeatures_                       |
+--------------------------------------+
| + ~Classifier()          virtual     |
| + fit / predict / predictProba       |
|   / name()               pure virtual|
| + isFitted() numClasses() numFeatures|
+--------------------------------------+
                  ^  public inheritance
+--------------------------------------+
|  GaussianNB                          |
+--------------------------------------+
| - epsilon_ - relative_ - effEpsilon_ |
| - counts_  - priors_                 |
| - means_ [class][feature]            |
| - variances_ [class][feature]        |
+--------------------------------------+
| + GaussianNB(eps, relative)          |
| + fit/predict/predictProba/name      |
|                           override   |
| + computePriors/Means/Variances      |
| + logPosteriors(x)                   |
| + static logGaussianPdf(x,mean,var)  |
| + priors() means() variances() ...   |
+--------------------------------------+
```

*Legend: + public, - private, \# protected. The photo of the hand-drawn layout is submitted with this report.*

**3.2 Inheritance, polymorphism, encapsulation**

- Inheritance: GaussianNB inherits publicly from Classifier (class GaussianNB : public Classifier). It receives fitted\_, numClasses\_, numFeatures\_, isFitted(), numClasses() and numFeatures() from the parent and must implement every pure virtual function.

- Polymorphism (run-time): fit, predict, predictProba and name are virtual in Classifier and marked override in GaussianNB. A Classifier pointer that holds a GaussianNB calls the GaussianNB version (tests/test_oop.cpp). The virtual destructor makes deletion through the base pointer safe.

- Polymorphism (compile-time): predict(Vector) and predict(Matrix), and predictProba(Vector) and predictProba(Matrix), are overloads chosen by the argument type; the constructor has default arguments.

- Encapsulation: the model data (epsilon\_, relative\_, effEpsilon\_, counts\_, priors\_, means\_, variances\_) is private; fitted\_, numClasses\_ and numFeatures\_ are protected; the outside uses only public functions and const getters. fit validates the input and sets fitted\_ = false first, so a failed fit never leaves a half-trained model.

**4. Testing and results**

| **Check**                                                                                                                      | **Expected / result**                                                                | **Status** |
|--------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|------------|
| 5-fold cross-validation on Iris                                                                                                | 5 results; each of the 150 flowers tested once; 50 per true class                    | PASS       |
| Same seed twice                                                                                                                | Identical accuracies                                                                 | PASS       |
| 5-fold on Wine                                                                                                                 | 178 samples tested once; mean accuracy at least 0.90                                 | PASS       |
| 10 random splits on Iris                                                                                                       | 300 test samples in total; accuracies between 0.8 and 1.0; results vary between runs | PASS       |
| k = 1 and runs = 0                                                                                                             | Throws invalid_argument                                                              | PASS       |
| test_oop: Classifier is abstract, GaussianNB derives from it, Classifier pointer gives accuracy 0.96 on Iris, bad input throws | All checks true                                                                      | PASS       |
| All 14 test programs, C++14 and C++17, -Wall -Wextra                                                                           | All PASS, no warnings                                                                | PASS       |

**Accuracy results (mean ± standard deviation)**

| **Experiment**                 | **Accuracy**    |
|--------------------------------|-----------------|
| Iris, 5-fold CV                | 0.9533 ± 0.0380 |
| Iris, 10 random splits         | 0.9500 ± 0.0324 |
| Wine, 5-fold CV                | 0.9663 ± 0.0307 |
| Wine, 10 random splits         | 0.9722 ± 0.0227 |
| Iris, full data (train = test) | 0.9600          |
| Wine, full data (train = test) | 0.9888          |

*Scikit-learn gives the same values on the same splits and smoothing; see reports/week3/week3.md.*

**5. Files submitted and Git record**

- include/group17-gnb/gaussian_nb.h

- include/group17-gnb/classifier.h

- include/group17-gnb/evaluation.h

- src/evaluation.cpp

- examples/main.cpp

- tests/test_evaluation.cpp

- tests/test_oop.cpp

| **Item**                                                 | **Answer** |
|----------------------------------------------------------|------------|
| Branch created from latest main                          | Yes        |
| Only my own files were changed (checked with git status) | Yes        |
| Tests passed before pushing                              | Yes        |
| Pull request link                                        |            |
| Reviewed and merged by                                   |            |

**6. Challenges I faced and how I solved them**

- Merge order. gaussian_nb.h now includes classifier.h, and evaluation.cpp needs Member 1's kFoldSplit and Member 4's summarize. If a pull request is merged too early, the build breaks. I wrote the order down (OOP/interface first, then Members 1 to 5, then evaluation).

- Matching scikit-learn. At first our variance smoothing used an absolute epsilon, so results differed from scikit-learn in the last decimals. Adding the relativeSmoothing option fixed this.

- Compile time. Building all 14 tests in C++17 was slow, so I compiled the source files once into object files and linked each test against them.

- Finding the OOP gap. While preparing the lecturer's assignment I noticed that the program had no inheritance or polymorphism to document. Instead of describing something that did not exist, I added the Classifier base class and a test for it.

**7. What I learned**

- Cross-validation gives a more honest accuracy than one train/test split, and the standard deviation shows how much it varies.

- Virtual functions and a base-class pointer allow the same code to work with any classifier; a virtual destructor is needed for safe deletion through the base pointer.

- Private and protected data stop other code from corrupting the model, and a class should check its own inputs.

**8. Plan for Week 4**

Delete the empty placeholder files, check that the CMake build and ctest work on a clean clone, write the README, and help finish the final report.

Name: PETER GOWRI STEPHEN Reg. No.: 25/U/0857 Signature: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_
