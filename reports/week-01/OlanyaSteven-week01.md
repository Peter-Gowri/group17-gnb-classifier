# Week 1 Contribution – Training: Priors, Means and Variances

**Member:** Olanya Steven (Member 2)
**Project:** Machine Learning 9 – Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++
**Group:** 17
**Week:** 1
**Task:** Training module (Dataset: Iris)
**Files:** `src/gnb_training.cpp`, `tests/test_training.cpp`

## 1. Objective

A Gaussian Naive Bayes classifier decides using three kinds of numbers learned from the training data: how common each class is (the prior), the typical value of each feature in each class (the mean), and how spread out those values are (the variance). My objective in Week 1 was to compute these three things correctly and to prove they match scikit-learn on the Iris dataset.

## 2. What I implemented

Three public member functions of the `GaussianNB` class (declared by Peter in `gaussian_nb.h`):

1. `computePriors(y)`: the prior of each class.
2. `computeMeans(X, y)`: the mean of every feature inside every class.
3. `computeVariances(X, y)`: the variance of every feature inside every class, with a small epsilon added.

I also wrote `tests/test_training.cpp`, which checks them.

## 3. How it works (with worked examples)

Let N be the number of training samples, N_c the number in class c, and x_ij the value of feature j in sample i.

**Prior.** P(c) = N_c / N. Iris has 150 samples, 50 per class, so every prior is 50 / 150 = 1/3. The code counts how often each class id appears in `y` and divides by N.

**Mean.** mean_cj = (1 / N_c) × (sum of x_ij over the samples of class c). The code adds every sample's values into the row of its class and divides each row by the class count. Hand-checkable example from the test (one feature, two classes):

| Class | Values | Mean |
|---|---|---|
| 0 | 1, 3, 2 | (1 + 3 + 2) / 3 = 2 |
| 1 | 10, 14, 12 | (10 + 14 + 12) / 3 = 12 |

**Variance.** var_cj = (1 / N_c) × (sum of (x_ij − mean_cj)² over the samples of class c). Same example:

- Class 0: ((1−2)² + (3−2)² + (2−2)²) / 3 = 2 / 3 = **0.6667**
- Class 1: ((10−12)² + (14−12)² + (12−12)²) / 3 = 8 / 3 = **2.6667**

I divide by N_c (the population variance), not by N_c − 1, because that is what scikit-learn uses. A real case from Iris: the 50 setosa petal lengths have mean 1.462 and the squared distances from the mean add up to 1.4778, so the variance is 1.4778 / 50 = **0.029556**. This equals the reference value; dividing by 49 would give 0.030159 and fail the test.

**Why epsilon is added.** The Gaussian formula that comes later divides by the variance. If a feature is constant inside a class (for example the values 5 and 5), its variance is exactly 0. After computing each variance the code therefore adds a small epsilon (default 1e-9, set in the constructor): for the constant example the variance becomes 1e-9 instead of 0, and for the hand example 0.6667 becomes 0.6666666677. In the Iris test the epsilon is set to 0 so the numbers can be compared with scikit-learn's reference values exactly.

**Order of the calls.** `computeVariances()` needs the means, so it throws `std::logic_error` ("Call computeMeans() before computeVariances()") if `computeMeans()` has not run. `computeMeans()` throws `std::invalid_argument` when X is empty or X and y have different lengths, and `computePriors()` throws it for an empty label list.

## 4. The tests

`tests/test_training.cpp` has two parts:

1. **The small hand example above.** It checks the prior of class 0 is 0.5 and the two means are 2 and 12 (tolerance 1e-12).
2. **The full Iris file against scikit-learn.** It trains on all 150 rows and compares the 3 priors, the 12 means and the 12 variances with `reference_values.h`, the values produced by scikit-learn's `GaussianNB(var_smoothing=0)` (prepared by Lyndon), all to within 1e-9.

The test compiles without warnings in C++14 with `-Wall -Wextra` and prints `[PASS] test_training`.

## 5. Challenges and limits of the Week 1 code

- **Population or sample variance.** The two formulas differ by a small amount (0.029556 against 0.030159 for setosa petal length), and only the population version matches scikit-learn.
- **Zero variance.** A constant feature gives variance 0, which is why the epsilon exists.
- **A class number with no samples.** If the class ids are, for example, 0 and 2, class 1 gets prior 0, mean 0 and variance 0. These numbers are meaningless, but harmless because its prior is 0; the prediction code written later gives such a class no chance.
- **Negative class ids are not checked.** A label such as −1 would write outside the vector (found later with AddressSanitizer). The Week 2 `fit()` rejects negative ids before calling these functions.
- **The three calls must be made in the right order by hand.** Week 2's `fit()` removes that burden by running them in order.

## 6. What I learned

- The mean and variance of each feature are computed separately for each class, so the training data must be grouped by class first.
- A model's numbers should be compared with an independent source; the scikit-learn reference caught the choice of dividing by N.
- Small details such as dividing by N or N − 1, or adding an epsilon, change the results, so every choice needs a reason.

## 7. Class Structure

- Class used: `GaussianNB` (declared by Peter in `gaussian_nb.h`; I implemented three of its functions).
- Private data members I write to: `priors_`, `means_`, `variances_`, `numClasses_`, `numFeatures_`; I read `epsilon_`.
- Public functions I implemented: `computePriors()`, `computeMeans()`, `computeVariances()`. The constructor and the read-only accessors `priors()`, `means()`, `variances()` come from the header.
- Why private: nothing outside the class can overwrite the learned numbers directly, so they can only be set by these checked functions. Other code reads them through the `const` accessors.
- How it is used: `test_training.cpp` calls the three functions in order and then reads the results through the accessors. From Week 2 on, `fit()` calls them.

## 8. Summary

1. `computePriors()`, `computeMeans()` and `computeVariances()` compute the prior, mean and population variance of each class, and add epsilon to the variances.
2. Worked example: class 0 {1, 3, 2} has mean 2 and variance 0.6667; Iris setosa petal length has mean 1.462 and variance 0.029556.
3. All 3 priors, 12 means and 12 variances on Iris match scikit-learn to within 1e-9.
4. Known limits: negative class ids and call order are not checked in Week 1; both were handled in `fit()` in Week 2.

## References

1. Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill. Chapter 6: Bayesian Learning.
2. scikit-learn developers. (n.d.). *sklearn.naive_bayes.GaussianNB* (attributes `class_prior_`, `theta_`, `var_`; parameter `var_smoothing`). https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
3. Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179–188.
4. cppreference.com. (n.d.). *std::max_element*, *std::invalid_argument*, *std::logic_error*. https://en.cppreference.com/

