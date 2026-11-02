# Questions and Answers – Preparation

Each member should be able to answer the questions about their own part and the general questions.

## General
**Why Naive Bayes?** It is simple, fast, needs little data, and every step can be explained and checked by hand. It is a good first classifier to implement from scratch.

**What does "naive" mean?** It assumes the features are independent given the class. This is rarely exactly true, but the ranking of classes is often still right.

**Why Gaussian?** The features are continuous, and the normal distribution is the simplest model for them; only a mean and a variance per class and feature are needed.

**Why do you compare with scikit-learn?** It is a trusted reference. If our numbers equal its numbers, our implementation is correct.

**Why not just use a library?** The assignment was to build it from scratch to understand it; no library is used in the program, scikit-learn only checks it in a test script.

## Member 1 – data
**What is stratified splitting?** Each class is split in the same proportion, so the test set has all classes. **What does k-fold do?** Splits the data into k parts; each part is the test set once. **What does the loader reject?** Blank lines, rows with the wrong number of columns, non-numeric or infinite values.

## Member 2 – training
**How is the variance computed?** Divided by the number of samples of the class (as scikit-learn). **What is smoothing?** A small number added to the variance so it is never zero. **How do you know training is right?** Hand-calculated tests, scikit-learn values, and synthetic data from known Gaussians.

## Member 3 – prediction
**Why logarithms?** Products of many small numbers underflow to zero; sums of logs do not. **How do you get probabilities?** Softmax of the scores; subtract the maximum first to avoid overflow. **What if every score is minus infinity?** The priors are returned.

## Member 4 – metrics
**Accuracy versus balanced accuracy?** Balanced accuracy is the mean recall per class, so it is not fooled by unbalanced classes. **What is kappa?** Agreement beyond chance. **What is AUC?** The probability that a random positive sample scores higher than a random negative one; 0.5 is guessing, 1.0 is perfect. **Macro versus weighted average?** Plain mean over classes versus mean weighted by class size.

## Member 5 – testing
**What do your tests prove?** That the whole model equals scikit-learn on three datasets to about 1e-15. **Why do values differ in cross-validation?** Our folds are different from scikit-learn's, so only the overall level agrees.

## Member 6 – documents
**What did the team learn?** Agree interfaces first, test against a reference, small pull requests.

## Member 7 – integration
**Where are inheritance and polymorphism?** `GaussianNB` inherits from the abstract `Classifier`; a `Classifier*` calls the GNB `predict` through virtual functions. **What is encapsulation here?** The model data is private; only getters expose it. **How does CI work?** On each pull request GitHub builds and tests with C++14 and C++17. **How fast is it?** Linear in rows and features; 569,000 rows × 30 features train in about 0.57 s.

## Hard questions
**Why is Breast Cancer lower than Wine?** The features are strongly correlated, which breaks the independence assumption.
**Are the probabilities reliable?** They tend to be overconfident; the ranking (AUC 0.989) is more reliable than the exact values.
**What would you improve?** Feature scaling or transformation, removing correlated features, other distributions, calibration.
**Could it handle text or categories?** Not as it is; it needs a different likelihood (multinomial or categorical).
**What if a class is missing in training?** It can never be predicted.
