// reference_values.h -- MEMBER 5.
// Expected results for the full Iris dataset (150 rows), taken from scikit-learn:
//   GaussianNB(var_smoothing=0).fit(X, y)  ->  class_prior_, theta_ (means), var_ (variances)
// Our C++ results must match these. Classes: 0=setosa, 1=versicolor, 2=virginica.
#pragma once

namespace ref {
const double priors[3] = {1.0 / 3, 1.0 / 3, 1.0 / 3};

const double means[3][4] = {
    {5.006, 3.428, 1.462, 0.246},
    {5.936, 2.770, 4.260, 1.326},
    {6.588, 2.974, 5.552, 2.026}};

const double variances[3][4] = {
    {0.121764, 0.140816, 0.029556, 0.010884},
    {0.261104, 0.096500, 0.216400, 0.038324},
    {0.396256, 0.101924, 0.298496, 0.073924}};
}  // namespace ref
