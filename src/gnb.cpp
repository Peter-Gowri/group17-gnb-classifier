// gnb_inference.cpp -- NATURINDA MACKLINE
#include <cmath>

#include "group17-gnb/gaussian_nb.h"

double GaussianNB::logGaussianPdf(double x, double mean, double var) {
    const double PI = 3.14159265358979323846;
    double diff = x - mean;
    return -0.5 * std::log(2.0 * PI * var) - (diff * diff) / (2.0 * var);
}
