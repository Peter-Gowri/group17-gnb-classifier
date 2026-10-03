// test_inference.cpp -- NATURINDA MACKLINE
#include <cmath>

#include "group17-gnb/gaussian_nb.h"
#include "test_utils.h"

int main() {
    // x == mean, var == 1  ->  -0.5*log(2*pi) = -0.91893853...
    CHECK_NEAR(GaussianNB::logGaussianPdf(0.0, 0.0, 1.0), -0.9189385332, 1e-9);
    // Same thing, shifted
    CHECK_NEAR(GaussianNB::logGaussianPdf(5.0, 5.0, 1.0), -0.9189385332, 1e-9);
    // One standard deviation away: subtract an extra 0.5
    CHECK_NEAR(GaussianNB::logGaussianPdf(1.0, 0.0, 1.0), -1.4189385332, 1e-9);
    // Wider spread -> lower peak: var=4 gives -0.5*log(2*pi*4)
    CHECK_NEAR(GaussianNB::logGaussianPdf(0.0, 0.0, 4.0), -0.5 * std::log(2 * 3.14159265358979323846 * 4.0), 1e-9);
    // Density must be higher near the mean than far from it
    CHECK(GaussianNB::logGaussianPdf(0.1, 0.0, 1.0) > GaussianNB::logGaussianPdf(3.0, 0.0, 1.0));
    return finishTests("test_inference");
}
