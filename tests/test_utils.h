// test_utils.h -- MEMBER 5. Tiny test helpers (no external library needed).
#pragma once
#include <cmath>
#include <iostream>

inline int& failCount() { static int n = 0; return n; }

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; \
            ++failCount();                                                       \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        double _a = (a), _b = (b);                                               \
        if (std::fabs(_a - _b) > (tol)) {                                        \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #a " = " \
                      << _a << ", expected " << _b << "\n";                      \
            ++failCount();                                                       \
        }                                                                        \
    } while (0)

// Call at the end of main(): returns 0 if everything passed.
inline int finishTests(const char* name) {
    if (failCount() == 0) std::cout << "[PASS] " << name << "\n";
    else std::cout << "[FAIL] " << name << " (" << failCount() << " failures)\n";
    return failCount() == 0 ? 0 : 1;
}
