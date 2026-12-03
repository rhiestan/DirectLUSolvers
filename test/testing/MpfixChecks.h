// What the translation units of test_mpfix share. Each of them instantiates
// every solver check for ONE scalar type: all four in a single unit take over
// 10 GB of compiler memory with g++.

#ifndef DIRECTLUSOLVERS_TEST_TESTING_MPFIX_CHECKS_H
#define DIRECTLUSOLVERS_TEST_TESTING_MPFIX_CHECKS_H

// In place of mpfix/eigen.h: also routes the refinement residuals through an
// mpfix::Float of twice the precision (ExtendedPrecision).
#include <MpfixSupport>

#include <limits>
#include <type_traits>

#include "testing/Check.h"
#include "testing/MultiprecisionChecks.h"

template <>
struct mp_checks::ScalarName<mpfix::binary128> {
  static constexpr const char* value = "binary128";
};
template <>
struct mp_checks::ScalarName<mpfix::binary256> {
  static constexpr const char* value = "binary256";
};
template <>
struct mp_checks::ScalarName<mpfix::binary512> {
  static constexpr const char* value = "binary512";
};

namespace mpfix_checks {

// Reference for the residual sums: well beyond binary512's 978-bit accumulator.
using Ref = mpfix::Float<2048, 29>;

template <typename T>
constexpr bool accumulatesWide() {
  using Wide = typename Eigen::left_right_lu::ExtendedPrecision<T>::type;
  return std::numeric_limits<Wide>::digits >= 2 * std::numeric_limits<T>::digits &&
         std::numeric_limits<Wide>::max_exponent >= std::numeric_limits<T>::max_exponent &&
         std::numeric_limits<Wide>::min_exponent <= std::numeric_limits<T>::min_exponent;
}

template <typename T>
void runAll() {
  mp_checks::extendedResidualAccuracy<T, Ref>();
  mp_checks::runQR<T>();
  mp_checks::runLU<T>();
  mp_checks::runOthers<T>();
}

}  // namespace mpfix_checks

#endif  // DIRECTLUSOLVERS_TEST_TESTING_MPFIX_CHECKS_H
