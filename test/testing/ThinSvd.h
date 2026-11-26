// The dense reference SVD of the test suites, spelled for both Eigen 3.4, which
// takes the computation options at run time, and Eigen 5, which takes them as a
// template argument.

#ifndef DIRECTLUSOLVERS_TEST_TESTING_THIN_SVD_H
#define DIRECTLUSOLVERS_TEST_TESTING_THIN_SVD_H

#include <Eigen/Dense>

namespace lu_testing {

/** JacobiSVD of  A with thin U and V. */
template <typename Derived>
auto thinSvd(const Eigen::MatrixBase<Derived>& A) {
  using Matrix = typename Derived::PlainObject;
#if EIGEN_VERSION_AT_LEAST(3, 4, 90)
  return Eigen::JacobiSVD<Matrix, Eigen::ComputeThinU | Eigen::ComputeThinV>(A.derived());
#else
  return Eigen::JacobiSVD<Matrix>(A.derived(), Eigen::ComputeThinU | Eigen::ComputeThinV);
#endif
}

}  // namespace lu_testing

#endif  // DIRECTLUSOLVERS_TEST_TESTING_THIN_SVD_H
