// The dependency-free solver headers, found through the installed package, and
// one solve with each solver.
#include <HeaderOnlyMetis.h>
#include <LeftRightLU>
#include <MultifrontalQR>
#include <PointBlockLU>
#include <PointBlockOrdering.h>
#include <RobustLU>
#include <SupernodalLDLT>
#include <SupernodalLU>

#include <cstdio>
#include <vector>

template <typename Solver>
int solveWith(const char* name, const Eigen::SparseMatrix<double>& A) {
  const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(A.cols(), 1.0, 2.0);
  const Eigen::VectorXd b = A * x;
  Solver solver;
  solver.compute(A);
  const Eigen::VectorXd y = solver.solve(b);
  const bool ok = solver.info() == Eigen::Success && (y - x).norm() <= 1e-10 * x.norm();
  std::printf("%-16s %s\n", name, ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}

int main() {
  const int n = 200;
  std::vector<Eigen::Triplet<double>> entries;
  for (int i = 0; i < n; ++i) {
    entries.emplace_back(i, i, 4.0);
    if (i + 1 < n) {
      entries.emplace_back(i, i + 1, -1.0);
      entries.emplace_back(i + 1, i, -1.0);
    }
  }
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(entries.begin(), entries.end());

  using M = Eigen::SparseMatrix<double>;
  int failures = 0;
  failures += solveWith<Eigen::SupernodalLU<M>>("SupernodalLU", A);
  failures += solveWith<Eigen::LeftRightLU<M>>("LeftRightLU", A);
  failures += solveWith<Eigen::PointBlockLU<M>>("PointBlockLU", A);
  failures += solveWith<Eigen::SupernodalLDLT<M>>("SupernodalLDLT", A);
  failures += solveWith<Eigen::MultifrontalQR<M>>("MultifrontalQR", A);
  failures += solveWith<Eigen::RobustLU<M>>("RobustLU", A);
  return failures != 0;
}
