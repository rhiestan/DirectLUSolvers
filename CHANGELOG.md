# Changelog

## 1.0.0

First release.

### Solvers

- `SupernodalLU`: PaStiX-style supernodal sparse LU with static pivoting and refinement.
- `LeftRightLU`: PARDISO-style LU with a barrier-free dynamic scheduler, in-block complete
  pivoting, block triangular form and support for unsymmetric nonzero patterns.
- `PointBlockLU`: scalar left-looking LU with partial pivoting and refactorization replay.
- `SupernodalLDLT`: supernodal `LDL^T` with Bunch-Kaufman 2x2 pivots and inertia.
- `MultifrontalQR`: rank-revealing sparse QR with verified rank decisions; least-squares and
  minimum-norm solutions.
- `RobustLU`: a fallback ladder over the above, reporting what it tried and why it stopped.
- `HeaderOnlyMetisOrdering` and `PointBlockOrdering`: orderings with nothing to link.

### Properties

- Header-only; needs Eigen 3.4.0 or later and C++17. TBB, OpenMP, METIS, MKL and PARDISO are
  opt-in.
- `solve()` measures the true residual and downgrades `info()` to `NumericalIssue` instead of
  returning a bad answer quietly. Non-finite results are reported the same way, including for
  `MultifrontalQR`.
- Right-hand sides are judged and refined column by column, so a large column cannot hide a badly
  solved small one.
- Works with Boost.Multiprecision and mpfix scalars (mpfix 0.1.0 or later; CI uses v0.2.2).
- Installs as a CMake package (`find_package(DirectLUSolvers)`).
- `RobustLU` keeps the refinement settings it found when an extended-precision re-solve is
  rejected.

### Licensing

- MPL-2.0. `src/HeaderOnlyMetis/` is translated from METIS and GKlib and keeps their licenses
  (Apache-2.0, BSD-3-Clause); its quicksort is `std::stable_sort`. See `THIRD-PARTY-NOTICES.md`.

### Testing

- CTest suites with fill-regression baselines, the checked-in SuiteSparse corpus, and a
  ThreadSanitizer job. CI runs on Linux (g++, clang++) and Windows (MSVC), and against Eigen
  3.4.0.
- `corpus_solvers`, `corpus_run.py` and `corpus_report.py` run and compare all solvers, including
  PARDISO, UMFPACK, KLU and CHOLMOD, over the full SuiteSparse collection (local use only;
  UMFPACK and CHOLMOD are GPL, so do not distribute that binary).

### Known limitations

See the README.
