// SupernodalLU - a sparse direct LU solver for Eigen using PaStiX-style
// supernodal block algorithms (see pastix_algorithms.md).
//
// Scope of this implementation:
//   * General (unsymmetric) values with a SYMMETRIC nonzero pattern.
//   * LU factorization with STATIC pivoting (no row interchanges); small pivots
//     are bumped to a threshold (automatic by default) to preserve the static
//     block structure. The accuracy lost to that perturbation is recovered by
//     iterative refinement, applied automatically during solve().
//   * Single-threaded, no MPI. Modeled on the public interface of
//     Eigen::SparseLU so it can be used as a drop-in solver.
//
// Pipeline (mirrors Eigen's analyzePattern / factorize split):
//   analyzePattern : ordering -> elimination tree -> postorder -> supernode
//                    detection -> symbolic block factorization (structure of L/U)
//   factorize      : scatter values -> left-looking supernodal numeric factorization
//   solve          : block forward (L) and backward (U) substitution
//
// What is checked at the boundaries (in release builds too, none of it relies
// on eigen_assert):
//   * analyzePattern() declines a non-square matrix (InvalidInput) and retires
//     any previous factorization (isFactorized() becomes false).
//   * factorize() declines (InvalidInput) a call before analyzePattern(), a
//     matrix of another size than the analyzed one, a non-finite value, and a
//     nonzero outside the analyzed pattern.
//   * A solve without a successful factorization -- through solve(), the
//     transpose()/adjoint() views or the matrixL()/matrixU() proxies -- returns
//     NaN with NumericalIssue; the determinant queries return NaN.
//   * solve() judges its residual per right-hand side; the worst column decides.
//
// This Source Code Form is licensed under the Mozilla Public License v.2.0,
// matching the surrounding Eigen code it integrates with.

#ifndef SUPERNODAL_LU_H
#define SUPERNODAL_LU_H

#include <Eigen/SparseCore>
#include <Eigen/OrderingMethods>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "SupernodalLUSupport.h"
#include "SupernodalLUSymbolic.h"
#include "SupernodalLUExecutor.h"
#include "SupernodalLUMatching.h"
#include "SupernodalLUMC64.h"

namespace Eigen {
namespace supernodal_lu {
// Method used by solve() to refine the direct factor solve.
//   None                 - return the raw factor solve.
//   IterativeRefinement  - stationary refinement x += M^{-1}(b - A x).
//   BiCGStab             - Krylov (BiCGStab) preconditioned by the LU factors;
//                          robust where stationary refinement stalls/diverges.
enum class Refinement { None, IterativeRefinement, BiCGStab };
}  // namespace supernodal_lu

/** \class SupernodalLUTransposeView
 * \brief Solve expression for the transpose (Conjugate=false) or adjoint
 *        (Conjugate=true) of a factored SupernodalLU, returned by
 *        SupernodalLU::transpose() / adjoint(). Mirrors Eigen::SparseLU's
 *        SparseLUTransposeView. The only supported operation is solve(). */
template <bool Conjugate, typename SolverType>
class SupernodalLUTransposeView
    : public SparseSolverBase<SupernodalLUTransposeView<Conjugate, SolverType>> {
  typedef SparseSolverBase<SupernodalLUTransposeView<Conjugate, SolverType>> APIBase;
  using APIBase::m_isInitialized;

 public:
  typedef typename SolverType::Scalar Scalar;
  typedef typename SolverType::StorageIndex StorageIndex;
  typedef typename SolverType::MatrixType MatrixType;
  typedef typename SolverType::OrderingType OrderingType;

  enum {
    ColsAtCompileTime = MatrixType::ColsAtCompileTime,
    MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
  };

  using APIBase::_solve_impl;

  SupernodalLUTransposeView() = default;
  // Spelled out because Eigen 3.4's SparseSolverBase is noncopyable, and
  // transpose() / adjoint() return the view by value.
  SupernodalLUTransposeView(const SupernodalLUTransposeView& other) : APIBase(), m_solver(other.m_solver) {
    this->m_isInitialized = other.m_isInitialized;
  }

  void setSolver(SolverType* solver) { m_solver = solver; }
  void setIsInitialized(bool isInitialized) { this->m_isInitialized = isInitialized; }

  template <typename Rhs, typename Dest>
  void _solve_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& x) const {
    eigen_assert(m_solver && "the view must be attached to a solver");
    m_solver->template _solve_transposed_impl<Conjugate>(b, x);
  }

  inline Index rows() const { return m_solver->rows(); }
  inline Index cols() const { return m_solver->cols(); }

 private:
  SolverType* m_solver = nullptr;
};

/** \class SupernodalLU
 * \brief Supernodal sparse direct LU factorization for general matrices with a
 *        symmetric nonzero pattern.
 *
 * \tparam MatrixType_   A column-major Eigen::SparseMatrix<Scalar, ColMajor, StorageIndex>.
 * \tparam OrderingType_ A fill-reducing ordering functor (default AMDOrdering).
 * \tparam Executor_     A parallel-execution backend (default SerialExecutor);
 *                       see SupernodalLUExecutor.h. Controls how the numeric
 *                       factorization is parallelized over the elimination tree.
 *
 * Typical usage (identical to Eigen::SparseLU):
 * \code
 *   SupernodalLU<SparseMatrix<double>> solver;
 *   solver.compute(A);
 *   x = solver.solve(b);
 * \endcode
 *
 * To factor in parallel with the bundled std::thread pool:
 * \code
 *   SupernodalLU<SparseMatrix<double>, AMDOrdering<int>,
 *                supernodal_lu::StdThreadExecutor> solver;
 * \endcode
 */
template <typename MatrixType_, typename OrderingType_ = AMDOrdering<typename MatrixType_::StorageIndex>,
          typename Executor_ = supernodal_lu::SerialExecutor>
class SupernodalLU : public SparseSolverBase<SupernodalLU<MatrixType_, OrderingType_, Executor_>> {
 protected:
  typedef SparseSolverBase<SupernodalLU<MatrixType_, OrderingType_, Executor_>> Base;
  using Base::m_isInitialized;

 public:
  typedef MatrixType_ MatrixType;
  typedef OrderingType_ OrderingType;
  typedef Executor_ Executor;
  typedef typename MatrixType::Scalar Scalar;
  typedef typename MatrixType::RealScalar RealScalar;
  typedef typename MatrixType::StorageIndex StorageIndex;
  typedef PermutationMatrix<Dynamic, Dynamic, StorageIndex> PermutationType;

  enum {
    ColsAtCompileTime = MatrixType::ColsAtCompileTime,
    MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
  };

  using Base::_solve_impl;

  SupernodalLU() { init(); }
  explicit SupernodalLU(const MatrixType& matrix) {
    init();
    compute(matrix);
  }

  // --- main driver ----------------------------------------------------------

  void analyzePattern(const MatrixType& matrix);
  void factorize(const MatrixType& matrix);

  void compute(const MatrixType& matrix) {
    analyzePattern(matrix);
    factorize(matrix);
  }

  // --- solve (used by SparseSolverBase::solve) ------------------------------

  template <typename Rhs, typename Dest>
  void _solve_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& x) const;

  // --- queries --------------------------------------------------------------

  inline Index rows() const { return m_size; }
  inline Index cols() const { return m_size; }

  /** \returns the status of the last operation. After compute()/factorize() this
   *  is Success unless the factorization broke down (singular: NumericalIssue) or
   *  the input was declined (InvalidInput: a non-square matrix, a non-finite
   *  value, or a factorize() matrix of another size or with a nonzero outside the
   *  pattern analyzePattern() saw). After solve() it is downgraded to
   *  NumericalIssue if the computed solution failed the honesty check
   *  (non-finite, or relative residual above solveFailureThreshold()) — so a
   *  usable-looking result is never silently returned for an unsolvable system.
   *  A subsequent solve() with a good right-hand side restores Success. */
  ComputationInfo info() const { return m_info; }

  /** \returns true while a successful numeric factorization of the analyzed
   *  pattern is available. This is the guard for solve(): a solve without one
   *  (never factorized, factorization declined or singular, or analyzePattern()
   *  called since) returns NaN with NumericalIssue instead of reading factors
   *  that do not exist. Unlike info() it is NOT affected by a failed solve, so
   *  the factors stay usable for further right-hand sides. */
  bool isFactorized() const { return m_factorized; }

  /** Describes the last failure; empty after a successful operation. */
  const std::string& lastErrorMessage() const { return m_lastError; }

  /** Row permutation mapping original rows to the internal (factored) numbering.
   *  This folds the maximum-transversal matching together with the fill-reducing
   *  ordering + postordering, so it differs from the column permutation whenever
   *  matching() reorders rows (it equals colsPermutation() when matching is off
   *  or is the identity). */
  const PermutationType& rowsPermutation() const { return m_rowPermutation; }
  /** Column permutation chosen by the ordering + postordering. */
  const PermutationType& colsPermutation() const { return m_permutation; }

  /** Magnitude below which a diagonal pivot is replaced (static pivoting).
   *  By default the threshold is chosen automatically at factorization time as
   *  sqrt(epsilon) * max|A_ij|, which steps over zero/tiny pivots while barely
   *  perturbing well-conditioned matrices. Pass any value (including 0, to
   *  disable replacement) to override the automatic choice. */
  void setStaticPivotThreshold(const RealScalar& threshold) {
    m_staticPivotThreshold = threshold;
    m_thresholdIsAuto = false;
  }
  /** Eigen::SparseLU-compatible alias. */
  void setPivotThreshold(const RealScalar& threshold) { setStaticPivotThreshold(threshold); }

  /** Number of pivots that were replaced during the last factorization. */
  Index replacedPivots() const { return m_replacedPivots; }

  /** Maximum number of iterative-refinement steps applied during solve().
   *  Refinement cheaply recovers the accuracy lost to static pivoting by
   *  reusing the stored factors; it stops early once the relative residual
   *  meets refinementTolerance() or stops improving. Default 5; set 0 to
   *  disable. */
  void setMaxIterativeRefinements(Index iters) { m_maxRefinementIterations = iters; }
  Index maxIterativeRefinements() const { return m_maxRefinementIterations; }

  /** Relative-residual target ||b - A x|| / ||b|| at which refinement stops.
   *  Default is the working precision (NumTraits epsilon). */
  void setRefinementTolerance(const RealScalar& tol) { m_refinementTolerance = tol; }
  RealScalar refinementTolerance() const { return m_refinementTolerance; }

  /** Refinement method used by solve(). Default BiCGStab (LU-preconditioned
   *  Krylov), which is robust where stationary refinement diverges. */
  void setRefinementMethod(supernodal_lu::Refinement method) { m_refinementMethod = method; }
  supernodal_lu::Refinement refinementMethod() const { return m_refinementMethod; }

  /** Number of refinement steps actually taken by the last solve(). */
  Index iterativeRefinements() const { return m_lastRefinementIterations; }

  /** Relative-residual ceiling above which solve() reports failure (NumericalIssue).
   *  After every solve the true relative residual ||b - A x|| / ||b|| is measured
   *  against the original A; if it exceeds this threshold (or the solution is
   *  non-finite) info() becomes NumericalIssue instead of silently returning a
   *  bad answer. The default (1e-6) flags genuinely broken solves — e.g. a matrix
   *  whose diagonal is unusable so every static pivot is replaced — while leaving
   *  ordinary, well-converged solves reported as Success. */
  void setSolveFailureThreshold(const RealScalar& tol) { m_solveFailureThreshold = tol; }
  RealScalar solveFailureThreshold() const { return m_solveFailureThreshold; }

  /** The relative residual ||b - A x|| / ||b|| measured by the last solve(),
   *  against the original (unscaled) matrix. With several right-hand sides
   *  this is the largest of the per-column ratios, so it describes the worst
   *  column rather than an average the largest column would dominate. */
  RealScalar solveResidual() const { return m_lastSolveRelativeResidual; }

  /** Amalgamation (relaxed supernodes): merge fundamental supernodes along
   *  elimination-tree paths into larger dense panels for better BLAS-3
   *  efficiency, at the cost of a bounded number of explicit structural zeros.
   *  Merging is applied during analyzePattern().
   *
   *  A path-continuation boundary is merged when EITHER the supernode being
   *  closed is narrower than relaxedSize columns, OR the merge step introduces
   *  no more than maxZeroRows extra (logically zero) off-diagonal rows per
   *  column. Set relaxedSize = 1 and maxZeroRows = 0 to recover the pure
   *  fundamental-supernode partition (no amalgamation). */
  void setAmalgamation(Index relaxedSize, Index maxZeroRows) {
    m_relaxedSize = relaxedSize;
    m_maxAmalgamationZeroRows = maxZeroRows;
  }
  Index relaxedSize() const { return m_relaxedSize; }
  Index maxAmalgamationZeroRows() const { return m_maxAmalgamationZeroRows; }

  /** Relative amalgamation tolerance: a path-continuation boundary is also merged
   *  when the extra (logically zero) off-diagonal rows it introduces are at most
   *  this fraction of the rows the supernode already carries. This coarsens the
   *  supernode partition of dense-ish factorizations — where a wide panel already
   *  has many off-diagonal rows, so a few more are negligible fill but the larger
   *  panels sharply reduce per-supernode bookkeeping/dispatch overhead. It barely
   *  affects sparse matrices (few rows -> the absolute rule already governs).
   *  Default 0.3; set 0 to use only the absolute (relaxedSize/maxZeroRows) rule. */
  void setAmalgamationFillFraction(double fraction) { m_amalgamationFillFraction = fraction; }
  double amalgamationFillFraction() const { return m_amalgamationFillFraction; }

  /** Supernode splitting: cap supernode width at maxBlockSize columns by forcing
   *  extra boundaries (PaStiX MAX_BLOCKSIZE). Splitting adds NO fill (it only
   *  relocates inter-block entries) and keeps dense panels at a cache-friendly
   *  size; it also improves parallel load balance (finer, more uniform tasks).
   *  Default 128; 0 = unlimited (no splitting). Applied during analyzePattern(). */
  void setMaxBlockSize(Index maxBlockSize) { m_maxBlockSize = maxBlockSize; }
  Index maxBlockSize() const { return m_maxBlockSize; }

  /** Intra-supernode parallelism. Levels of the elimination tree with fewer
   *  supernodes than worker lanes (the big separator supernodes near the root,
   *  which dominate the serial tail) leave most of the machine idle under
   *  supernode-level parallelism. When on (default), such narrow levels run
   *  their supernodes sequentially and instead parallelize INSIDE each one: the
   *  Schur-update GEMMs are chunked by disjoint output rows/columns and the two
   *  off-diagonal panel TRSMs by independent rows/columns. Chunks partition the
   *  output and leave every element's arithmetic unchanged, so results remain
   *  bit-identical to the serial factorization. No effect with a serial
   *  executor. */
  void setIntraSupernodeParallelism(bool on) { m_intraParallel = on; }
  bool intraSupernodeParallelism() const { return m_intraParallel; }

  /** Dispatch the forward/backward triangular sweeps of solve() across the
   *  Executor (default on; no effect with SerialExecutor). Supernodes within one
   *  elimination-tree level write disjoint rows, so they run concurrently; the
   *  forward sweep switches to an equivalent gather formulation to make that
   *  true (see applyInverseL). Results are unchanged either way -- each element
   *  accumulates its updates in the same order as the serial sweep.
   *
   *  Small systems stay serial regardless: a fork-join dispatch costs tens of
   *  microseconds and a sweep issues one per level, so below a work threshold
   *  the dispatches would cost more than the substitution. */
  void setParallelSolve(bool on) { m_parallelSolve = on; }
  bool parallelSolve() const { return m_parallelSolve; }

  /** Row/column equilibration (Ruiz). When on (default), factorize() scales the
   *  matrix to A~ = Dr*A*Dc so rows/columns have comparable magnitude, which
   *  improves conditioning, reduces bumped static pivots, and improves backward
   *  stability. Scaling is folded transparently into solve()/transpose()/
   *  determinant(), which all operate on the original A. */
  void setEquilibration(bool on) { m_equilibrate = on; }
  bool equilibration() const { return m_equilibrate; }

  /** Maximum-transversal matching (MC64-style). When on (default), analyzePattern()
   *  permutes large-magnitude entries onto the diagonal BEFORE the symbolic
   *  factorization (à la SuperLU_DIST / MUMPS), giving a zero-free, well-scaled
   *  diagonal so the static-pivot threshold rarely fires. This is the key
   *  robustness ingredient for matrices with a numerically weak or structurally
   *  zero diagonal (e.g. unsymmetric circuit matrices); it is a pure row
   *  permutation and does not change the static block structure. The matched
   *  pattern is symmetrized internally. */
  void setMatching(bool on) {
    m_matchingMethod = on ? supernodal_lu::MatchingMethod::Transversal
                          : supernodal_lu::MatchingMethod::None;
  }
  bool matching() const { return m_matchingMethod != supernodal_lu::MatchingMethod::None; }

  /** Select which matching algorithm places large entries on the diagonal.
   *
   *  `Transversal` (default) is the cheap magnitude-greedy transversal. It is
   *  NOT guaranteed to improve on the un-permuted diagonal, and on this
   *  project's SuiteSparse corpus it makes four otherwise-solvable matrices
   *  unsolvable -- see doc/SupernodalLU.md.
   *
   *  `MC64` is the exact maximum-product assignment (Duff & Koster), which by
   *  construction can never choose a worse diagonal than any other permutation,
   *  and additionally supplies dual scaling factors that make every matched
   *  diagonal entry exactly 1 with no entry above 1. It costs O(n) shortest-path
   *  searches instead of one greedy pass, which is why it is not the default;
   *  turn it on when a solve fails or when robustness matters more than
   *  analysis time. */
  void setMatchingMethod(supernodal_lu::MatchingMethod method) { m_matchingMethod = method; }
  supernodal_lu::MatchingMethod matchingMethod() const { return m_matchingMethod; }
  /** True if the last matching produced a full zero-free diagonal (perfect
   *  transversal). False indicates a structurally singular matrix. */
  bool matchingIsPerfect() const { return m_matchingIsPerfect; }

  /** Restricted (in-block) pivoting. When on (default), the dense diagonal block
   *  of each supernode is factored with partial pivoting CONFINED to that block
   *  (row swaps stay within the already-allocated dense block, so the global
   *  symbolic structure — and BLAS-3 / tree parallelism — are preserved). This
   *  makes the diagonal block numerically robust without the dynamic structure
   *  growth of true partial pivoting. Combined with matching() it removes the
   *  dead-diagonal failure mode that pure static pivoting cannot handle. */
  void setDiagonalPivoting(bool on) { m_diagonalPivoting = on; }
  bool diagonalPivoting() const { return m_diagonalPivoting; }
  /** The computed scaling vectors (original numbering), valid after factorize().
   *  A~ = diag(rowScaling()) * A * diag(colScaling()). */
  const std::vector<RealScalar>& rowScaling() const { return m_rowScale; }
  const std::vector<RealScalar>& colScaling() const { return m_colScale; }

  /** Access the parallel-execution backend (e.g. to configure its thread count
   *  for a stateful Executor). The factorization is dispatched through it. */
  Executor& executor() { return m_executor; }
  const Executor& executor() const { return m_executor; }

  Index nnzL() const { return m_nnzL; }
  Index nnzU() const { return m_nnzU; }
  Index supernodeCount() const { return static_cast<Index>(m_supernodes.size()); }

  /** Predicted total scalars in the L and U factor arenas, computable right
   *  after analyzePattern() and BEFORE factorize() allocates them. Each L panel
   *  is (width+offDiag)*width (packed diagonal block + lower panel) and each U
   *  panel is width*offDiag; the sum, times sizeof(Scalar), is the factor memory
   *  factorize() is about to request. Use it to gauge memory or bail out on an
   *  infeasible fill without attempting the allocation. Valid after
   *  analyzePattern(). (nnzL()/nnzU() report the same structure post-factorize.) */
  Index predictedFactorNonzeros() const {
    Index total = 0;
    for (const Supernode& sn : m_supernodes) {
      const Index w = sn.width(), r = sn.offDiagonalRowCount;
      total += (w + r) * w + w * r;
    }
    return total;
  }

  /** Fail-fast fill guard. A symmetric-pattern factorization can require far more
   *  fill than an unsymmetric solver on matrices that lack good vertex separators
   *  (e.g. some 3D FEM systems): the predicted L/U factor can reach hundreds of
   *  GB where Eigen::SparseLU / PARDISO stay sub-GB. When `limit` (in scalars;
   *  memory is limit*sizeof(Scalar)) is > 0, factorize() compares it against
   *  predictedFactorNonzeros() -- computed from the symbolic structure alone, in
   *  milliseconds -- and, if exceeded, ABORTS BEFORE allocating the arenas,
   *  setting info()==NumericalIssue and a descriptive lastErrorMessage() instead
   *  of attempting a doomed multi-hundred-GB allocation. Default 0 (off):
   *  behavior is unchanged unless you set a limit. */
  void setMaxFactorNonzeros(Index limit) { m_maxFactorNonzeros = limit; }
  Index maxFactorNonzeros() const { return m_maxFactorNonzeros; }

  /** Number of elimination-tree levels (parallel scheduling steps). */
  Index levelCount() const { return static_cast<Index>(m_levelGroups.size()); }
  /** Supernodes in the widest level — an upper bound on usable concurrency. */
  Index widestLevel() const {
    Index w = 0;
    for (const auto& g : m_levelGroups) w = std::max<Index>(w, static_cast<Index>(g.size()));
    return w;
  }

  /** \returns the determinant of the original matrix A. The factored matrix is
   *  the equilibrated A~ = Dr*A*Dc, so det(A) = det(A~) / (prod Dr * prod Dc).
   *
   *  Both products are accumulated as mantissa * 2^exponent, so the result
   *  overflows or underflows only when det(A) itself is outside the
   *  representable range -- not because a running product of pivots or of
   *  scaling factors passed through it on the way (a diagonal alternating
   *  1e5 and 1e-5 has determinant 1, and a plain product sees inf long before
   *  the end). When any pivot was replaced by static pivoting, this is the
   *  determinant of the perturbed operator that was factored, not of A. */
  Scalar determinant() const {
    if (!m_factorized) return Scalar(NumTraits<RealScalar>::quiet_NaN());
    Scalar mantissa(1);
    long exponent = 0;
    for (StorageIndex s = 0; s < static_cast<StorageIndex>(m_supernodes.size()); ++s) {
      const ConstStridedPanel diag = diagBlock(s);
      for (Index k = 0; k < diag.rows(); ++k) accumulateScaled(diag(k, k), mantissa, exponent);
    }
    // m_factorizationSign folds in the parity of the matching row permutation and
    // of all in-block pivot swaps, so the sign of det(A) is correct.
    mantissa *= m_factorizationSign / Scalar(m_scalingMantissa);
    exponent -= m_scalingExponent;
    return scaleByPowerOfTwo(mantissa, exponent);
  }

  /** \returns log|det(A)|, accumulated as a sum of logs so it stays finite where
   *  determinant() would overflow or underflow.
   *
   *  This is not an exotic case: det scales like the product of the pivots, so a
   *  diagonally dominant system of only a few hundred rows is already past the
   *  top of `double` (a 150x150 one with a diagonal of 150 gives |det| ~ 1e326,
   *  i.e. inf). Anything comparing determinants at that size is comparing
   *  infinities. Pair with determinantSign() for the full value.
   *
   *  The equilibration correction is a sum of logs as well, for the same
   *  reason. */
  RealScalar logAbsDeterminant() const {
    if (!m_factorized) return NumTraits<RealScalar>::quiet_NaN();
    RealScalar acc(0);
    for (StorageIndex s = 0; s < static_cast<StorageIndex>(m_supernodes.size()); ++s) {
      const ConstStridedPanel diag = diagBlock(s);
      for (Index k = 0; k < diag.rows(); ++k) acc += numext::log(numext::abs(diag(k, k)));
    }
    // divide out the (positive) equilibration scaling: log|det A| = log|det A~|
    //   - sum log(Dr) - sum log(Dc).
    for (StorageIndex i = 0; i < m_size; ++i)
      acc -= numext::log(m_rowScale[i]) + numext::log(m_colScale[i]);
    return acc;
  }

  /** \returns the sign of det(A) -- +/-1 for real scalars, a unit-modulus phase
   *  for complex ones, or 0 if any pivot came out exactly zero. Pairs with
   *  logAbsDeterminant(). All three determinant queries return NaN while no
   *  successful factorization is available (see isFactorized()). */
  Scalar determinantSign() const {
    if (!m_factorized) return Scalar(NumTraits<RealScalar>::quiet_NaN());
    Scalar sign = m_factorizationSign;
    for (StorageIndex s = 0; s < static_cast<StorageIndex>(m_supernodes.size()); ++s) {
      const ConstStridedPanel diag = diagBlock(s);
      for (Index k = 0; k < diag.rows(); ++k) {
        const Scalar d = diag(k, k);
        if (d == Scalar(0)) return Scalar(0);
        sign *= d / numext::abs(d);
      }
    }
    return sign;
  }

  // --- factor accessors (Eigen::SparseLU-compatible) ------------------------

  /** Expression of the unit-lower factor L. The supported operation is the
   *  in-place triangular solve, in the solver's internal numbering:
   *  \code
   *    VectorXd y = solver.rowsPermutation() * b;   // permute into internal order
   *    solver.matrixL().solveInPlace(y);            // L y = (P b)
   *    solver.matrixU().solveInPlace(y);            // U y = ...
   *    VectorXd x = solver.colsPermutation().transpose() * y;
   *  \endcode
   *  with P A P^T = L U (of the equilibrated matrix when equilibration() is
   *  on: scale b by rowScaling() first and x by colScaling() after). Without a
   *  successful factorization the solve fills its argument with NaN and sets
   *  info() to NumericalIssue, like solve(). */
  struct SupernodalLUMatrixLReturnType {
    explicit SupernodalLUMatrixLReturnType(const SupernodalLU& solver) : m_solver(solver) {}
    Index rows() const { return m_solver.rows(); }
    Index cols() const { return m_solver.cols(); }
    template <typename Dest>
    void solveInPlace(MatrixBase<Dest>& x) const;
    const SupernodalLU& m_solver;
  };

  /** Expression of the upper factor U; see SupernodalLUMatrixLReturnType. */
  struct SupernodalLUMatrixUReturnType {
    explicit SupernodalLUMatrixUReturnType(const SupernodalLU& solver) : m_solver(solver) {}
    Index rows() const { return m_solver.rows(); }
    Index cols() const { return m_solver.cols(); }
    template <typename Dest>
    void solveInPlace(MatrixBase<Dest>& x) const;
    const SupernodalLU& m_solver;
  };

  SupernodalLUMatrixLReturnType matrixL() const { return SupernodalLUMatrixLReturnType(*this); }
  SupernodalLUMatrixUReturnType matrixU() const { return SupernodalLUMatrixUReturnType(*this); }

  // --- transpose / adjoint solve views (Eigen::SparseLU-compatible) ---------

  /** \returns a view solving the transposed system: x = solver.transpose().solve(b)
   *  solves A^T x = b, reusing the existing factorization. */
  SupernodalLUTransposeView<false, SupernodalLU> transpose() {
    SupernodalLUTransposeView<false, SupernodalLU> view;
    view.setSolver(this);
    view.setIsInitialized(this->m_isInitialized);
    return view;
  }

  /** \returns a view solving the adjoint system: x = solver.adjoint().solve(b)
   *  solves A^H x = b. For real scalar types this equals transpose(). */
  SupernodalLUTransposeView<true, SupernodalLU> adjoint() {
    SupernodalLUTransposeView<true, SupernodalLU> view;
    view.setSolver(this);
    view.setIsInitialized(this->m_isInitialized);
    return view;
  }

  /** Internal: solve A^T x = b (Conjugate=false) or A^H x = b (Conjugate=true).
   *  Used by the transpose()/adjoint() views; prefer those. */
  template <bool Conjugate, typename Rhs, typename Dest>
  void _solve_transposed_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& x) const;

 private:
  typedef Matrix<Scalar, Dynamic, Dynamic, ColMajor> DenseMatrix;
  typedef Matrix<Scalar, Dynamic, Dynamic, ColMajor> WorkMatrix;
  typedef supernodal_lu::Supernode<StorageIndex> Supernode;
  typedef supernodal_lu::RowBlock<StorageIndex> RowBlock;
  typedef supernodal_lu::UpdateSource<StorageIndex> UpdateSource;

  // Views into the contiguous panel storage (PaStiX coeftab/ucoeftab with
  // stride). Each supernode's L factor lives in one column-major panel of
  // (width + offDiag) rows: its top `width` rows are the packed-LU diagonal
  // block, the rows below are the L off-diagonal panel. Diagonal and lower thus
  // share a leading dimension (stride = width + offDiag) and are STRIDED views.
  // The U off-diagonal panel is stored contiguously (leading dimension = width).
  typedef Map<DenseMatrix, 0, OuterStride<>> StridedPanel;
  typedef Map<const DenseMatrix, 0, OuterStride<>> ConstStridedPanel;
  typedef Map<DenseMatrix> ContiguousPanel;
  typedef Map<const DenseMatrix> ConstContiguousPanel;

  // Packed-LU diagonal block (width x width) = top rows of supernode s's L panel.
  StridedPanel diagBlock(StorageIndex s) {
    const Supernode& sn = m_supernodes[s];
    const Index stride = Index(sn.width()) + Index(sn.offDiagonalRowCount);
    return StridedPanel(m_lStorage.data() + m_lOffset[s], sn.width(), sn.width(), OuterStride<>(stride));
  }
  ConstStridedPanel diagBlock(StorageIndex s) const {
    const Supernode& sn = m_supernodes[s];
    const Index stride = Index(sn.width()) + Index(sn.offDiagonalRowCount);
    return ConstStridedPanel(m_lStorage.data() + m_lOffset[s], sn.width(), sn.width(), OuterStride<>(stride));
  }
  // L off-diagonal panel (offDiag x width) = rows [width, width+offDiag) of it.
  StridedPanel lowerPanel(StorageIndex s) {
    const Supernode& sn = m_supernodes[s];
    const Index w = sn.width(), r = sn.offDiagonalRowCount;
    return StridedPanel(m_lStorage.data() + m_lOffset[s] + w, r, w, OuterStride<>(w + r));
  }
  ConstStridedPanel lowerPanel(StorageIndex s) const {
    const Supernode& sn = m_supernodes[s];
    const Index w = sn.width(), r = sn.offDiagonalRowCount;
    return ConstStridedPanel(m_lStorage.data() + m_lOffset[s] + w, r, w, OuterStride<>(w + r));
  }
  // U off-diagonal panel (width x offDiag), contiguous.
  ContiguousPanel upperPanel(StorageIndex s) {
    const Supernode& sn = m_supernodes[s];
    return ContiguousPanel(m_uStorage.data() + m_uOffset[s], sn.width(), sn.offDiagonalRowCount);
  }
  ConstContiguousPanel upperPanel(StorageIndex s) const {
    const Supernode& sn = m_supernodes[s];
    return ConstContiguousPanel(m_uStorage.data() + m_uOffset[s], sn.width(), sn.offDiagonalRowCount);
  }

  // Overflow-free running product for determinant(): keeps mantissa * 2^exponent
  // with |mantissa| renormalized into [0.5, 1) after every factor, so the
  // magnitude lives in `exponent` and no intermediate can overflow or underflow.
  // A zero factor leaves mantissa at 0, which is the right answer.
  static void accumulateScaled(const Scalar& factor, Scalar& mantissa, long& exponent) {
    mantissa *= factor;
    const RealScalar mag = numext::abs(mantissa);
    if (!(mag > RealScalar(0)) || !(numext::isfinite)(mag)) return;
    int e = 0;
    using std::frexp;
    frexp(mag, &e);
    mantissa = scaleByPowerOfTwo(mantissa, -e);
    exponent += e;
  }
  // mantissa * 2^exponent, scaling the real and imaginary parts separately so a
  // complex scalar needs no complex ldexp. Overflows to inf (or underflows to 0)
  // exactly when the true value is outside the representable range.
  static Scalar scaleByPowerOfTwo(const Scalar& mantissa, long exponent) {
    const int e = static_cast<int>(numext::maxi(long(-2 * std::numeric_limits<RealScalar>::max_exponent),
                                                numext::mini(long(2 * std::numeric_limits<RealScalar>::max_exponent), exponent)));
    return scaleByPowerOfTwoImpl(mantissa, e, std::integral_constant<bool, NumTraits<Scalar>::IsComplex>());
  }
  static Scalar scaleByPowerOfTwoImpl(const Scalar& m, int e, std::false_type) {
    using std::ldexp;
    return ldexp(m, e);
  }
  static Scalar scaleByPowerOfTwoImpl(const Scalar& m, int e, std::true_type) {
    using std::ldexp;
    return Scalar(ldexp(numext::real(m), e), ldexp(numext::imag(m), e));
  }

  // A solve without a successful factorization has nothing to solve with: the
  // arenas may belong to an earlier matrix of another size, or to a
  // factorization that was declined or broke down. Reading them would be
  // memory-unsafe, so the solve is refused -- NaN answer, NumericalIssue --
  // rather than asserted away, because the same call in a release build must
  // not crash. Returns true when the factors are usable.
  template <typename Dest>
  bool declineWithoutFactors(MatrixBase<Dest>& x) const {
    if (m_factorized) return true;
    x.setConstant(Scalar(NumTraits<RealScalar>::quiet_NaN()));
    m_lastSolveRelativeResidual = NumTraits<RealScalar>::quiet_NaN();
    m_lastRefinementIterations = 0;
    m_info = NumericalIssue;
    if (m_lastError.empty())
      m_lastError = "SupernodalLU: solve() called without a successful factorization.";
    return false;
  }

  void init() {
    m_size = 0;
    m_analysisDone = false;
    m_factorized = false;
    m_info = InvalidInput;
    m_solveFailureThreshold = RealScalar(1e-6);
    m_lastSolveRelativeResidual = RealScalar(0);
    m_staticPivotThreshold = RealScalar(0);
    m_thresholdIsAuto = true;
    m_replacedPivots = 0;
    m_maxRefinementIterations = 5;
    m_refinementTolerance = NumTraits<RealScalar>::epsilon();
    m_refinementMethod = supernodal_lu::Refinement::BiCGStab;
    m_lastRefinementIterations = 0;
    m_relaxedSize = 4;
    m_maxAmalgamationZeroRows = 4;
    m_amalgamationFillFraction = 0.3;
    m_maxBlockSize = 128;  // split wide supernodes (cf. PaStiX MAX_BLOCKSIZE ~120)
    m_maxFactorNonzeros = 0;  // fail-fast fill guard off by default
    m_intraParallel = true;
    m_parallelSolve = true;
    m_equilibrate = true;
    m_matchingMethod = supernodal_lu::MatchingMethod::Transversal;
    m_diagonalPivoting = true;
    m_matchingIsPerfect = true;
    m_matchSign = 1;
    m_factorizationSign = Scalar(1);
    m_scalingMantissa = RealScalar(1);
    m_scalingExponent = 0;
    m_nnzL = 0;
    m_nnzU = 0;
  }

  // analysis helper. The rest of the symbolic pipeline -- elimination tree,
  // postorder, supernode partition, block structure, update lists, scheduling
  // levels -- depends on the pattern alone and lives in SupernodalLUSymbolic.h,
  // shared with this project's other supernodal solvers. Only the step that
  // reads THIS solver's matrix and numbering is a member.
  void buildSymmetricAdjacency(const MatrixType& matrix, std::vector<std::vector<StorageIndex>>& adjacency) const;

  // The amalgamation/splitting knobs, packaged for the shared partition pass.
  supernodal_lu::symbolic::PartitionOptions partitionOptions() const {
    supernodal_lu::symbolic::PartitionOptions options;
    options.relaxedSize = m_relaxedSize;
    options.maxZeroRows = m_maxAmalgamationZeroRows;
    options.fillFraction = m_amalgamationFillFraction;
    options.maxBlockSize = m_maxBlockSize;
    return options;
  }

  // numeric helper: subtract the Schur contribution of a source supernode.
  void applyUpdate(StorageIndex source, StorageIndex target, StorageIndex facingBlock);

  // Intra-parallel variant used for the big root-chain supernodes: applies ALL
  // sources' contributions with two fork-join dispatches (one over the target's
  // L-panel rows, one over its U-panel columns) instead of one per GEMM. Each
  // chunk task walks the sources IN ORDER and applies only the slice of each
  // update that lands in its own rows/columns, so outputs are disjoint across
  // chunks and every element still accumulates its updates in source order —
  // results stay bit-identical to the serial sweep. (A source block's rows map
  // to consecutive target panel positions — the target's row set contains the
  // block's contiguous global run — which is what makes slicing by target
  // position a plain sub-block.) Only legal from a sequential caller.
  void applyAllUpdatesChunked(StorageIndex target);

  // Largest rows/columns of a chunk when splitting a panel op across the pool:
  // big enough that per-dispatch overhead is negligible against the chunk's
  // BLAS-3 work, small enough to load-balance the tall root panels. This is a
  // CEILING, not the chunk size -- see intraChunkRows().
  static constexpr Index kIntraChunkSize = 128;

  // Floor on chunk extent. Below roughly this many rows a panel GEMM becomes a
  // strip too thin to amortize either the BLAS call or the per-chunk walk over
  // the target's update sources, so splitting further costs more than it buys.
  static constexpr Index kMinIntraChunkSize = 32;

  // How far from "wide enough to fill the lanes" a MULTI-supernode level may be
  // and still switch to intra-supernode parallelism: it does when
  // size * kIntraLevelSlack <= lanes. A level of ONE supernode is handled
  // separately and unconditionally -- see the level loop in factorize().
  // The counterpart of LeftRightLU::kTailLevelSlack.
  //
  // Re-measured 2026-08-22 on 16 cores / 32 lanes, interleaved (see the protocol
  // note in factorize()), factorize seconds, best of 3 rounds:
  //
  //   slack  lap3d_30^3 t2/t4/t8/t16/t32        lap2d_300^2 t2/t4/t8/t16/t32
  //     1    0.363 0.244 0.190 0.172 0.186      0.076 0.057 0.051 0.055 0.070
  //     2    0.366 0.254 0.191 0.167 0.174      0.076 0.057 0.048 0.052 0.060
  //     4    0.366 0.258 0.205 0.169 0.169      0.075 0.058 0.050 0.050 0.055
  //     8    0.366 0.256 0.209 0.185 0.172      0.076 0.058 0.051 0.050 0.051
  //    16    0.366 0.257 0.210 0.191 0.187      0.077 0.059 0.051 0.052 0.052
  //    32    0.365 0.257 0.209 0.191 0.189      0.075 0.059 0.051 0.051 0.052
  //
  // 8 stays. The value is a genuine 3D-vs-2D TRADE and no setting wins both: a
  // small slack carves more levels into chunked mode, which the deep 3D tree
  // wants (lap3d/t8 0.209 -> 0.190 going 8 -> 1) and which costs the wide 2D
  // tree at high lane counts, where those levels had real inter-supernode
  // parallelism to give up (lap2d/t32 0.051 -> 0.070, 37% worse). The t2 and t4
  // columns are flat because below 8 lanes the slack test cannot fire at all and
  // the size==1 rule in factorize() is doing all the work. On the real FEM
  // matrix laoss_2 the same shape holds: slack 2 leads at 4-8 lanes (t8 0.207 vs
  // 0.231) and slack 8 at 32 (0.199 vs 0.202).
  static constexpr Index kIntraLevelSlack = 8;

  // Chunk extent to use when splitting `total` rows/columns across the pool.
  //
  // Aiming for one chunk per lane is what keeps intra-supernode parallelism
  // from being capped by the ceiling: a fixed kIntraChunkSize extent would give
  // ceil(total/128) chunks NO MATTER how many threads exist. Measured on this
  // project's matrices at 32 lanes, the heaviest supernodes carry ~1400-1650
  // off-diagonal rows and so would get only 11-13 chunks: 20 of 32 threads idle
  // through the supernodes that dominate the factorization. Instrumented at 32
  // lanes (2026-08-22), the supernodes that run in chunked mode are 84 of
  // laoss_1's 49928 and 31 of lap3d_30^3's 12558 -- and they carry 76% and 80%
  // of factorize wall time respectively, so that is the share at stake. The
  // chunked share GROWS with the lane count (laoss_1: 35% at 8 lanes, 41% at 16,
  // 76% at 32), because more lanes make more levels too narrow to fill in outer
  // mode.
  //
  // The result is never coarser than kIntraChunkSize and never finer than the
  // floor above.
  Index intraChunkRows(Index total) const {
    const Index lanes = static_cast<Index>(m_executor.concurrency());
    if (lanes <= 1 || total <= 0) return numext::maxi(Index(1), total);
    const Index perLane = (total + lanes - 1) / lanes;
    return numext::maxi(kMinIntraChunkSize, numext::mini(kIntraChunkSize, perLane));
  }

  // Split [0, total) into contiguous chunks of (at most) chunkRows and dispatch
  // body(start, length) for each through the executor. Chunks cover disjoint
  // output regions and leave each element's accumulation order unchanged, so the
  // result matches body(0, total) up to Eigen choosing a different GEMM kernel
  // for a differently-shaped block. Runs inline when only one chunk remains.
  template <typename F>
  void parallelChunks(Index total, Index chunkRows, const F& body) const {
    const Index chunkCount = (total + chunkRows - 1) / chunkRows;
    if (chunkCount <= 1) {
      if (total > 0) body(Index(0), total);
      return;
    }
    m_executor.parallelFor(Index(0), chunkCount, [&](Index c) {
      const Index start = c * chunkRows;
      body(start, numext::mini(chunkRows, total - start));
    });
  }

  // Panel position of off-diagonal internal row `r` within supernode `s`, or -1
  // when `r` is not an off-diagonal row of `s` at all. The supernode's
  // off-diagonal rows are partitioned into sorted, non-overlapping row blocks;
  // within a block the position is panelOffset + (r - firstRow). A binary
  // search over the (few) row blocks replaces a per-supernode hash map: less
  // memory, contiguous access. See pastix_algorithms.md (offset arithmetic).
  // The numeric phase relies on the -1: it is how a factorize() input whose
  // pattern has grown since analyzePattern() is caught instead of scattered
  // past the panel.
  StorageIndex findRowPanelPosition(StorageIndex s, StorageIndex r) const {
    const Supernode& sn = m_supernodes[s];
    const StorageIndex first = sn.firstRowBlock;
    StorageIndex lo = 0, hi = sn.rowBlockCount;
    while (lo < hi) {
      const StorageIndex mid = lo + ((hi - lo) >> 1);
      if (m_rowBlocks[first + mid].lastRow < r)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo >= sn.rowBlockCount) return StorageIndex(-1);
    const RowBlock& block = m_rowBlocks[first + lo];
    if (r < block.firstRow || r > block.lastRow) return StorageIndex(-1);
    return block.panelOffset + (r - block.firstRow);
  }
  // Same lookup for a row that is known to be in the structure (every
  // structural query inside the factorization).
  StorageIndex rowPanelPosition(StorageIndex s, StorageIndex r) const {
    const StorageIndex pos = findRowPanelPosition(s, r);
    eigen_assert(pos >= 0 && "rowPanelPosition: row is not an off-diagonal row of this supernode");
    return pos;
  }

  // factor one supernode in place: pull its Schur updates, do the unpivoted LU
  // of its diagonal block, then solve its off-diagonal panels. Writes only this
  // supernode's panels, so supernodes in the same elimination-tree level run
  // concurrently. Reports its local replaced-pivot count and singularity. With
  // intraParallel (sequential caller only), the update GEMMs and the panel TRSMs
  // are chunked across the executor's pool instead.
  void factorizeSupernode(StorageIndex s, const RealScalar& staticPivot, Index& replacedCount,
                          bool& singular, int& sign, bool intraParallel);

  // right-looking BLOCKED LU of a dense diagonal block, with static pivoting and
  // optional restricted (in-block) partial pivoting. Panels of width
  // kDiagBlockSize keep the trailing update a BLAS-3 GEMM (vs. an unblocked
  // BLAS-2 rank-1 sweep) for wide supernodes. When restrictedPivot is true, row
  // swaps confined to the block are recorded in rowPerm (rowPerm[k] = local row
  // now sitting at position k; left empty when no swap occurred) and sign carries
  // the permutation parity for the determinant.
  void factorizeDiagonalBlock(StridedPanel diag, const RealScalar& staticPivot, Index& replacedCount,
                              bool& singular, std::vector<StorageIndex>& rowPerm, int& sign,
                              bool restrictedPivot) const;

  // Ruiz row/column equilibration: fill m_rowScale/m_colScale so that the scaled
  // matrix diag(Dr)*A*diag(Dc) has rows and columns of comparable magnitude.
  void computeEquilibration(const MatrixType& matrix);

  // one block forward/backward triangular solve (no refinement), in the
  // original numbering. Used both for the initial solve and the corrections.
  void solveTriangular(const DenseMatrix& rhs, DenseMatrix& solution) const;

  // honesty check shared by the forward and transposed solves: measure the true
  // relative residual ||rhs - op*solution|| / ||rhs|| (op via applyA) and set
  // m_info to Success, or NumericalIssue if the solution is non-finite or the
  // residual exceeds m_solveFailureThreshold. Records m_lastSolveRelativeResidual.
  template <typename ApplyA>
  void recordSolveStatus(const DenseMatrix& rhs, const DenseMatrix& solution, ApplyA applyA) const;

  // in-place triangular solves in the internal numbering: L y = y (unit lower)
  // and U y = y. Shared by solveTriangular and the matrixL()/matrixU() proxies.
  template <typename Dest>
  void applyInverseL(Dest& y) const;
  template <typename Dest>
  void applyInverseU(Dest& y) const;

  // One supernode's share of the forward / backward sweep. Both write only
  // inside the supernode's own rows, so supernodes within one elimination-tree
  // level can run concurrently.
  template <typename Dest>
  void forwardSolveSupernode(StorageIndex t, Dest& y) const;
  template <typename Dest>
  void backwardSolveSupernode(StorageIndex s, Dest& y) const;

  // Whether to dispatch the triangular sweeps across the executor.
  bool solveInParallel(Index nrhs) const;

  // Below this much solve work (rows x right-hand sides) the per-level fork-join
  // dispatches cost more than the substitution they parallelize.
  static constexpr Index kMinParallelSolveWork = 200000;

  // transposed in-place triangular solves (internal numbering): L^T/L^H y = y
  // and U^T/U^H y = y, for the transpose()/adjoint() solve.
  template <bool Conjugate, typename Dest>
  void applyInverseLTransposed(Dest& y) const;
  template <bool Conjugate, typename Dest>
  void applyInverseUTransposed(Dest& y) const;
  template <bool Conjugate>
  void solveTriangularTransposed(const DenseMatrix& rhs, DenseMatrix& solution) const;

  // refine an initial solution in place against the operator applyA (A, A^T or
  // A^H) preconditioned by applyPrec (the matching LU solve), using the
  // configured refinement method. applyA(in,out): out = op*in; applyPrec(in,out):
  // out ~= op^{-1}*in. Both operate on pre-sized dense (multi-)columns.
  template <typename ApplyA, typename ApplyPrec>
  void refineSolution(const DenseMatrix& rhs, DenseMatrix& solution, ApplyA applyA,
                      ApplyPrec applyPrec) const;
  // single right-hand-side preconditioned BiCGStab; returns iterations taken.
  template <typename ApplyA, typename ApplyPrec>
  Index bicgstabColumn(ApplyA applyA, ApplyPrec applyPrec, const DenseMatrix& b,
                       DenseMatrix& x) const;

  // state ---------------------------------------------------------------------
  StorageIndex m_size;
  OrderingType m_orderingFunctor;

  // m_toInternal[original] = internal (fill-reducing, postordered) index. This is
  // the COLUMN map (columns are not touched by the matching).
  std::vector<StorageIndex> m_toInternal;
  std::vector<StorageIndex> m_toOriginal;
  PermutationType m_permutation;  // public-facing form of m_toInternal (columns)

  // Maximum-transversal matching (MC64-style). m_matchRow[j] = original row placed
  // on the diagonal of column j; m_matchRowInv is its inverse. m_rowToInternal
  // composes the matching with the symbolic ordering: it maps an original row to
  // its internal index (= m_toInternal[m_matchRowInv[row]]). Identity when
  // matching is off. m_rowPermutation is the public form of m_rowToInternal.
  std::vector<StorageIndex> m_matchRow;
  std::vector<StorageIndex> m_matchRowInv;
  std::vector<StorageIndex> m_rowToInternal;
  PermutationType m_rowPermutation;
  bool m_matchingIsPerfect;
  int m_matchSign;  // parity of the matching row permutation (for det sign)

  // Per-supernode restricted-pivoting row permutation (internal local order).
  // m_diagPivot[s][k] = local diagonal-block row sitting at position k after
  // in-block pivoting; an empty entry means no swap (identity) for that supernode.
  std::vector<std::vector<StorageIndex>> m_diagPivot;
  Scalar m_factorizationSign;  // sign(matching) * prod sign(in-block pivots)

  std::vector<Supernode> m_supernodes;
  std::vector<RowBlock> m_rowBlocks;             // flattened, owned by supernodes
  std::vector<StorageIndex> m_supernodeOfColumn;  // internal column -> supernode id
  std::vector<std::vector<UpdateSource>> m_updateSources;  // per target supernode
  // Off-diagonal row -> panel position is computed on the fly by rowPanelPosition()
  // via binary search over each supernode's sorted row blocks (see that helper).
  // m_levelGroups[level] = supernodes that can be factored concurrently.
  std::vector<std::vector<StorageIndex>> m_levelGroups;

  Executor m_executor;  // parallel-execution backend (default serial)

  // numeric factors (one entry per supernode)
  // Contiguous factor storage (PaStiX coeftab/ucoeftab). All L panels live
  // end-to-end in m_lStorage (each supernode: a (width+offDiag) x width column-
  // major panel = packed diagonal block on top of the L off-diagonal panel); all
  // U off-diagonal panels (width x offDiag) live in m_uStorage. m_lOffset[s] /
  // m_uOffset[s] are the starting scalar offsets of supernode s. This replaces
  // 3*supernodes separate DenseMatrix allocations with two contiguous arenas,
  // improving locality and cutting allocation/indirection. Access via the
  // diagBlock()/lowerPanel()/upperPanel() Map accessors above.
  std::vector<Scalar> m_lStorage;
  std::vector<Scalar> m_uStorage;
  std::vector<std::size_t> m_lOffset;
  std::vector<std::size_t> m_uOffset;

  // a copy of A in the original numbering, kept so solve() can form residuals
  // b - A x for iterative refinement.
  MatrixType m_originalMatrix;

  // equilibration: A~ = diag(m_rowScale) * A * diag(m_colScale), both in the
  // original numbering. prod(m_rowScale) * prod(m_colScale) is kept as
  // m_scalingMantissa * 2^m_scalingExponent (see determinant()).
  std::vector<RealScalar> m_rowScale;
  std::vector<RealScalar> m_colScale;
  RealScalar m_scalingMantissa;
  long m_scalingExponent;

  bool m_analysisDone;
  bool m_factorized;            // a successful numeric factorization is available
  mutable ComputationInfo m_info;     // status of the last operation (solve may set it)
  mutable std::string m_lastError;
  RealScalar m_solveFailureThreshold;               // relative-residual ceiling for solve()
  mutable RealScalar m_lastSolveRelativeResidual;   // residual measured by the last solve()
  RealScalar m_staticPivotThreshold;
  bool m_thresholdIsAuto;
  Index m_replacedPivots;
  Index m_maxRefinementIterations;
  RealScalar m_refinementTolerance;
  supernodal_lu::Refinement m_refinementMethod;
  mutable Index m_lastRefinementIterations;
  Index m_relaxedSize;                // amalgamation: force-merge below this width
  Index m_maxAmalgamationZeroRows;    // amalgamation: max extra zero rows per column
  double m_amalgamationFillFraction;  // amalgamation: max extra rows as fraction of existing
  Index m_maxBlockSize;               // splitting: cap supernode width (0 = unlimited)
  Index m_maxFactorNonzeros;          // fail-fast fill guard (0 = off)
  bool m_intraParallel;               // parallelize inside supernodes on narrow levels
  bool m_parallelSolve;               // dispatch the triangular sweeps over the executor
  bool m_equilibrate;                 // apply Ruiz row/column scaling
  supernodal_lu::MatchingMethod m_matchingMethod;  // which matching to apply
  // MC64's dual scaling (original numbering), empty unless MC64 ran. Seeds
  // equilibration so the matched diagonal starts at magnitude 1.
  std::vector<RealScalar> m_mc64RowScale, m_mc64ColScale;
  bool m_diagonalPivoting;            // restricted (in-block) partial pivoting
  Index m_nnzL;
  Index m_nnzU;
};

// ===========================================================================
//  Analysis (symbolic) phase
// ===========================================================================

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::buildSymmetricAdjacency(
    const MatrixType& matrix, std::vector<std::vector<StorageIndex>>& adjacency) const {
  const StorageIndex n = m_size;
  adjacency.assign(n, std::vector<StorageIndex>());

  // Symmetrize the pattern in the internal numbering: an edge (ii,jj) is added
  // for every off-diagonal nonzero of A (and its transpose).
  for (StorageIndex j = 0; j < n; ++j) {
    const StorageIndex jj = m_toInternal[j];
    for (typename MatrixType::InnerIterator it(matrix, j); it; ++it) {
      const StorageIndex ii = m_toInternal[static_cast<StorageIndex>(it.index())];
      if (ii == jj) continue;
      adjacency[jj].push_back(ii);
      adjacency[ii].push_back(jj);
    }
  }
  for (StorageIndex j = 0; j < n; ++j) {
    auto& row = adjacency[j];
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
  }
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::analyzePattern(const MatrixType& matrix) {
  // Whatever factorization existed belonged to the previous pattern: its arenas
  // and permutation maps are about to be replaced, so it must not be solved with
  // (a solve on the old arenas through the new maps reads out of bounds).
  m_factorized = false;
  m_analysisDone = false;
  m_replacedPivots = 0;
  m_nnzL = 0;
  m_nnzU = 0;
  m_lastError.clear();
  if (matrix.rows() != matrix.cols()) {
    m_info = InvalidInput;
    m_lastError = "SupernodalLU: the matrix must be square.";
    return;
  }
  m_size = static_cast<StorageIndex>(matrix.rows());
  const StorageIndex n = m_size;

  // 0) maximum-transversal matching: choose a row permutation that places large
  //    entries on the diagonal (MC64-style). All of the symbolic analysis below
  //    runs on the MATCHED matrix B = Pmatch * A, whose diagonal is zero-free, so
  //    the elimination tree / supernodes are built around a strong diagonal and
  //    static-pivot bumping rarely fires. Columns are untouched by the matching.
  m_matchRow.assign(n, 0);
  m_matchRowInv.assign(n, 0);
  m_matchingIsPerfect = true;
  m_mc64RowScale.clear();
  m_mc64ColScale.clear();
  if (m_matchingMethod == supernodal_lu::MatchingMethod::MC64 && n > 0) {
    // The exact maximum-product assignment, which also returns dual scaling
    // factors. Those are kept and used to seed equilibration in factorize():
    // they are most of what makes MC64 effective, and the transversal variant
    // cannot supply them.
    m_matchingIsPerfect =
        supernodal_lu::mc64Matching(matrix, m_matchRow, m_mc64RowScale, m_mc64ColScale);
  } else if (m_matchingMethod == supernodal_lu::MatchingMethod::Transversal && n > 0) {
    m_matchingIsPerfect = supernodal_lu::maximumWeightMatching(matrix, m_matchRow);
  } else {
    for (StorageIndex i = 0; i < n; ++i) m_matchRow[i] = i;
  }
  for (StorageIndex j = 0; j < n; ++j) m_matchRowInv[m_matchRow[j]] = j;
  m_matchSign = supernodal_lu::permutationSign(m_matchRow);

  // Build B = Pmatch * A (original row r -> position m_matchRowInv[r]). When
  // matching is the identity this is a copy of A. B is generally pattern-
  // unsymmetric; the helpers below symmetrize its pattern (structural zeros).
  MatrixType matched;
  if (m_matchingMethod != supernodal_lu::MatchingMethod::None) {
    std::vector<Triplet<Scalar, StorageIndex>> trips;
    trips.reserve(static_cast<std::size_t>(matrix.nonZeros()));
    for (StorageIndex j = 0; j < n; ++j)
      for (typename MatrixType::InnerIterator it(matrix, j); it; ++it)
        trips.emplace_back(m_matchRowInv[static_cast<StorageIndex>(it.index())], j, it.value());
    matched.resize(n, n);
    matched.setFromTriplets(trips.begin(), trips.end());
    matched.makeCompressed();
  }
  const MatrixType& B =
      m_matchingMethod != supernodal_lu::MatchingMethod::None ? matched : matrix;

  // 1) fill-reducing ordering (orders the pattern of B + B^T).
  PermutationType orderingPerm;
  supernodal_lu::orderCompressed(m_orderingFunctor, B, orderingPerm);

  m_toInternal.resize(n);
  if (orderingPerm.size() == 0) {  // NaturalOrdering returns empty
    for (StorageIndex i = 0; i < n; ++i) m_toInternal[i] = i;
  } else {
    // m_toInternal[i] must be the INTERNAL (elimination) index of original column
    // i -- i.e. the fill-reducing "new index of i" (separators eliminated last).
    // Eigen's ordering functors (AMDOrdering/MetisOrdering) return that mapping
    // as the INVERSE in indices(): orderingPerm.indices()(k) is the original
    // column placed at new position k. So we must invert it here, not copy it
    // directly. Getting this backwards eliminates the top separators FIRST and
    // inflates fill enormously on strongly directional matrices (e.g. 3D FEM:
    // 250-300x more fill), while being nearly invisible on near-symmetric
    // orderings and leaving the residual at machine precision either way --
    // so it is a mistake that hides from every check except fill.
    for (StorageIndex i = 0; i < n; ++i) m_toInternal[orderingPerm.indices()(i)] = i;
  }

  // 2) elimination tree of the ordered symmetric pattern.
  namespace symbolic = supernodal_lu::symbolic;
  std::vector<std::vector<StorageIndex>> adjacency;
  buildSymmetricAdjacency(B, adjacency);
  std::vector<StorageIndex> parent;
  symbolic::computeEliminationTree(n, adjacency, parent);

  // 3) postorder the tree and fold it into the internal numbering so that
  //    supernodes are contiguous (does not change fill).
  std::vector<StorageIndex> postorder;
  symbolic::computePostorder(n, parent, postorder);
  std::vector<StorageIndex> relabel(n);
  for (StorageIndex t = 0; t < n; ++t) relabel[postorder[t]] = t;
  for (StorageIndex i = 0; i < n; ++i) m_toInternal[i] = relabel[m_toInternal[i]];

  // 4) recompute adjacency + tree in the final numbering (clean and cheap).
  buildSymmetricAdjacency(B, adjacency);
  symbolic::computeEliminationTree(n, adjacency, parent);

  // 5) symbolic factorization + supernode partition, fused into one streaming
  //    pass (see computeSupernodePartition) so per-column fill lists don't all
  //    have to be retained simultaneously.
  std::vector<std::vector<StorageIndex>> supernodeOffDiagRows;
  symbolic::computeSupernodePartition(n, adjacency, parent, partitionOptions(), m_supernodes,
                                      m_supernodeOfColumn, supernodeOffDiagRows);

  // 6) block structure + update lists, from the compact per-supernode lists.
  symbolic::buildRowBlocksAndUpdateSources(supernodeOffDiagRows, m_supernodeOfColumn, m_supernodes,
                                           m_rowBlocks, m_updateSources);

  // 7) elimination-tree levels for parallel factorization scheduling.
  symbolic::computeSupernodeLevels(static_cast<StorageIndex>(m_supernodes.size()), m_updateSources,
                                   m_levelGroups);

  // inverse permutation + public permutation objects. m_rowToInternal composes
  // the matching with the symbolic ordering: original row -> internal index.
  m_toOriginal.resize(n);
  for (StorageIndex i = 0; i < n; ++i) m_toOriginal[m_toInternal[i]] = i;
  m_rowToInternal.resize(n);
  for (StorageIndex r = 0; r < n; ++r) m_rowToInternal[r] = m_toInternal[m_matchRowInv[r]];
  m_permutation.resize(n);
  m_rowPermutation.resize(n);
  for (StorageIndex i = 0; i < n; ++i) {
    m_permutation.indices()(i) = m_toInternal[i];
    m_rowPermutation.indices()(i) = m_rowToInternal[i];
  }

  m_analysisDone = true;
  m_info = Success;
  m_isInitialized = true;
}

// ===========================================================================
//  Numeric factorization phase
// ===========================================================================

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::applyUpdate(StorageIndex source, StorageIndex target,
                                                         StorageIndex firstFacingBlock) {
  const Supernode& src = m_supernodes[source];
  const StorageIndex wSrc = src.width();
  const StorageIndex lastBlock = src.firstRowBlock + src.rowBlockCount;
  const StorageIndex targetFirstColumn = m_supernodes[target].firstColumn;

  const StridedPanel srcLower = lowerPanel(source);
  const ContiguousPanel srcUpper = upperPanel(source);
  StridedPanel targetDiag = diagBlock(target);
  StridedPanel targetLower = lowerPanel(target);
  ContiguousPanel targetUpper = upperPanel(target);

  // The blocks of the source facing the target are consecutive: [firstFacing, lastFacing).
  StorageIndex lastFacing = firstFacingBlock;
  while (lastFacing < lastBlock && m_rowBlocks[lastFacing].facingSupernode == target) ++lastFacing;

  // ROW BLOCK OUTER, COLUMN BLOCK INNER -- deliberately. The destination of a
  // GEMM is (rb, cb)-disjoint: rb picks the target rows, cb the target columns,
  // so every (rb, cb) pair writes its own sub-block and the two loops may be
  // nested either way with bit-identical results. Nesting rb outside lets
  // rowPanelPosition() -- a binary search over the source's row blocks, and
  // dependent on rb alone -- be hoisted out of the cb loop, instead of being
  // repeated once per facing column block. On the benchmark corpus that search
  // was the largest non-BLAS cost in factorize().

  // L-side: every source block from the first facing block onward contributes
  // to the facing target columns (diagonal rows if facing, lower panel if below).
  for (StorageIndex rb = firstFacingBlock; rb < lastBlock; ++rb) {
    const RowBlock& rowBlock = m_rowBlocks[rb];
    const StorageIndex rowCount = rowBlock.height();
    const auto lower = srcLower.block(rowBlock.panelOffset, 0, rowCount, wSrc);  // rc x wSrc
    const bool facingRows = (rb < lastFacing);
    const StorageIndex destRow = facingRows ? StorageIndex(rowBlock.firstRow - targetFirstColumn)
                                            : rowPanelPosition(target, rowBlock.firstRow);
    for (StorageIndex cb = firstFacingBlock; cb < lastFacing; ++cb) {
      const RowBlock& colBlock = m_rowBlocks[cb];
      const StorageIndex columnCount = colBlock.height();
      const StorageIndex targetColStart = colBlock.firstRow - targetFirstColumn;
      const auto facingUpper = srcUpper.block(0, colBlock.panelOffset, wSrc, columnCount);  // wSrc x cc
      if (facingRows)  // facing rows -> target diagonal block
        supernodal_lu::subtractProduct(targetDiag.block(destRow, targetColStart, rowCount, columnCount), lower, facingUpper);
      else  // below rows -> target lower panel
        supernodal_lu::subtractProduct(targetLower.block(destRow, targetColStart, rowCount, columnCount), lower, facingUpper);
    }
  }

  // U-side: only source blocks below the facing range contribute to the
  // target's upper panel (its off-diagonal columns).
  for (StorageIndex rb = lastFacing; rb < lastBlock; ++rb) {
    const RowBlock& rowBlock = m_rowBlocks[rb];
    const StorageIndex rowCount = rowBlock.height();
    const StorageIndex destCol = rowPanelPosition(target, rowBlock.firstRow);
    const auto upper = srcUpper.block(0, rowBlock.panelOffset, wSrc, rowCount);  // wSrc x rc
    for (StorageIndex cb = firstFacingBlock; cb < lastFacing; ++cb) {
      const RowBlock& colBlock = m_rowBlocks[cb];
      const StorageIndex columnCount = colBlock.height();
      const StorageIndex targetColStart = colBlock.firstRow - targetFirstColumn;
      const auto facingLower = srcLower.block(colBlock.panelOffset, 0, columnCount, wSrc);  // cc x wSrc
      supernodal_lu::subtractProduct(targetUpper.block(targetColStart, destCol, columnCount, rowCount), facingLower, upper);
    }
  }
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::applyAllUpdatesChunked(StorageIndex target) {
  const std::vector<UpdateSource>& sources = m_updateSources[target];
  if (sources.empty()) return;
  const StorageIndex targetFirstColumn = m_supernodes[target].firstColumn;
  const Index offDiag = static_cast<Index>(m_supernodes[target].offDiagonalRowCount);
  StridedPanel targetDiag = diagBlock(target);
  StridedPanel targetLower = lowerPanel(target);
  ContiguousPanel targetUpper = upperPanel(target);

  // Pass 1 (serial): contributions to the target's diagonal block. These are
  // small (<= width x width per source) and touch elements disjoint from the
  // off-diagonal panels, so ordering between passes is free per element.
  for (const UpdateSource& u : sources) {
    const Supernode& src = m_supernodes[u.sourceSupernode];
    const StorageIndex wSrc = src.width();
    const StorageIndex lastBlock = src.firstRowBlock + src.rowBlockCount;
    const StridedPanel srcLower = lowerPanel(u.sourceSupernode);
    const ContiguousPanel srcUpper = upperPanel(u.sourceSupernode);
    StorageIndex lastFacing = u.facingRowBlock;
    while (lastFacing < lastBlock && m_rowBlocks[lastFacing].facingSupernode == target) ++lastFacing;
    for (StorageIndex cb = u.facingRowBlock; cb < lastFacing; ++cb) {
      const RowBlock& colBlock = m_rowBlocks[cb];
      const StorageIndex columnCount = colBlock.height();
      const StorageIndex targetColStart = colBlock.firstRow - targetFirstColumn;
      const auto facingUpper = srcUpper.block(0, colBlock.panelOffset, wSrc, columnCount);
      for (StorageIndex rb = u.facingRowBlock; rb < lastFacing; ++rb) {
        const RowBlock& rowBlock = m_rowBlocks[rb];
        supernodal_lu::subtractProduct(
            targetDiag.block(rowBlock.firstRow - targetFirstColumn, targetColStart, rowBlock.height(), columnCount),
            srcLower.block(rowBlock.panelOffset, 0, rowBlock.height(), wSrc), facingUpper);
      }
    }
  }

  // Pass 2: L off-diagonal panel, chunked by disjoint target-panel row ranges.
  // Each chunk walks the sources in order and applies the slice of every below-
  // facing GEMM that lands in its rows (element accumulation order = source
  // order, as in the serial sweep).
  parallelChunks(offDiag, intraChunkRows(offDiag), [&](Index chunkStart, Index chunkLen) {
    const Index chunkEnd = chunkStart + chunkLen;
    for (const UpdateSource& u : sources) {
      const Supernode& src = m_supernodes[u.sourceSupernode];
      const StorageIndex wSrc = src.width();
      const StorageIndex lastBlock = src.firstRowBlock + src.rowBlockCount;
      const StridedPanel srcLower = lowerPanel(u.sourceSupernode);
      const ContiguousPanel srcUpper = upperPanel(u.sourceSupernode);
      StorageIndex lastFacing = u.facingRowBlock;
      while (lastFacing < lastBlock && m_rowBlocks[lastFacing].facingSupernode == target) ++lastFacing;
      for (StorageIndex cb = u.facingRowBlock; cb < lastFacing; ++cb) {
        const RowBlock& colBlock = m_rowBlocks[cb];
        const StorageIndex columnCount = colBlock.height();
        const StorageIndex targetColStart = colBlock.firstRow - targetFirstColumn;
        const auto facingUpper = srcUpper.block(0, colBlock.panelOffset, wSrc, columnCount);
        for (StorageIndex rb = lastFacing; rb < lastBlock; ++rb) {
          const RowBlock& rowBlock = m_rowBlocks[rb];
          const Index destRow = static_cast<Index>(rowPanelPosition(target, rowBlock.firstRow));
          if (destRow >= chunkEnd) break;  // panel positions increase with rb
          const Index a = numext::maxi(destRow, chunkStart);
          const Index b = numext::mini(destRow + static_cast<Index>(rowBlock.height()), chunkEnd);
          if (a >= b) continue;
          targetLower.block(a, targetColStart, b - a, columnCount).noalias() -=
              srcLower.block(rowBlock.panelOffset + (a - destRow), 0, b - a, wSrc) * facingUpper;
        }
      }
    }
  });

  // Pass 3: U off-diagonal panel, chunked by disjoint target-panel column ranges
  // (same slicing, transposed roles).
  parallelChunks(offDiag, intraChunkRows(offDiag), [&](Index chunkStart, Index chunkLen) {
    const Index chunkEnd = chunkStart + chunkLen;
    for (const UpdateSource& u : sources) {
      const Supernode& src = m_supernodes[u.sourceSupernode];
      const StorageIndex wSrc = src.width();
      const StorageIndex lastBlock = src.firstRowBlock + src.rowBlockCount;
      const StridedPanel srcLower = lowerPanel(u.sourceSupernode);
      const ContiguousPanel srcUpper = upperPanel(u.sourceSupernode);
      StorageIndex lastFacing = u.facingRowBlock;
      while (lastFacing < lastBlock && m_rowBlocks[lastFacing].facingSupernode == target) ++lastFacing;
      for (StorageIndex cb = u.facingRowBlock; cb < lastFacing; ++cb) {
        const RowBlock& colBlock = m_rowBlocks[cb];
        const StorageIndex columnCount = colBlock.height();
        const StorageIndex targetColStart = colBlock.firstRow - targetFirstColumn;
        const auto facingLower = srcLower.block(colBlock.panelOffset, 0, columnCount, wSrc);
        for (StorageIndex rb = lastFacing; rb < lastBlock; ++rb) {
          const RowBlock& rowBlock = m_rowBlocks[rb];
          const Index destCol = static_cast<Index>(rowPanelPosition(target, rowBlock.firstRow));
          if (destCol >= chunkEnd) break;  // panel positions increase with rb
          const Index a = numext::maxi(destCol, chunkStart);
          const Index b = numext::mini(destCol + static_cast<Index>(rowBlock.height()), chunkEnd);
          if (a >= b) continue;
          targetUpper.block(targetColStart, a, columnCount, b - a).noalias() -=
              facingLower * srcUpper.block(0, rowBlock.panelOffset + (a - destCol), wSrc, b - a);
        }
      }
    }
  });
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::computeEquilibration(const MatrixType& matrix) {
  const StorageIndex n = m_size;
  m_rowScale.assign(n, RealScalar(1));
  m_colScale.assign(n, RealScalar(1));

  // MC64's duals already scale the matrix so every matched diagonal entry has
  // magnitude 1 and nothing exceeds 1. Seed with them; Ruiz below then iterates
  // on |value| * rowScale * colScale, so the two scalings compose rather than
  // one discarding the other. This is where most of MC64's benefit lives.
  if (!m_mc64RowScale.empty()) {
    for (StorageIndex i = 0; i < n; ++i) m_rowScale[i] = m_mc64RowScale[i];
    for (StorageIndex j = 0; j < n; ++j) m_colScale[j] = m_mc64ColScale[j];
  }
  if (!m_equilibrate) return;

  // Ruiz equilibration: alternately scale rows and columns by 1/sqrt(inf-norm)
  // until every scaled row/column inf-norm is ~1. Converges geometrically.
  std::vector<RealScalar> rowMax(n), colMax(n);
  const int maxIters = 5;
  for (int iter = 0; iter < maxIters; ++iter) {
    std::fill(rowMax.begin(), rowMax.end(), RealScalar(0));
    std::fill(colMax.begin(), colMax.end(), RealScalar(0));
    for (StorageIndex j = 0; j < n; ++j) {
      for (typename MatrixType::InnerIterator it(matrix, j); it; ++it) {
        const StorageIndex i = static_cast<StorageIndex>(it.index());
        const RealScalar scaled = numext::abs(it.value()) * m_rowScale[i] * m_colScale[j];
        rowMax[i] = numext::maxi(rowMax[i], scaled);
        colMax[j] = numext::maxi(colMax[j], scaled);
      }
    }
    RealScalar deviation(0);  // how far the current inf-norms are from 1
    for (StorageIndex i = 0; i < n; ++i)
      if (rowMax[i] > RealScalar(0)) {
        m_rowScale[i] /= numext::sqrt(rowMax[i]);
        deviation = numext::maxi(deviation, numext::abs(RealScalar(1) - rowMax[i]));
      }
    for (StorageIndex j = 0; j < n; ++j)
      if (colMax[j] > RealScalar(0)) {
        m_colScale[j] /= numext::sqrt(colMax[j]);
        deviation = numext::maxi(deviation, numext::abs(RealScalar(1) - colMax[j]));
      }
    if (deviation < RealScalar(0.1)) break;
  }
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::factorizeDiagonalBlock(
    StridedPanel diag, const RealScalar& staticPivot, Index& replacedCount, bool& singular,
    std::vector<StorageIndex>& rowPerm, int& sign, bool restrictedPivot) const {
  const StorageIndex w = static_cast<StorageIndex>(diag.rows());
  const StorageIndex kDiagBlockSize = 64;  // BLAS-3 panel width (cf. PaStiX MAXSIZEOFBLOCKS)

  // Restricted (in-block) partial pivoting: track the row permutation applied to
  // the dense diagonal block. perm[k] = local block row now sitting at position
  // k. Swaps are confined to the block, so the global symbolic structure (and
  // thus L21 / U12 / parallelism) is untouched. Left as identity when off.
  sign = 1;
  rowPerm.clear();
  std::vector<StorageIndex> perm;
  bool anySwap = false;
  if (restrictedPivot) {
    perm.resize(static_cast<std::size_t>(w));
    for (StorageIndex i = 0; i < w; ++i) perm[i] = i;
  }

  for (StorageIndex j0 = 0; j0 < w; j0 += kDiagBlockSize) {
    const StorageIndex jb = std::min<StorageIndex>(kDiagBlockSize, w - j0);
    const StorageIndex panelEnd = j0 + jb;

    // (1) unblocked LU of the current panel: columns [j0, panelEnd), all rows
    //     below (so L21 is formed too). Rank-1 updates stay inside the panel.
    for (StorageIndex k = j0; k < panelEnd; ++k) {
      // restricted partial pivoting: bring the largest entry in column k from
      // within the diagonal block (rows [k, w)) onto the pivot, swapping FULL
      // rows of the block so the already-factored columns stay consistent.
      if (restrictedPivot) {
        Index relMax = 0;
        diag.col(k).segment(k, w - k).cwiseAbs().maxCoeff(&relMax);
        const StorageIndex p = k + static_cast<StorageIndex>(relMax);
        if (p != k) {
          diag.row(k).swap(diag.row(p));
          std::swap(perm[static_cast<std::size_t>(k)], perm[static_cast<std::size_t>(p)]);
          sign = -sign;
          anySwap = true;
        }
      }
      Scalar pivot = diag(k, k);
      if (staticPivot > RealScalar(0) && numext::abs(pivot) < staticPivot) {
        pivot = (numext::abs(pivot) == RealScalar(0)) ? Scalar(staticPivot)
                                                      : pivot * (staticPivot / numext::abs(pivot));
        diag(k, k) = pivot;
        ++replacedCount;
      }
      if (pivot == Scalar(0)) {
        singular = true;
        return;
      }
      const StorageIndex below = w - k - 1;
      if (below > 0) {
        diag.col(k).segment(k + 1, below) /= pivot;
        const StorageIndex panelTail = panelEnd - (k + 1);
        if (panelTail > 0)
          diag.block(k + 1, k + 1, below, panelTail).noalias() -=
              diag.col(k).segment(k + 1, below) * diag.row(k).segment(k + 1, panelTail);
      }
    }

    // (2) U12 = L11^{-1} A12 (TRSM) and (3) A22 -= L21 * U12 (GEMM) — BLAS-3.
    const StorageIndex trailing = w - panelEnd;
    if (trailing > 0) {
      auto upperRight = diag.block(j0, panelEnd, jb, trailing);  // A12, becomes U12
      supernodal_lu::triangularSolveInPlace(diag.block(j0, j0, jb, jb).template triangularView<UnitLower>(),
                                            upperRight);
      supernodal_lu::subtractProduct(diag.block(panelEnd, panelEnd, trailing, trailing),
                                     diag.block(panelEnd, j0, trailing, jb), upperRight);  // L21 * U12
    }
  }

  if (anySwap) rowPerm = std::move(perm);  // empty => identity (no swap)
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::factorizeSupernode(StorageIndex s,
                                                                          const RealScalar& staticPivot,
                                                                          Index& replacedCount,
                                                                          bool& singular, int& sign,
                                                                          bool intraParallel) {
  // pull contributions from already-factored sources (lower levels). Both paths
  // accumulate each element's updates in source order (bit-identical results);
  // the chunked path spreads the panel GEMMs across the pool.
  if (intraParallel)
    applyAllUpdatesChunked(s);
  else
    for (const UpdateSource& source : m_updateSources[s])
      applyUpdate(source.sourceSupernode, s, source.facingRowBlock);

  StridedPanel diag = diagBlock(s);

  // (static + optional restricted in-block) LU of the diagonal block: packed L
  // (unit) and U. m_diagPivot[s] receives the in-block row permutation (empty if
  // no swap occurred). The Schur complement a source sends to its targets is
  // invariant to that local permutation (the P_s cancels), so applyUpdate and the
  // off-diagonal panel structure are unaffected.
  std::vector<StorageIndex>& rowPerm = m_diagPivot[s];
  factorizeDiagonalBlock(diag, staticPivot, replacedCount, singular, rowPerm, sign,
                         m_diagonalPivoting);
  if (singular) return;

  // solve the off-diagonal panels against the diagonal factors.
  if (m_supernodes[s].offDiagonalRowCount > 0) {
    ContiguousPanel upper = upperPanel(s);
    // U12's rows are the same equations as the diagonal block, so apply the
    // in-block pivot permutation to upperFactor's rows before the L_kk solve.
    // (lowerFactor's rows are other equations, below the block, and are not
    // permuted — its values use the pivoted U_kk via the right solve below.)
    if (!rowPerm.empty()) {
      const StorageIndex w = m_supernodes[s].width();
      DenseMatrix permuted(w, upper.cols());
      for (StorageIndex k = 0; k < w; ++k) permuted.row(k) = upper.row(rowPerm[k]);
      upper = permuted;  // copy back into the contiguous arena (cannot move into a Map)
    }
    // lowerFactor := lowerFactor * U_kk^{-1}: every ROW of the panel is an
    // independent right-solve, so chunks of rows can run concurrently.
    StridedPanel lower = lowerPanel(s);
    const Index offDiag = static_cast<Index>(m_supernodes[s].offDiagonalRowCount);
    auto lowerSolve = [&](Index start, Index len) {
      auto chunk = lower.middleRows(start, len);
      supernodal_lu::triangularSolveInPlace<OnTheRight>(diag.template triangularView<Upper>(), chunk);
    };
    // upperFactor := L_kk^{-1} * upperFactor: every COLUMN is independent.
    auto upperSolve = [&](Index start, Index len) {
      auto chunk = upper.middleCols(start, len);
      supernodal_lu::triangularSolveInPlace(diag.template triangularView<UnitLower>(), chunk);
    };
    if (intraParallel) {
      parallelChunks(offDiag, intraChunkRows(offDiag), lowerSolve);
      parallelChunks(offDiag, intraChunkRows(offDiag), upperSolve);
    } else {
      lowerSolve(Index(0), offDiag);
      upperSolve(Index(0), offDiag);
    }
  }
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::factorize(const MatrixType& matrix) {
  const StorageIndex supernodeNbr = static_cast<StorageIndex>(m_supernodes.size());
  m_replacedPivots = 0;
  m_factorized = false;
  m_info = Success;
  m_lastError.clear();

  // The numeric phase scatters every entry into a slot the symbolic phase laid
  // out, and reads the permutation maps by original row and column. Without an
  // analysis there are no slots; a matrix of another size would index past the
  // maps; a non-finite value would poison the equilibration (0 * inf) and then
  // every factor it touches, and the factorization has no zero pivot to trip
  // on -- NaN compares false to everything -- so it would report Success over
  // a NaN factor. All three are declined up front. Pattern mismatches are
  // caught in the scatter below.
  if (!m_analysisDone) {
    m_info = InvalidInput;
    m_lastError = "SupernodalLU: factorize() called before analyzePattern(); call analyzePattern() "
                  "(or compute()) first.";
    return;
  }
  if (matrix.rows() != Index(m_size) || matrix.cols() != Index(m_size)) {
    m_info = InvalidInput;
    m_lastError = "SupernodalLU: factorize() received a matrix of a different size than the one "
                  "analyzePattern() saw; call analyzePattern() (or compute()) on the new matrix.";
    return;
  }
  for (StorageIndex j = 0; j < m_size; ++j)
    for (typename MatrixType::InnerIterator it(matrix, j); it; ++it)
      if (!(numext::isfinite)(numext::abs(it.value()))) {
        m_info = InvalidInput;
        m_lastError = "SupernodalLU: the matrix contains a non-finite (inf or NaN) value.";
        return;
      }

  // Fail-fast fill guard: abort BEFORE allocating the factor arenas if the
  // symbolic structure predicts a factor larger than the configured limit. This
  // turns an (unrecoverable) multi-hundred-GB bad_alloc / OOM kill into a clean
  // NumericalIssue with a diagnostic -- the symmetric-pattern fill of some
  // matrices (e.g. FEM systems without good separators) is orders of magnitude
  // larger than an unsymmetric solver would need. Off by default (limit 0).
  if (m_maxFactorNonzeros > 0) {
    const Index predicted = predictedFactorNonzeros();
    if (predicted > m_maxFactorNonzeros) {
      char buf[512];
      std::snprintf(buf, sizeof(buf),
                    "SupernodalLU: predicted factor size %lld scalars (~%.1f GB) exceeds the "
                    "configured limit of %lld (setMaxFactorNonzeros). This symmetric-pattern "
                    "fill is very large -- the matrix likely lacks good vertex separators; an "
                    "iterative (e.g. BiCGSTAB+ILUT) or unsymmetric (SparseLU/PARDISO) solver is "
                    "the right tool. Raise or clear the limit to force the factorization.",
                    static_cast<long long>(predicted),
                    static_cast<double>(predicted) * static_cast<double>(sizeof(Scalar)) / 1e9,
                    static_cast<long long>(m_maxFactorNonzeros));
      m_lastError = buf;
      m_info = NumericalIssue;
      return;  // nothing allocated; factors remain absent (isFactorized() stays false)
    }
  }

  // keep A for iterative refinement during solve().
  m_originalMatrix = matrix;

  // row/column equilibration: factor the scaled matrix A~ = Dr*A*Dc.
  computeEquilibration(matrix);
  {
    Scalar mantissa(1);
    m_scalingExponent = 0;
    for (StorageIndex i = 0; i < m_size; ++i)
      accumulateScaled(Scalar(m_rowScale[i] * m_colScale[i]), mantissa, m_scalingExponent);
    m_scalingMantissa = numext::real(mantissa);
  }

  // resolve the effective static-pivot threshold. When automatic, scale it to
  // the SCALED matrix magnitude (sqrt(eps) * max|A~_ij|, SuperLU_DIST style).
  RealScalar staticPivot = m_staticPivotThreshold;
  if (m_thresholdIsAuto) {
    RealScalar maxAbs(0);
    for (StorageIndex j = 0; j < m_size; ++j)
      for (typename MatrixType::InnerIterator it(matrix, j); it; ++it) {
        const StorageIndex i = static_cast<StorageIndex>(it.index());
        maxAbs = numext::maxi(maxAbs, numext::abs(it.value()) * m_rowScale[i] * m_colScale[j]);
      }
    staticPivot = numext::sqrt(NumTraits<RealScalar>::epsilon()) * maxAbs;
  }

  // 1) lay out and zero the two contiguous panel arenas (coeftab/ucoeftab). Each
  //    supernode gets a (width+offDiag) x width L panel and a width x offDiag U
  //    panel, placed end-to-end; m_lOffset/m_uOffset record the starts.
  m_lOffset.assign(supernodeNbr, 0);
  m_uOffset.assign(supernodeNbr, 0);
  std::size_t lTotal = 0, uTotal = 0;
  for (StorageIndex s = 0; s < supernodeNbr; ++s) {
    const Supernode& sn = m_supernodes[s];
    const std::size_t w = static_cast<std::size_t>(sn.width());
    const std::size_t r = static_cast<std::size_t>(sn.offDiagonalRowCount);
    m_lOffset[s] = lTotal;
    m_uOffset[s] = uTotal;
    lTotal += (w + r) * w;
    uTotal += w * r;
  }
  m_lStorage.assign(lTotal, Scalar(0));
  m_uStorage.assign(uTotal, Scalar(0));
  m_diagPivot.assign(supernodeNbr, std::vector<StorageIndex>());

  // 2) scatter the (permuted) values of A into the panels. Write straight into
  //    the arenas by computed offset (column-major, L-panel leading dimension =
  //    width+offDiag; the diagonal block occupies its first `width` rows).
  //
  //    Every entry must land in a slot the symbolic phase created: an entry
  //    with no slot means this matrix has a nonzero where the analyzed one had
  //    none. That is a caller error (analyzePattern() must see the pattern
  //    factorize() gets), but writing past a panel over it would corrupt the
  //    arenas, so it is reported instead. Entries the analyzed pattern had and
  //    this matrix lacks are simply zeros and need no check.
  bool patternMismatch = false;
  for (StorageIndex j = 0; j < m_size && !patternMismatch; ++j) {
    const StorageIndex jj = m_toInternal[j];
    const StorageIndex columnSupernode = m_supernodeOfColumn[jj];
    const Supernode& cs = m_supernodes[columnSupernode];
    const std::size_t csFirst = static_cast<std::size_t>(cs.firstColumn);
    const std::size_t csWidth = static_cast<std::size_t>(cs.width());
    const std::size_t csStride = csWidth + static_cast<std::size_t>(cs.offDiagonalRowCount);
    for (typename MatrixType::InnerIterator it(matrix, j); it; ++it) {
      const StorageIndex origRow = static_cast<StorageIndex>(it.index());
      // m_rowToInternal folds the matching row permutation into the ordering, so
      // the matched entry of each column lands on the internal diagonal block.
      const StorageIndex ii = m_rowToInternal[origRow];
      const Scalar value = it.value() * m_rowScale[origRow] * m_colScale[j];  // A~ = Dr A Dc
      if (m_supernodeOfColumn[ii] == columnSupernode) {  // diagonal block of L panel
        const std::size_t col = static_cast<std::size_t>(jj) - csFirst;
        const std::size_t row = static_cast<std::size_t>(ii) - csFirst;
        m_lStorage[m_lOffset[columnSupernode] + col * csStride + row] += value;
      } else if (ii > jj) {  // below-diagonal: L off-diagonal panel (rows >= width)
        const StorageIndex pos = findRowPanelPosition(columnSupernode, ii);
        if (pos < 0) {
          patternMismatch = true;
          break;
        }
        const std::size_t col = static_cast<std::size_t>(jj) - csFirst;
        m_lStorage[m_lOffset[columnSupernode] + col * csStride + csWidth + static_cast<std::size_t>(pos)] +=
            value;
      } else {  // above-diagonal: U off-diagonal panel of the row's supernode
        const StorageIndex rowSupernode = m_supernodeOfColumn[ii];
        const Supernode& rs = m_supernodes[rowSupernode];
        const std::size_t rsWidth = static_cast<std::size_t>(rs.width());
        const StorageIndex pos = findRowPanelPosition(rowSupernode, jj);
        if (pos < 0) {
          patternMismatch = true;
          break;
        }
        const std::size_t row = static_cast<std::size_t>(ii) - static_cast<std::size_t>(rs.firstColumn);
        m_uStorage[m_uOffset[rowSupernode] + static_cast<std::size_t>(pos) * rsWidth + row] += value;
      }
    }
  }
  if (patternMismatch) {
    m_info = InvalidInput;
    m_lastError = "SupernodalLU: factorize() received a matrix with a nonzero outside the pattern "
                  "analyzePattern() saw; call analyzePattern() (or compute()) on the new matrix.";
    return;
  }

  // 3) left-looking supernodal factorization, scheduled by elimination-tree
  //    levels: all supernodes within a level are independent (each writes only
  //    its own panels) and are dispatched concurrently; levels run in order so
  //    every update source is already factored. Per-supernode outputs are kept
  //    in disjoint slots to avoid shared writes during the parallel region.
  std::vector<Index> replacedPerSupernode(supernodeNbr, 0);
  std::vector<char> singularPerSupernode(supernodeNbr, 0);
  std::vector<int> signPerSupernode(supernodeNbr, 1);  // parity of each in-block pivot perm
  bool singular = false;
  const Index lanes = static_cast<Index>(m_executor.concurrency());
  for (const std::vector<StorageIndex>& group : m_levelGroups) {
    const Index groupSize = static_cast<Index>(group.size());
    // Very narrow levels — the split root-separator CHAINS that form the serial
    // tail — switch to INTRA-supernode parallelism: supernodes run sequentially
    // on this thread and their panel ops are chunked across the pool instead
    // (two fused dispatches for all Schur updates + two for the TRSMs). The pool
    // is fork-join (non-nestable), so the two modes are mutually exclusive per
    // level. Guards, both measured: levels with more supernodes keep the outer
    // per-supernode parallelism (switching them REGRESSES — moderate panels
    // chunk poorly and dispatch overhead eats the gain), and levels whose panels
    // are all too short to chunk stay outer as well.
    //
    // A LEVEL OF ONE SUPERNODE ALWAYS QUALIFIES, regardless of the slack. Outer
    // mode there runs one supernode on one lane and leaves every other lane
    // idle, so there is no inter-supernode parallelism to lose and the only
    // question left is whether the panels are tall enough to chunk -- which is
    // exactly what the guard below already decides. The slack test alone never
    // reached that case below 8 lanes (it needs size <= lanes/8), so 2- and
    // 4-thread runs got NO intra-supernode parallelism at all, precisely where
    // the single-supernode root-separator levels cost the most.
    //
    // factorize seconds, best of 3 interleaved rounds, re-measured 2026-08-22 on
    // 16 cores / 32 lanes (clang 22, -O3, default x86-64 ISA):
    //
    //     lap3d_30^3    t2     t4     t8    t16    t32
    //   slack only    0.537  0.521  0.210  0.185  0.170
    //   + size==1     0.362  0.255  0.207  0.184  0.170
    //                 1.48x  2.04x  1.01x  1.01x  1.00x
    //
    //     lap2d_300^2   t2     t4     t8    t16    t32
    //   slack only    0.081  0.068  0.051  0.051  0.051
    //   + size==1     0.075  0.058  0.051  0.050  0.051
    //                 1.08x  1.17x  1.00x  1.02x  1.00x
    //
    // The gain is exactly where the structural argument says it is and nowhere
    // else: at 8 lanes and above, size*8 <= lanes already admits size==1, so the
    // two arms are the same code and measure the same. At 2 and 4 lanes -- the
    // cases the slack test could not reach -- the 3D tree gains 1.48x and 2.04x.
    // The 2D tree gains a little rather than losing, so the trade the older
    // (noisier) measurement of this suggested does not exist.
    //
    // MEASURE THIS INTERLEAVED IF YOU RETUNE IT. The original of this table came
    // off a 15W mobile part where running one configuration to completion and
    // then the other put thermal drift squarely on the parameter -- 2.2x to 2.6x
    // swings between identical builds, against an effect of interest around
    // 10-40%. A 16-core desktop that dissipates over 100W removes that hazard
    // and replaces it with a quieter one: on THIS machine a factorization
    // measured after earlier heavy work in the same process runs 9% (32 lanes)
    // to 49% (2 lanes) slower than the first one in a fresh process, and stays
    // slow -- it is not thermal, a 10s idle gap does not restore it. Either
    // hazard lands on whichever arm is measured second. Alternating the two
    // binaries run by run, with a discarded warm-up inside each, brought the
    // within-arm spread to 1-3%, which is where the table above comes from.
    bool innerMode = m_intraParallel && lanes > 1 &&
                     (groupSize == 1 || groupSize * kIntraLevelSlack <= lanes);
    if (innerMode) {
      StorageIndex maxOffDiag = 0;
      for (StorageIndex s : group)
        maxOffDiag = std::max(maxOffDiag, m_supernodes[s].offDiagonalRowCount);
      // Tall enough to split into at least two chunks at the finest granularity
      // intraChunkRows() will use. This tracks the FLOOR, not the ceiling: with
      // the chunk extent now scaled to the lane count, a 300-row panel splits
      // usefully even though it never reaches the 128-row ceiling twice over.
      innerMode = static_cast<Index>(maxOffDiag) >= 2 * kMinIntraChunkSize;
    }
    if (innerMode) {
      for (Index k = 0; k < groupSize; ++k) {
        const StorageIndex s = group[static_cast<std::size_t>(k)];
        bool localSingular = false;
        factorizeSupernode(s, staticPivot, replacedPerSupernode[s], localSingular, signPerSupernode[s],
                           /*intraParallel=*/true);
        singularPerSupernode[s] = localSingular ? 1 : 0;
      }
    } else {
      m_executor.parallelFor(Index(0), groupSize, [&](Index k) {
        const StorageIndex s = group[static_cast<std::size_t>(k)];
        bool localSingular = false;
        factorizeSupernode(s, staticPivot, replacedPerSupernode[s], localSingular, signPerSupernode[s],
                           /*intraParallel=*/false);
        singularPerSupernode[s] = localSingular ? 1 : 0;
      });
    }
    for (StorageIndex s : group)
      if (singularPerSupernode[s]) singular = true;
    if (singular) break;  // factor is unusable; stop launching further levels
  }

  m_replacedPivots = 0;
  for (Index r : replacedPerSupernode) m_replacedPivots += r;
  // determinant sign = parity of the matching row permutation times the parity of
  // every supernode's in-block pivot permutation.
  int totalSign = m_matchSign;
  for (int sg : signPerSupernode) totalSign *= sg;
  m_factorizationSign = Scalar(totalSign);
  if (singular) {
    m_info = NumericalIssue;
    m_lastError = "SupernodalLU: zero pivot encountered (matrix is singular).";
    return;
  }

  // 4) book-keeping: nonzero counts.
  m_nnzL = 0;
  m_nnzU = 0;
  for (StorageIndex s = 0; s < supernodeNbr; ++s) {
    const StorageIndex w = m_supernodes[s].width();
    const StorageIndex r = m_supernodes[s].offDiagonalRowCount;
    m_nnzL += Index(w) * Index(w + 1) / 2 + Index(r) * Index(w);  // unit-lower diag + lower panel
    m_nnzU += Index(w) * Index(w + 1) / 2 + Index(w) * Index(r);  // upper diag (incl) + upper panel
  }

  m_factorized = true;
  m_isInitialized = true;
}

// ===========================================================================
//  Solve phase
// ===========================================================================

template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Rhs, typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::_solve_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& x) const {
  if (!declineWithoutFactors(x)) return;
  const Index nrhs = b.cols();

  const DenseMatrix rhs = b;            // materialize the right-hand side
  DenseMatrix solution(m_size, nrhs);
  solveTriangular(rhs, solution);       // initial direct factor solve

  // refine against A, preconditioned by the LU factors (M^{-1} = solveTriangular).
  auto applyA = [this](const DenseMatrix& in, DenseMatrix& out) { out.noalias() = m_originalMatrix * in; };
  refineSolution(rhs, solution, applyA,
                 [this](const DenseMatrix& in, DenseMatrix& out) { solveTriangular(in, out); });

  recordSolveStatus(rhs, solution, applyA);  // honest pass/fail on the final residual
  x = solution;
}

// One supernode's share of the forward sweep, in GATHER form: pull every
// already-finished source's contribution into this supernode's own rows, then
// permute and solve its diagonal block. Writes only inside [firstColumn, +w).
template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::forwardSolveSupernode(StorageIndex t,
                                                                             Dest& y) const {
  const Supernode& tn = m_supernodes[t];
  const StorageIndex w = tn.width();

  // Gather: for each source that has row blocks facing t, subtract its panel
  // times its (already solved) head. Sources are stored in ascending id order,
  // which is the order the scatter form applied them, so each element's
  // accumulation order -- and therefore the result -- is unchanged.
  for (const UpdateSource& u : m_updateSources[t]) {
    const Supernode& src = m_supernodes[u.sourceSupernode];
    const ConstStridedPanel lower = lowerPanel(u.sourceSupernode);
    const auto srcHead = y.middleRows(src.firstColumn, src.width());
    const StorageIndex lastBlock = src.firstRowBlock + src.rowBlockCount;
    for (StorageIndex b = u.facingRowBlock; b < lastBlock; ++b) {
      const RowBlock& block = m_rowBlocks[b];
      if (block.facingSupernode != t) break;  // blocks facing t are consecutive
      const StorageIndex hb = block.height();
      y.middleRows(block.firstRow, hb).noalias() -=
          lower.middleRows(block.panelOffset, hb) * srcHead;
    }
  }

  auto head = y.middleRows(tn.firstColumn, w);
  // apply the in-block pivot permutation: head := P_s head (newhead[k]=head[piv[k]]).
  const std::vector<StorageIndex>& piv = m_diagPivot[t];
  if (!piv.empty()) {
    DenseMatrix tmp = head;
    for (StorageIndex k = 0; k < w; ++k) head.row(k) = tmp.row(piv[k]);
  }
  diagBlock(t).template triangularView<UnitLower>().solveInPlace(head);
}

// One supernode's share of the backward sweep. Already a gather in the original
// formulation: reads rows owned by higher-numbered supernodes, writes only its
// own head.
template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::backwardSolveSupernode(StorageIndex s,
                                                                              Dest& y) const {
  const Supernode& sn = m_supernodes[s];
  auto head = y.middleRows(sn.firstColumn, sn.width());
  const ConstContiguousPanel upper = upperPanel(s);
  for (StorageIndex b2 = 0; b2 < sn.rowBlockCount; ++b2) {
    const RowBlock& block = m_rowBlocks[sn.firstRowBlock + b2];
    const StorageIndex hb = block.height();
    head.noalias() -= upper.middleCols(block.panelOffset, hb) * y.middleRows(block.firstRow, hb);
  }
  diagBlock(s).template triangularView<Upper>().solveInPlace(head);
}

// Should the triangular sweeps be dispatched across the executor at all? A
// fork-join dispatch costs tens of microseconds at high thread counts (see
// bench_ceiling), and a sweep issues one per level, so on a small system the
// dispatches alone can outweigh the substitution. Require enough total work --
// rows times right-hand sides -- before paying for them.
template <typename MatrixType, typename OrderingType, typename Executor>
bool SupernodalLU<MatrixType, OrderingType, Executor>::solveInParallel(Index nrhs) const {
  if (!m_parallelSolve || m_levelGroups.empty()) return false;
  if (m_executor.concurrency() <= 1) return false;
  return Index(m_size) * nrhs >= kMinParallelSolveWork;
}

// Forward substitution L y = y (unit-lower), in place, on an internal-numbered
// right-hand side. Shared by the full solve and matrixL().solveInPlace().
//
// The serial path SCATTERS: supernode s pushes its solved head into the rows of
// its ancestors. That cannot be run level-parallel, because two supernodes in
// one level may both own row blocks facing a common ancestor and would race on
// the same rows of y. The parallel path therefore uses the equivalent GATHER
// form (see forwardSolveSupernode), where each supernode pulls from its already
// finished sources and writes only its own rows -- conflict-free within a level,
// and applying sources in the same order, so the result is unchanged.
template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::applyInverseL(Dest& y) const {
  const StorageIndex supernodeNbr = static_cast<StorageIndex>(m_supernodes.size());

  if (solveInParallel(y.cols())) {
    for (const std::vector<StorageIndex>& group : m_levelGroups) {
      const Index groupSize = static_cast<Index>(group.size());
      if (groupSize == 1) {
        forwardSolveSupernode(group[0], y);  // no dispatch for a single node
        continue;
      }
      m_executor.parallelFor(Index(0), groupSize, [&](Index k) {
        forwardSolveSupernode(group[static_cast<std::size_t>(k)], y);
      });
    }
    return;
  }

  for (StorageIndex s = 0; s < supernodeNbr; ++s) {
    const Supernode& sn = m_supernodes[s];
    const StorageIndex w = sn.width();
    auto head = y.middleRows(sn.firstColumn, w);
    // apply the in-block pivot permutation: head := P_s head (newhead[k]=head[piv[k]]).
    const std::vector<StorageIndex>& piv = m_diagPivot[s];
    if (!piv.empty()) {
      DenseMatrix tmp = head;
      for (StorageIndex k = 0; k < w; ++k) head.row(k) = tmp.row(piv[k]);
    }
    diagBlock(s).template triangularView<UnitLower>().solveInPlace(head);
    const ConstStridedPanel lower = lowerPanel(s);
    for (StorageIndex b2 = 0; b2 < sn.rowBlockCount; ++b2) {
      const RowBlock& block = m_rowBlocks[sn.firstRowBlock + b2];
      const StorageIndex hb = block.height();
      y.middleRows(block.firstRow, hb).noalias() -= lower.middleRows(block.panelOffset, hb) * head;
    }
  }
}

// Backward substitution U y = y (upper), in place, on an internal-numbered
// right-hand side. Shared by the full solve and matrixU().solveInPlace().
//
// This sweep is already a gather, so levels parallelize with no restructuring;
// they are simply visited from the root downwards.
template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::applyInverseU(Dest& y) const {
  const StorageIndex supernodeNbr = static_cast<StorageIndex>(m_supernodes.size());

  if (solveInParallel(y.cols())) {
    for (std::size_t lv = m_levelGroups.size(); lv-- > 0;) {
      const std::vector<StorageIndex>& group = m_levelGroups[lv];
      const Index groupSize = static_cast<Index>(group.size());
      if (groupSize == 1) {
        backwardSolveSupernode(group[0], y);
        continue;
      }
      m_executor.parallelFor(Index(0), groupSize, [&](Index k) {
        backwardSolveSupernode(group[static_cast<std::size_t>(k)], y);
      });
    }
    return;
  }

  for (StorageIndex s = supernodeNbr - 1; s >= 0; --s) {
    backwardSolveSupernode(s, y);
    if (s == 0) break;  // guard against unsigned underflow
  }
}

template <typename MatrixType, typename OrderingType, typename Executor>
void SupernodalLU<MatrixType, OrderingType, Executor>::solveTriangular(const DenseMatrix& rhs,
                                                             DenseMatrix& x) const {
  const StorageIndex n = m_size;
  const Index nrhs = rhs.cols();

  // Solve A x = rhs via the factors of the matched, scaled matrix
  //   Aeff = Pmatch * Dr * A * Dc,  Pdiag * P * Aeff * P^T = L U.
  // Rows permute in through the matching+ordering (m_rowToInternal) with row
  // scaling; columns permute out through the ordering (m_toInternal) with column
  // scaling. The in-block pivot permutation Pdiag is folded inside applyInverseL.
  DenseMatrix y(n, nrhs);
  for (StorageIndex i = 0; i < n; ++i) y.row(m_rowToInternal[i]) = m_rowScale[i] * rhs.row(i);
  applyInverseL(y);
  applyInverseU(y);
  for (StorageIndex i = 0; i < n; ++i) x.row(i) = m_colScale[i] * y.row(m_toInternal[i]);
}

template <typename MatrixType, typename OrderingType, typename Executor>
template <typename ApplyA>
void SupernodalLU<MatrixType, OrderingType, Executor>::recordSolveStatus(const DenseMatrix& rhs,
                                                                         const DenseMatrix& solution,
                                                                         ApplyA applyA) const {
  DenseMatrix product(rhs.rows(), rhs.cols());
  applyA(solution, product);
  // The residual is judged one right-hand side at a time and the WORST column
  // decides. Every column is an independent system, and a single Frobenius
  // ratio over the whole block would let one column with a large right-hand
  // side hide any number of small ones that came out as garbage (a column of
  // norm 1e9 solved to 1e-16 next to one of norm 1 solved to nothing at all
  // still averages to 1e-9). For a zero right-hand side fall back to the
  // absolute residual of that column.
  RealScalar relResid(0);
  for (Index c = 0; c < rhs.cols(); ++c) {
    const RealScalar rhsNorm = rhs.col(c).norm();
    const RealScalar resNorm = (rhs.col(c) - product.col(c)).norm();
    const RealScalar colResid = (rhsNorm > RealScalar(0)) ? resNorm / rhsNorm : resNorm;
    // max that propagates NaN (numext::maxi would drop it)
    if (!(colResid <= relResid)) relResid = colResid;
  }
  m_lastSolveRelativeResidual = relResid;

  const bool usable = solution.allFinite() && (numext::isfinite)(relResid) &&
                      relResid <= m_solveFailureThreshold;
  if (usable) {
    m_info = Success;
    m_lastError.clear();
  } else {
    m_info = NumericalIssue;
    m_lastError =
        "SupernodalLU: solve produced a large residual (see solveResidual()); the matrix is "
        "likely too ill-conditioned for static pivoting and may require true row pivoting.";
  }
}

// ===========================================================================
//  matrixL() / matrixU() factor accessors
// ===========================================================================

template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::SupernodalLUMatrixLReturnType::solveInPlace(
    MatrixBase<Dest>& x) const {
  if (!m_solver.declineWithoutFactors(x)) return;
  m_solver.applyInverseL(x.derived());
}

template <typename MatrixType, typename OrderingType, typename Executor>
template <typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::SupernodalLUMatrixUReturnType::solveInPlace(
    MatrixBase<Dest>& x) const {
  if (!m_solver.declineWithoutFactors(x)) return;
  m_solver.applyInverseU(x.derived());
}

// ===========================================================================
//  transpose() / adjoint() solve
// ===========================================================================

// Solve U^T y = y (Conjugate=false) or U^H y = y, in place, internal numbering.
// U^T is lower-triangular, so this is a forward sweep mirroring applyInverseL:
// diagonal solve, then push the result down to higher-index rows via U's panel.
template <typename MatrixType, typename OrderingType, typename Executor>
template <bool Conjugate, typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::applyInverseUTransposed(Dest& y) const {
  const StorageIndex supernodeNbr = static_cast<StorageIndex>(m_supernodes.size());
  for (StorageIndex s = 0; s < supernodeNbr; ++s) {
    const Supernode& sn = m_supernodes[s];
    const StorageIndex w = sn.width();
    auto head = y.middleRows(sn.firstColumn, w);
    // The plain transpose is taken of the block, not of its triangularView():
    // Eigen 3.4 rejects the latter on a read-only block.
    if (Conjugate)
      diagBlock(s).template triangularView<Upper>().adjoint().solveInPlace(head);
    else
      diagBlock(s).transpose().template triangularView<Lower>().solveInPlace(head);
    const ConstContiguousPanel U = upperPanel(s);
    for (StorageIndex b2 = 0; b2 < sn.rowBlockCount; ++b2) {
      const RowBlock& block = m_rowBlocks[sn.firstRowBlock + b2];
      const StorageIndex hb = block.height();
      const auto panel = U.middleCols(block.panelOffset, hb);  // w x hb
      if (Conjugate)
        y.middleRows(block.firstRow, hb).noalias() -= panel.adjoint() * head;
      else
        y.middleRows(block.firstRow, hb).noalias() -= panel.transpose() * head;
    }
  }
}

// Solve L^T z = z (Conjugate=false) or L^H z = z, in place, internal numbering.
// L^T is unit-upper-triangular, so this is a backward sweep mirroring
// applyInverseU: pull contributions from higher-index rows via L's panel, then
// the (unit) diagonal solve.
template <typename MatrixType, typename OrderingType, typename Executor>
template <bool Conjugate, typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::applyInverseLTransposed(Dest& y) const {
  const StorageIndex supernodeNbr = static_cast<StorageIndex>(m_supernodes.size());
  for (StorageIndex s = supernodeNbr - 1; s >= 0; --s) {
    const Supernode& sn = m_supernodes[s];
    const StorageIndex w = sn.width();
    auto head = y.middleRows(sn.firstColumn, w);
    const ConstStridedPanel L = lowerPanel(s);
    for (StorageIndex b2 = 0; b2 < sn.rowBlockCount; ++b2) {
      const RowBlock& block = m_rowBlocks[sn.firstRowBlock + b2];
      const StorageIndex hb = block.height();
      const auto panel = L.middleRows(block.panelOffset, hb);  // hb x w
      if (Conjugate)
        head.noalias() -= panel.adjoint() * y.middleRows(block.firstRow, hb);
      else
        head.noalias() -= panel.transpose() * y.middleRows(block.firstRow, hb);
    }
    if (Conjugate)
      diagBlock(s).template triangularView<UnitLower>().adjoint().solveInPlace(head);
    else
      diagBlock(s).transpose().template triangularView<UnitUpper>().solveInPlace(head);
    // transpose of applyInverseL applies the INVERSE in-block pivot permutation
    // here: head := P_s^{-1} head (newhead[piv[k]] = head[k]).
    const std::vector<StorageIndex>& piv = m_diagPivot[s];
    if (!piv.empty()) {
      DenseMatrix tmp = head;
      for (StorageIndex k = 0; k < w; ++k) head.row(piv[k]) = tmp.row(k);
    }
    if (s == 0) break;  // guard against unsigned underflow
  }
}

// A^T = Dc^{-1} A~^T Dr^{-1}, so solve A^T x = rhs as x = Dr * A~^{-T} * (Dc * rhs)
// (the row/column scalings swap roles vs. the forward solve).
template <typename MatrixType, typename OrderingType, typename Executor>
template <bool Conjugate>
void SupernodalLU<MatrixType, OrderingType, Executor>::solveTriangularTransposed(const DenseMatrix& rhs,
                                                                       DenseMatrix& x) const {
  const StorageIndex n = m_size;
  const Index nrhs = rhs.cols();
  DenseMatrix y(n, nrhs);
  for (StorageIndex i = 0; i < n; ++i) y.row(m_toInternal[i]) = m_colScale[i] * rhs.row(i);
  applyInverseUTransposed<Conjugate>(y);
  applyInverseLTransposed<Conjugate>(y);  // folds in the inverse in-block pivot perm
  for (StorageIndex i = 0; i < n; ++i) x.row(i) = m_rowScale[i] * y.row(m_rowToInternal[i]);
}

template <typename MatrixType, typename OrderingType, typename Executor>
template <bool Conjugate, typename Rhs, typename Dest>
void SupernodalLU<MatrixType, OrderingType, Executor>::_solve_transposed_impl(const MatrixBase<Rhs>& b,
                                                                    MatrixBase<Dest>& x) const {
  if (!declineWithoutFactors(x)) return;
  const Index nrhs = b.cols();

  const DenseMatrix rhs = b;
  DenseMatrix solution(m_size, nrhs);
  solveTriangularTransposed<Conjugate>(rhs, solution);

  // refine against A^T (or A^H), preconditioned by the transposed LU solve.
  auto applyA = [this](const DenseMatrix& in, DenseMatrix& out) {
    if (Conjugate)
      out.noalias() = m_originalMatrix.adjoint() * in;
    else
      out.noalias() = m_originalMatrix.transpose() * in;
  };
  refineSolution(rhs, solution, applyA, [this](const DenseMatrix& in, DenseMatrix& out) {
    this->template solveTriangularTransposed<Conjugate>(in, out);
  });

  recordSolveStatus(rhs, solution, applyA);  // honest pass/fail on the final residual
  x = solution;
}

// ===========================================================================
//  Iterative / Krylov refinement
// ===========================================================================

template <typename MatrixType, typename OrderingType, typename Executor>
template <typename ApplyA, typename ApplyPrec>
void SupernodalLU<MatrixType, OrderingType, Executor>::refineSolution(const DenseMatrix& rhs,
                                                                      DenseMatrix& solution,
                                                                      ApplyA applyA,
                                                                      ApplyPrec applyPrec) const {
  m_lastRefinementIterations = 0;
  const RealScalar rhsNorm = rhs.norm();
  if (m_maxRefinementIterations <= 0 || rhsNorm == RealScalar(0) ||
      m_refinementMethod == supernodal_lu::Refinement::None)
    return;

  const Index n = rhs.rows();
  const Index nrhs = rhs.cols();

  // Each right-hand side is refined on its own: stopping tests on the norm of
  // the whole block would end the refinement of a small column once the large
  // ones had converged.
  if (nrhs > 1) {
    Index iterations = 0;
    for (Index c = 0; c < nrhs; ++c) {
      const DenseMatrix b1 = rhs.col(c);
      DenseMatrix x1 = solution.col(c);
      refineSolution(b1, x1, applyA, applyPrec);
      solution.col(c) = x1;
      iterations = numext::maxi(iterations, m_lastRefinementIterations);
    }
    m_lastRefinementIterations = iterations;
    return;
  }

  if (m_refinementMethod == supernodal_lu::Refinement::IterativeRefinement) {
    // stationary refinement: keep the best iterate and
    // stop on convergence, divergence, or the iteration cap.
    DenseMatrix best = solution;
    RealScalar bestNorm = NumTraits<RealScalar>::highest();
    RealScalar prevNorm = NumTraits<RealScalar>::highest();
    DenseMatrix product(n, nrhs), correction(n, nrhs);
    for (Index it = 0;; ++it) {
      applyA(solution, product);
      const DenseMatrix residual = rhs - product;
      const RealScalar resNorm = residual.norm();
      if (resNorm < bestNorm) {
        bestNorm = resNorm;
        best = solution;
      }
      if (resNorm <= m_refinementTolerance * rhsNorm) break;
      if (resNorm > prevNorm) break;
      if (it >= m_maxRefinementIterations) break;
      prevNorm = resNorm;
      applyPrec(residual, correction);
      solution += correction;
      ++m_lastRefinementIterations;
    }
    solution = best;
    return;
  }

  // BiCGStab, on the single column that is left by now.
  m_lastRefinementIterations = bicgstabColumn(applyA, applyPrec, rhs, solution);
}

// Preconditioned BiCGStab for one column: solve (op) x = b with preconditioner
// applyPrec ~= op^{-1}, starting from the given x. Returns the best iterate seen
// (so it never makes the direct solve worse) and the iteration count.
template <typename MatrixType, typename OrderingType, typename Executor>
template <typename ApplyA, typename ApplyPrec>
Index SupernodalLU<MatrixType, OrderingType, Executor>::bicgstabColumn(ApplyA applyA,
                                                                       ApplyPrec applyPrec,
                                                                       const DenseMatrix& b,
                                                                       DenseMatrix& x) const {
  const Index n = b.rows();
  const RealScalar bnorm = b.col(0).norm();
  const RealScalar threshold = m_refinementTolerance * bnorm;

  DenseMatrix tmp(n, 1);
  applyA(x, tmp);
  DenseMatrix r = b - tmp;
  DenseMatrix best = x;
  RealScalar bestNorm = r.col(0).norm();
  if (bestNorm <= threshold) return 0;

  const DenseMatrix rhat = r;  // shadow residual
  Scalar rho(1), alpha(1), omega(1);
  DenseMatrix v = DenseMatrix::Zero(n, 1), p = DenseMatrix::Zero(n, 1);
  DenseMatrix y(n, 1), s(n, 1), z(n, 1), t(n, 1);

  Index iters = 0;
  for (Index it = 0; it < m_maxRefinementIterations; ++it) {
    const Scalar rhoNew = rhat.col(0).dot(r.col(0));
    if (numext::abs(rhoNew) == RealScalar(0)) break;  // breakdown
    if (it == 0) {
      p = r;
    } else {
      const Scalar beta = (rhoNew / rho) * (alpha / omega);
      p = r + beta * (p - omega * v);
    }
    applyPrec(p, y);  // y = M^{-1} p
    applyA(y, v);     // v = op y
    const Scalar denom = rhat.col(0).dot(v.col(0));
    if (numext::abs(denom) == RealScalar(0)) break;
    alpha = rhoNew / denom;
    s = r - alpha * v;
    ++iters;
    const RealScalar snorm = s.col(0).norm();
    if (snorm <= threshold) {
      x += alpha * y;
      best = x;
      break;
    }
    applyPrec(s, z);  // z = M^{-1} s
    applyA(z, t);     // t = op z
    const Scalar tt = t.col(0).dot(t.col(0));
    if (numext::abs(tt) == RealScalar(0)) break;
    omega = t.col(0).dot(s.col(0)) / tt;
    x += alpha * y + omega * z;
    r = s - omega * t;
    rho = rhoNew;
    const RealScalar rnorm = r.col(0).norm();
    if (rnorm < bestNorm) {
      bestNorm = rnorm;
      best = x;
    }
    if (rnorm <= threshold) break;
    if (numext::abs(omega) == RealScalar(0)) break;  // breakdown
  }
  x = best;
  return iters;
}

}  // namespace Eigen

#endif  // SUPERNODAL_LU_H
