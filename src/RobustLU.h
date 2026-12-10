// RobustLU -- a fallback ladder, not a single strategy.
//
// Every other solver here commits to one approach and reports honestly when it
// fails. That is the right contract for a solver, and it leaves the caller
// holding a question they usually cannot answer: WHICH other setting would have
// worked? This class answers it by trying, and by saying afterwards what it did.
//
// WHAT THE LADDER IS FOR, measured rather than assumed
//
// Over this project's 33-matrix SuiteSparse quick tier:
//
//   * 25 of 33 succeed on the first rung. The ladder must -- and does -- cost
//     them exactly one factorization and nothing else.
//   * 4 are rescued by MC64 matching (Chebyshev3, CAG_mat1916, fd12, lhr10c).
//     By far the highest-value rung.
//   * 1 is rescued by true partial pivoting (shyy41), which LeftRightLU cannot
//     do by construction -- so that rung delegates to PointBlockLU.
//   * 3 cannot be rescued by any LU strategy (rw5151, foldoc, SmaGri). Recognising them
//     early matters as much as fixing the others: an MC64 attempt on lhr10c
//     costs 11.9 seconds, and spending that to confirm a failure is a bad trade.
//
// DIAGNOSIS-DIRECTED, NOT CHEAPEST-FIRST
//
// The obvious design climbs from cheap rungs to expensive ones. The measurement
// above says that is wrong. Extended-precision residuals need no refactorization
// at all -- the cheapest possible rung -- and they rescue NOTHING here, because
// every failure above is a BACKWARD-error failure and extended precision only
// converts an already-small backward error into a small forward one.
//
// So this class does not climb. It measures, diagnoses, and jumps to the rung
// that addresses the failure it actually observed:
//
//   backward error ~ eps, forward error small  -> done
//   structurally singular                      -> stop: no LU can fix this
//   backward error ~ eps, forward error large,
//       and kappa * eps < 1                    -> extended-residual RE-SOLVE
//   backward error ~ eps, forward error large,
//       and kappa * eps >= 1                   -> stop: the matrix, not the solver
//   backward error >> eps                      -> MC64 (bad diagonal)
//   backward error >> eps after MC64           -> true partial pivoting
//
// THE ONE RUNG THAT IS NOT A FALLBACK
//
// Below all of that sits a symmetric rung. If A is its own transpose, an LU of it
// computes a U that is the transpose of the L it already has, and SupernodalLDLT
// declines to: about half the arena and half the time, definite or indefinite.
// That is not an escalation, it is the cheaper answer to the same question, so it
// runs FIRST and only on a matrix that is actually symmetric.
//
// IS IT ACTUALLY CHEAPER? The rung asks rather than assumes. The two solvers do
// not produce the same structure -- this one orders the symmetric graph with AMD,
// LeftRightLU brings BTF and a matching to it -- and on some symmetric matrices
// that wins by more than the factor of two being saved. So the predicted fill of
// both is compared, from analyzePattern() alone and before either allocates, and
// the rung declines when its own is larger. The LU analysis is reused, so
// declining costs one symbolic analysis and no numeric work.
//
// It is otherwise a fast path and NOT a diagnosis. It is accepted only when it is
// UNAMBIGUOUSLY good: verified backward error and residual as for any rung, plus
// no perturbed pivot and a kappa small enough that nothing further could add
// anything. Anything else falls straight through to the ladder proper, which has
// the matching, the extended-precision residual and the structural-singularity
// detection this rung has none of.
//
// The stopping rules are the reason this step came after condition estimation.
// "The solver did badly" and "the matrix is unsolvable in this precision" look
// identical from a residual, and only the first is worth escalating. A small
// backward error next to a huge condition number is a solver that did
// everything right on a problem that has no answer in double.
//
// WHAT IT COSTS WHEN IT WORKS FIRST TIME
//
// One factorization, one solve, one O(nnz) backward error, and one condition
// estimate (4-5 triangular solves). No refactorization, no extra ordering. The
// diagnosis is cheap; only the rungs are expensive, and they run only when the
// diagnosis calls for them.
//
// WHY A SEPARATE CLASS
//
// Escalation is policy; LeftRightLU is mechanism. Keeping them apart preserves
// that class's contract -- one strategy, no hidden cost, nothing running that
// the caller did not ask for -- and avoids coupling it to PointBlockLU. Callers
// who want a single strategy keep using LeftRightLU and pay none of this.
//
// This Source Code Form is licensed under the Mozilla Public License v.2.0.

#ifndef ROBUST_LU_H
#define ROBUST_LU_H

#include <Eigen/SparseCore>

#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/OrderingMethods>
#include "MultifrontalQR.h"

#include "LeftRightLU.h"
#include "PointBlockLU.h"
#include "SupernodalLDLT.h"

namespace Eigen {

namespace robust_lu {

/** The rungs, in the order they are numbered rather than the order they run --
  * which rung runs next is a function of the diagnosis, not of this list. */
enum class Strategy {
  SymmetricLDLT,     ///< SupernodalLDLT: half the work, and only for a symmetric matrix.
  Default,           ///< LeftRightLU as it ships: equilibration, transversal matching, BTF.
  ExtendedResidual,  ///< Same factorization, re-solved with a double-double residual.
  MC64,              ///< Re-analyze with the exact maximum-product matching.
  MC64Extended,      ///< MC64 plus the extended-precision residual.
  PartialPivoting,   ///< PointBlockLU: true threshold pivoting, no perturbation.
  RankRevealing      ///< MultifrontalQR: least squares plus a verified rank, when no LU exists.
};

const char* strategyName(Strategy s);

/** Why the ladder stopped where it did. */
enum class Outcome {
  Solved,               ///< A rung produced a trustworthy answer to A x = b.
  RankDeficient,        ///< A verified LEAST-SQUARES answer, plus a rank. See below.
  StructurallySingular, ///< No LU exists and rank-revealing was unavailable or refused.
  IllConditioned,       ///< Backward-stable but unsolvable in this precision.
  Exhausted,            ///< Every permitted rung was tried and none succeeded.
  Infeasible            ///< Predicted fill exceeded the guard on every rung.
};

const char* outcomeName(Outcome o);

/** One rung's attempt, kept whether it succeeded or not: the log IS the report. */
struct Attempt {
  Strategy strategy = Strategy::Default;
  bool factored = false;
  bool accepted = false;
  double backwardError = 0;     ///< Oettli-Prager omega; the acceptance criterion.
  double conditionEstimate = 0;
  double growthFactor = 0;
  double probeResidual = 0;
  long long replacedPivots = 0;
  long long factorNonzeros = -1;      ///< nnzL + nnzU for an LU rung; nnz(R) for QR.
  long long denseRows = -1;           ///< Vertices above AMD's dense threshold; -1 for QR.
  long long rank = -1;                ///< Rank-revealing rung only; -1 elsewhere.
  double leastSquaresOptimality = 0;  ///< ||A^T r|| / (||A|| ||r||); see acceptable().
  double milliseconds = 0;
  std::string note;             ///< Why it was rejected, when it was.
};

}  // namespace robust_lu

/** \brief Sparse LU that escalates through fallback strategies rather than
  *        failing, and reports what it tried.
  *
  * \tparam MatrixType_ a column-major Eigen::SparseMatrix.
  *
  * Usage is the ordinary Eigen solver interface:
  * \code
  *   Eigen::RobustLU<Eigen::SparseMatrix<double>> solver;
  *   solver.compute(A);
  *   Eigen::VectorXd x = solver.solve(b);
  *   if (solver.info() != Eigen::Success) std::cerr << solver.report();
  * \endcode
  *
  * Unlike every other option in this project, escalation is ON by default here:
  * choosing this class IS the opt-in.
  */
template <typename MatrixType_>
class RobustLU : public SparseSolverBase<RobustLU<MatrixType_>> {
 protected:
  typedef SparseSolverBase<RobustLU<MatrixType_>> Base;
  using Base::m_isInitialized;

 public:
  typedef MatrixType_ MatrixType;
  typedef typename MatrixType::Scalar Scalar;
  typedef typename MatrixType::RealScalar RealScalar;
  typedef typename MatrixType::StorageIndex StorageIndex;
  typedef Matrix<Scalar, Dynamic, Dynamic, ColMajor> DenseMatrix;
  typedef Matrix<Scalar, Dynamic, 1> DenseVector;
  typedef Eigen::LeftRightLU<MatrixType> DirectSolver;
  typedef Eigen::PointBlockLU<MatrixType> PivotingSolver;
  // Lower triangle: the input is symmetric by the time this rung runs, so either
  // triangle would do, and the solver ignores the one it is not told to read.
  typedef Eigen::SupernodalLDLT<MatrixType, Lower> SymmetricSolver;
  // Serial, like every rung here. MultifrontalQR picks its own ordering and
  // engine, equilibrates, and verifies the rank it reports.
  typedef Eigen::MultifrontalQR<MatrixType> RankRevealingSolver;

  enum {
    ColsAtCompileTime = MatrixType::ColsAtCompileTime,
    MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
  };

  using Base::_solve_impl;

  RobustLU() { init(); }
  explicit RobustLU(const MatrixType& matrix) {
    init();
    compute(matrix);
  }

  void compute(const MatrixType& matrix);

  template <typename Rhs, typename Dest>
  void _solve_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& x) const;

  inline Index rows() const { return m_size; }
  inline Index cols() const { return m_size; }
  ComputationInfo info() const { return m_info; }
  const std::string& lastErrorMessage() const { return m_lastError; }

  /** The strategy that produced the factorization in use. */
  robust_lu::Strategy strategy() const { return m_strategy; }
  /** Why the ladder stopped. */
  robust_lu::Outcome outcome() const { return m_outcome; }
  /** Every rung tried, in order, accepted or not. */
  const std::vector<robust_lu::Attempt>& attempts() const { return m_attempts; }
  /** A human-readable account of what was tried and why. */
  std::string report() const;

  /** How far the ladder may climb. Default: all the way.
    *  Set to Strategy::Default to disable escalation entirely, which makes this
    *  class a thin wrapper over LeftRightLU plus the diagnosis. */
  void setMaxStrategy(robust_lu::Strategy s) { m_maxStrategy = s; }
  robust_lu::Strategy maxStrategy() const { return m_maxStrategy; }

  /** Backward error above which a rung is rejected. Default 1e-6.
    *
    *  Calibrated, not guessed. Over this project's SuiteSparse quick tier the
    *  omega of every matrix that solves acceptably tops out at 3.9e-08 (median
    *  7.8e-16), while the worst omega of any matrix that does NOT starts at
    *  1.2e-02 -- six clear orders of magnitude of gap. 1e-6 sits in the middle
    *  of it with four orders of margin on each side, and matches the scale
    *  LeftRightLU::setSolveFailureThreshold already uses.
    *
    *  A tighter threshold is expensive rather than safer: the first version of
    *  this class used 64*eps and escalated 8 matrices that were already fine,
    *  at up to 11.9 seconds each. */
  void setBackwardErrorTolerance(const RealScalar& tol) { m_backwardTolerance = tol; }
  RealScalar backwardErrorTolerance() const { return m_backwardTolerance; }

  /** Relative residual above which a rung is rejected. Default 1e-6, matching
    *  LeftRightLU::setSolveFailureThreshold -- a rung must satisfy BOTH this and
    *  the backward-error tolerance (see acceptable()). */
  void setResidualTolerance(const RealScalar& tol) { m_residualTolerance = tol; }
  RealScalar residualTolerance() const { return m_residualTolerance; }

  /** Fill guard applied to every rung (see LeftRightLU::setMaxFactorNonzeros). */
  void setMaxFactorNonzeros(Index limit) { m_maxFactorNonzeros = limit; }
  Index maxFactorNonzeros() const { return m_maxFactorNonzeros; }

  /** The right-hand side the ladder uses to judge a rung.
    *
    * The awkward part of the design, stated plainly: a backward error needs a
    * right-hand side, and compute() has none. The ladder therefore judges each
    * rung against a deterministic probe -- b = A*x with x_i = 1 + sin(i)/2 --
    * because a factorization broken enough to matter is broken for essentially
    * any b. Supply your own when you know it; the per-solve honesty check in
    * LeftRightLU still measures the REAL right-hand side afterwards either way. */
  void setProbeRightHandSide(const DenseVector& b) { m_probe = b; }

  // --- dense rows -----------------------------------------------------------

  /** Vertices above AMD's dense threshold in the eliminated graph, or -1 if no
    *  LU rung ran. Free -- measured during the symbolic analysis. */
  Index denseRowCount() const { return m_denseRowCount; }

  /** How much fill those vertices are costing, as a ratio against what a
    *  bordered factorization could achieve (see
    *  LeftRightLU::denseRowFillPenalty). NaN unless the ladder had to escalate.
    *
    *  Computed only when a rung is rejected, because that is the only time it is
    *  actionable, and it costs a symbolic analysis -- trivial next to the
    *  refactorization the escalation is about to do, but not worth imposing on
    *  the 19 of 33 corpus matrices that never leave the first rung.
    *
    *  **The usual response is a different ordering, not a different solver.**
    *  AMD already orders dense vertices last, and on the corpus matrices with a
    *  handful of very dense rows this measures exactly 1.00 -- meaning they cost
    *  nothing at all. Where it is larger the cause is many moderately dense
    *  rows, and METIS or COLAMD often recovers most of it. */
  double denseRowFillPenalty() const { return m_denseRowPenalty; }

  /** Numerical rank, verified by the rank-revealing QR: from the terminal rung,
    *  or from the rank check of an answer with kappa * eps in [1e-3, 1). -1 when
    *  no QR ran. */
  Index rank() const { return m_rank; }

  /** True when the answer is a LEAST-SQUARES solution rather than a solution of
    *  A x = b, i.e. when outcome() == RankDeficient.
    *
    *  Worth checking explicitly. The answer is the MINIMUM-NORM least-squares
    *  solution -- pinv(A) b up to the rank decision -- which is the one well
    *  defined choice among the infinitely many a singular system has. If the
    *  null space is too large to form (see MultifrontalQR's
    *  setMaxNullSpaceScalars), the rung falls back to the basic solution (free
    *  variables zero) and lastErrorMessage() says which one you got. */
  bool isLeastSquares() const { return m_outcome == robust_lu::Outcome::RankDeficient; }

  /** Guards on what the rank-revealing rung will attempt.
    *
    * The fill guard is on the nnz(R) the QR's own symbolic analysis predicts,
    * checked before any numeric work. The LU fill an earlier rung measured is
    * NOT a usable predictor: Mallya/lhr10c carries 57 M scalars of LU fill and
    * factors by QR in 0.13 s, while Pajek/foldoc's 52 M takes 20 s. What the
    * QR analysis predicts tracks the cost directly -- see
    * doc/RobustLU.md for the measured rung. Default 25e6 scalars, which
    * admits foldoc (~20 M, 20 s serial) and nothing much larger. Set 0 to
    * disable.
    *
    * The row cap is an optional backstop on size alone. Default 0 (off). */
  void setMaxRankRevealingFill(long long scalars) { m_maxRankRevealingFill = scalars; }
  long long maxRankRevealingFill() const { return m_maxRankRevealingFill; }
  void setMaxRankRevealingSize(Index rows) { m_maxRankRevealingRows = rows; }
  Index maxRankRevealingSize() const { return m_maxRankRevealingRows; }

  /** How far A may miss being its own transpose and still be offered to the
    *  symmetric rung: ||A - A^H|| <= tol * ||A||. Default 1e-12. Set 0 to demand
    *  exact symmetry, or a negative value to skip the rung entirely.
    *
    *  A tolerance is safe here in a way it usually is not, because the rung is
    *  VERIFIED like every other one. Reading a triangle of a not-quite-symmetric
    *  matrix factors a matrix that differs from A by the asymmetry, which is
    *  precisely what the backward error then measures -- so a tolerance that was
    *  too generous shows up as a rejected rung, not as a wrong answer. */
  void setSymmetryTolerance(const RealScalar& tol) { m_symmetryTolerance = tol; }
  RealScalar symmetryTolerance() const { return m_symmetryTolerance; }

  /** Whether compute() found the matrix symmetric enough to offer the symmetric
    *  rung. False for an unsymmetric matrix and for one the tolerance excluded;
    *  says nothing about whether that rung then succeeded. */
  bool matrixIsSymmetric() const { return m_matrixIsSymmetric; }

  /** Diagnostics from the accepted rung. */
  RealScalar backwardError() const { return m_backwardError; }
  RealScalar conditionEstimate() const { return m_conditionEstimate; }
  Index nnzL() const;
  Index nnzU() const;

 private:
  void init() {
    m_size = 0;
    m_info = InvalidInput;
    m_strategy = robust_lu::Strategy::Default;
    m_outcome = robust_lu::Outcome::Exhausted;
    m_maxStrategy = robust_lu::Strategy::RankRevealing;  // the full ladder
    m_backwardTolerance = RealScalar(1e-6);
    m_residualTolerance = RealScalar(1e-6);
    m_maxRankRevealingRows = 0;
    m_maxRankRevealingFill = 25000000;
    m_leastSquaresTolerance = RealScalar(1e-8);
    m_symmetryTolerance = RealScalar(1e-12);
    m_matrixIsSymmetric = false;
    m_rank = -1;
    m_denseRowCount = -1;
    m_denseRowPenalty = NumTraits<double>::quiet_NaN();
    m_maxFactorNonzeros = 0;
    m_backwardError = NumTraits<RealScalar>::quiet_NaN();
    m_conditionEstimate = NumTraits<RealScalar>::quiet_NaN();
    m_usePivoting = false;
    m_useRankRevealing = false;
    m_useSymmetric = false;
    m_isInitialized = false;
  }

  /** ||A - A^H|| <= tol * ||A||, computed once per compute(). One transpose and
    *  one subtraction -- negligible against the factorization it may save. */
  bool symmetricEnough(const MatrixType& matrix) const {
    if (m_symmetryTolerance < RealScalar(0)) return false;
    MatrixType transposed = matrix.adjoint();
    const RealScalar scale = matrix.norm();
    const RealScalar gap = MatrixType(matrix - transposed).norm();
    if (!(numext::isfinite)(gap)) return false;
    return gap <= m_symmetryTolerance * (scale > RealScalar(0) ? scale : RealScalar(1));
  }

  /** Configure and run one LeftRightLU rung; returns its attempt record.
   *
   *  With `reuseAnalysis` the existing m_direct is taken as already analyzed and
   *  only factorize() runs -- used when the symmetric rung analyzed it to compare
   *  predicted fill and then declined, so that comparison costs nothing. */
  robust_lu::Attempt runDirect(const MatrixType& matrix, robust_lu::Strategy s,
                               bool reuseAnalysis = false);
  /** kappa_1(A) for an m_direct whose factorization replaced pivots.
    *
    * LeftRightLU::conditionEstimate() describes the operator its factors invert,
    * and under static pivoting that is A + E, not A. A replaced pivot is one
    * that was TOO SMALL, so E regularises: the estimate comes out near
    * 1 / (static pivot) whatever kappa(A) is -- 2.7e10 against a true 2.8e16 on
    * a Neumann Laplacian with a 2^-45 shift. The kappa * eps test below then
    * passes, the probe's backward error is fine, and an answer wrong in the
    * first digit was accepted as Solved.
    *
    * So the inverse is applied by solve() instead of by the bare factors: the
    * refinement there works against A, each application is backward stable for
    * A, and an estimate of ||A^-1|| through it cannot land far below
    * min(kappa(A), 1/eps) -- which is all the kappa * eps test needs. Measured on
    * that family, it matches the exact kappa_1 to three digits from 5e10 to
    * 4e18, for four extra solves, paid only when a pivot was replaced. */
  double refinedConditionEstimate(const MatrixType& matrix);
  /** Attempt records kappa as a double. +inf there -- an overflowing estimate,
    * or a wider Scalar's kappa beyond double's range -- would read as "no
    * estimate" in the kappa * eps test and be accepted; DBL_MAX reads as what it
    * is. NaN (no estimate at all) passes through. */
  static double finiteOrMax(double kappa) {
    return kappa > (std::numeric_limits<double>::max)() ? (std::numeric_limits<double>::max)() : kappa;
  }
  /** Re-solve the EXISTING factorization with a double-double residual. No
    *  refactorization, no re-analysis -- this is the one genuinely cheap rung.
    *  `label` is ExtendedResidual after the default rung, MC64Extended after
    *  MC64. */
  robust_lu::Attempt resolveExtended(const MatrixType& matrix,
                                     robust_lu::Strategy label = robust_lu::Strategy::ExtendedResidual);
  /** Concludes a ladder whose rung `a` was accepted as backward stable: Solved,
    *  re-solved with an extended residual when kappa costs digits and `extendable`
    *  (the rung's factors are m_direct's), or IllConditioned when kappa * eps
    *  >= 1. Every accepting LU rung goes through it, so no rung can report Solved
    *  on a backward error alone. */
  void concludeStable(const MatrixType& matrix, const robust_lu::Attempt& a, bool extendable,
                      robust_lu::Strategy extendedLabel);
  robust_lu::Attempt runPivoting(const MatrixType& matrix);
  /** The symmetric fast path. Runs first and only on a symmetric matrix.
   *
   *  Sets `directAnalyzed` when it has left m_direct analyzed and ready, which it
   *  does whenever it got as far as comparing predicted fill. */
  robust_lu::Attempt runSymmetric(const MatrixType& matrix, bool& directAnalyzed);
  robust_lu::Attempt runRankRevealing(const MatrixType& matrix);
  /** The terminal rung, entered only from a diagnosis that says no LU exists. */
  bool tryRankRevealing(const MatrixType& matrix);
  /** False, logging why as an attempt, when setMaxStrategy or the size cap rule
    *  the rank-revealing QR out. `purpose` prefixes the logged note. */
  bool rankRevealingAllowed(const MatrixType& matrix, const char* purpose);
  /** Makes the accepted QR attempt `a` the answer: RankDeficient when its rank
    *  is below n, Solved otherwise. */
  void adoptRankRevealing(const MatrixType& matrix, const robust_lu::Attempt& a);
  /** The rank check of a backward-stable LU answer whose kappa * eps lies in
    *  [1e-3, 1): the QR's verified rank decides. Below n, the QR's least-squares
    *  answer replaces the LU one (RankDeficient); at n, the LU answer stands and
    *  the QR is released. */
  void checkRank(const MatrixType& matrix);
  DenseVector probeFor(const MatrixType& matrix) const;
  /** Whether a rung's result may be handed to the caller.
    *
    * BOTH conditions are needed, and the second was learned the hard way. The
    * componentwise backward error is relative to |A||x| + |b|, so a solution
    * whose magnitude has blown up makes omega look excellent while ||Ax-b||/||b||
    * sits at 0.17 -- measured on Bai/rw5151, which this class accepted and
    * returned as a success until the residual joined the test. An unflagged
    * wrong answer is the one outcome this class exists to prevent, so the
    * criterion is the conjunction. */
  static std::string rejection(const robust_lu::Attempt& a) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "rejected: omega=%.2e, relative residual=%.2e", a.backwardError,
                  a.probeResidual);
    return buf;
  }
  /** Acceptance for the rank-revealing rung, which needs a DIFFERENT test.
    *
    * Demanding a small residual would be wrong: on an inconsistent system a
    * nonzero residual IS the answer, and least squares is what was asked for.
    * The right test is that the residual is orthogonal to the range of A.
    *
    * But that test is only meaningful when the residual is genuinely nonzero.
    * When the system turns out consistent and is solved exactly, ||r|| ~ 1e-16
    * and ||A^T r|| / (||A|| ||r||) becomes a ratio of two tiny numbers -- pure
    * noise. Measured on Pajek/SmaGri, solved to a relative residual of 2.7e-16,
    * that ratio reads 9.9e-02, which would reject a perfect answer. So: use the
    * residual test when the residual is negligible, the optimality test when it
    * is not. Getting this the wrong way round rejects every good answer. */
  bool acceptableLeastSquares(const robust_lu::Attempt& a, bool finite) const {
    if (!finite) return false;
    const RealScalar resid = RealScalar(a.probeResidual);
    const RealScalar optimality = RealScalar(a.leastSquaresOptimality);
    if (!(numext::isfinite)(resid) || !(numext::isfinite)(optimality)) return false;
    if (resid <= m_residualTolerance) return true;   // consistent, and solved
    return optimality <= m_leastSquaresTolerance;    // inconsistent, but optimal
  }

  bool acceptable(const robust_lu::Attempt& a, bool finite) const {
    if (!finite) return false;
    const RealScalar omega = RealScalar(a.backwardError);
    const RealScalar resid = RealScalar(a.probeResidual);
    if (!(numext::isfinite)(omega) || !(numext::isfinite)(resid)) return false;
    return omega <= m_backwardTolerance && resid <= m_residualTolerance;
  }

  StorageIndex m_size;
  ComputationInfo m_info;
  std::string m_lastError;
  robust_lu::Strategy m_strategy;
  robust_lu::Outcome m_outcome;
  robust_lu::Strategy m_maxStrategy;
  RealScalar m_backwardTolerance;
  RealScalar m_residualTolerance;
  Index m_maxRankRevealingRows;
  long long m_maxRankRevealingFill;
  RealScalar m_leastSquaresTolerance;
  RealScalar m_symmetryTolerance;
  bool m_matrixIsSymmetric;
  Index m_rank;
  Index m_denseRowCount;
  double m_denseRowPenalty;
  Index m_maxFactorNonzeros;
  RealScalar m_backwardError;
  RealScalar m_conditionEstimate;
  std::vector<robust_lu::Attempt> m_attempts;
  DenseVector m_probe;

  // Which solver holds the accepted factors. Only one is ever true.
  bool m_usePivoting;
  bool m_useRankRevealing;
  bool m_useSymmetric;
  // Held by pointer, not by value: neither solver is copy-assignable (a thread
  // pool and a mutex among the members), and each rung needs a clean instance
  // rather than one carrying the previous rung's settings.
  std::unique_ptr<DirectSolver> m_direct;
  std::unique_ptr<PivotingSolver> m_pivoting;
  std::unique_ptr<RankRevealingSolver> m_rankRevealing;
  std::unique_ptr<SymmetricSolver> m_symmetric;
};

// ===========================================================================
//  Implementation
// ===========================================================================

namespace robust_lu {

inline const char* strategyName(Strategy s) {
  switch (s) {
    case Strategy::SymmetricLDLT: return "symmetric LDL^T (SupernodalLDLT)";
    case Strategy::Default: return "default (transversal matching + BTF)";
    case Strategy::ExtendedResidual: return "extended-precision residual re-solve";
    case Strategy::MC64: return "MC64 maximum-product matching";
    case Strategy::MC64Extended: return "MC64 + extended-precision residual";
    case Strategy::PartialPivoting: return "true partial pivoting (PointBlockLU)";
    default: return "rank-revealing QR (least squares)";
  }
}

inline const char* outcomeName(Outcome o) {
  switch (o) {
    case Outcome::Solved: return "solved";
    case Outcome::RankDeficient: return "rank deficient -- least-squares answer";
    case Outcome::StructurallySingular: return "structurally singular";
    case Outcome::IllConditioned: return "too ill-conditioned for this precision";
    case Outcome::Infeasible: return "predicted fill exceeds the guard";
    default: return "no strategy succeeded";
  }
}

}  // namespace robust_lu

template <typename MatrixType>
typename RobustLU<MatrixType>::DenseVector RobustLU<MatrixType>::probeFor(
    const MatrixType& matrix) const {
  if (m_probe.size() == matrix.rows()) return m_probe;
  DenseVector x(matrix.rows());
  for (Index i = 0; i < matrix.rows(); ++i)
    x[i] = Scalar(RealScalar(1) + RealScalar(0.5) * numext::sin(RealScalar(i)));
  return matrix * x;
}

template <typename MatrixType>
robust_lu::Attempt RobustLU<MatrixType>::runDirect(const MatrixType& matrix, robust_lu::Strategy s,
                                                   bool reuseAnalysis) {
  using namespace robust_lu;
  Attempt a;
  a.strategy = s;
  const auto t0 = std::chrono::steady_clock::now();

  if (reuseAnalysis) {
    // The symmetric rung already analyzed this instance with exactly these
    // settings in order to compare predicted fill; only the numeric phase is
    // left. The time below therefore excludes an analysis that was already paid
    // for and charged to that attempt.
    eigen_assert(m_direct && "runDirect(reuseAnalysis) without an analyzed solver");
    m_direct->factorize(matrix);
  } else {
    m_direct.reset(new DirectSolver());
    m_direct->setErrorBounds(true);
    if (m_maxFactorNonzeros > 0) m_direct->setMaxFactorNonzeros(m_maxFactorNonzeros);
    if (s == Strategy::MC64 || s == Strategy::MC64Extended)
      m_direct->setMatchingMethod(supernodal_lu::MatchingMethod::MC64);
    if (s == Strategy::ExtendedResidual || s == Strategy::MC64Extended) {
      m_direct->setExtendedPrecisionResidual(true);
      m_direct->setRefinementMethod(left_right_lu::Refinement::IterativeRefinement);
      m_direct->setRefineOnlyIfPerturbed(false);
    }
    m_direct->compute(matrix);
  }
  const auto elapsed = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  if (m_direct->info() != Success) {
    a.milliseconds = elapsed();
    a.note = m_direct->lastErrorMessage();
    return a;
  }
  a.factored = true;

  const DenseVector probe = probeFor(matrix);
  const DenseVector x = m_direct->solve(probe);
  a.milliseconds = elapsed();
  a.backwardError = double(m_direct->lastBackwardError());
  a.conditionEstimate = finiteOrMax(double(m_direct->conditionEstimate()));
  a.growthFactor = double(m_direct->growthFactor());
  a.replacedPivots = (long long)m_direct->replacedPivots();
  a.factorNonzeros = (long long)m_direct->nnzL() + m_direct->nnzU();
  a.denseRows = (long long)m_direct->denseRowCount();
  const RealScalar bn = probe.norm();
  a.probeResidual = double(bn > RealScalar(0) ? (matrix * x - probe).norm() / bn
                                              : (matrix * x - probe).norm());
  a.accepted = acceptable(a, x.allFinite());
  if (!a.accepted) a.note = rejection(a);
  // Last, because its solves overwrite m_direct's per-solve diagnostics read above.
  if (a.replacedPivots > 0) a.conditionEstimate = refinedConditionEstimate(matrix);
  return a;
}

template <typename MatrixType>
double RobustLU<MatrixType>::refinedConditionEstimate(const MatrixType& matrix) {
  const Index n = matrix.cols();
  auto applyInv = [&](const DenseVector& in, DenseVector& out) { out = m_direct->solve(in); };
  auto applyInvAdj = [&](const DenseVector& in, DenseVector& out) { out = m_direct->adjoint().solve(in); };
  const RealScalar invNorm = left_right_lu::oneNormEstimate<Scalar>(n, applyInv, applyInvAdj);
  return finiteOrMax(double(left_right_lu::oneNorm(matrix) * invNorm));
}

template <typename MatrixType>
robust_lu::Attempt RobustLU<MatrixType>::resolveExtended(const MatrixType& matrix,
                                                         robust_lu::Strategy label) {
  using namespace robust_lu;
  Attempt a;
  a.strategy = label;
  const auto t0 = std::chrono::steady_clock::now();

  // The factorization is reused untouched: only the refinement settings change,
  // and those are consumed at solve() time. That is what makes this rung cost
  // one solve rather than one factorization.
  const bool priorExtended = m_direct->extendedPrecisionResidual();
  const left_right_lu::Refinement priorMethod = m_direct->refinementMethod();
  const bool priorOnlyIfPerturbed = m_direct->refineOnlyIfPerturbed();
  m_direct->setExtendedPrecisionResidual(true);
  m_direct->setRefinementMethod(left_right_lu::Refinement::IterativeRefinement);
  m_direct->setRefineOnlyIfPerturbed(false);

  const DenseVector probe = probeFor(matrix);
  const DenseVector x = m_direct->solve(probe);
  a.milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  a.factored = true;
  a.backwardError = double(m_direct->lastBackwardError());
  a.conditionEstimate = finiteOrMax(double(m_direct->conditionEstimate()));
  a.growthFactor = double(m_direct->growthFactor());
  a.replacedPivots = (long long)m_direct->replacedPivots();
  const RealScalar bn = probe.norm();
  a.probeResidual = double(bn > RealScalar(0) ? (matrix * x - probe).norm() / bn
                                              : (matrix * x - probe).norm());
  a.accepted = acceptable(a, x.allFinite());
  if (a.accepted) {
    a.note =
        "recovers digits lost to conditioning; kept (the factorization is unchanged, only the "
        "refinement is)";
  } else {
    // NOT "never worse": stationary refinement on the factors of a perturbed
    // matrix can diverge where the default Krylov refinement converges
    // (FIDAP/ex23: omega 3e-4 here against 4e-12 without). A rejected re-solve
    // must not leave its settings behind, or every later solve() of the caller
    // runs the worse method.
    m_direct->setExtendedPrecisionResidual(priorExtended);
    m_direct->setRefinementMethod(priorMethod);
    m_direct->setRefineOnlyIfPerturbed(priorOnlyIfPerturbed);
    a.note = rejection(a);
  }
  if (a.replacedPivots > 0) a.conditionEstimate = refinedConditionEstimate(matrix);
  return a;
}

template <typename MatrixType>
robust_lu::Attempt RobustLU<MatrixType>::runPivoting(const MatrixType& matrix) {
  using namespace robust_lu;
  Attempt a;
  a.strategy = Strategy::PartialPivoting;
  const auto t0 = std::chrono::steady_clock::now();

  m_pivoting.reset(new PivotingSolver());
  m_pivoting->compute(matrix);
  const auto elapsed = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  if (m_pivoting->info() != Success) {
    a.milliseconds = elapsed();
    a.note = m_pivoting->lastErrorMessage();
    return a;
  }
  a.factored = true;

  const DenseVector probe = probeFor(matrix);
  const DenseVector x = m_pivoting->solve(probe);
  a.milliseconds = elapsed();
  // PointBlockLU exposes no backward error of its own, so it is measured here
  // with the same Oettli-Prager routine the other rungs are judged by -- the
  // comparison would be meaningless otherwise.
  a.backwardError = double(left_right_lu::componentwiseBackwardError(matrix, probe, x));
  const RealScalar bn = probe.norm();
  a.probeResidual = double(bn > RealScalar(0) ? (matrix * x - probe).norm() / bn
                                              : (matrix * x - probe).norm());
  a.replacedPivots = 0;  // threshold pivoting never perturbs a pivot
  a.factorNonzeros = (long long)m_pivoting->nnzL() + m_pivoting->nnzU();
  a.accepted = acceptable(a, x.allFinite());
  if (!a.accepted) a.note = rejection(a);
  // The factors are of A itself, so their Hager-Higham estimate is honest: no
  // refined estimate is needed, as it is for perturbed LeftRightLU factors.
  if (a.accepted) a.conditionEstimate = finiteOrMax(double(m_pivoting->conditionEstimate()));
  return a;
}

template <typename MatrixType>
void RobustLU<MatrixType>::concludeStable(const MatrixType& matrix, const robust_lu::Attempt& a,
                                          bool extendable, robust_lu::Strategy extendedLabel) {
  using namespace robust_lu;
  m_strategy = a.strategy;
  m_outcome = Outcome::Solved;
  m_info = Success;
  m_backwardError = RealScalar(a.backwardError);
  m_conditionEstimate = RealScalar(a.conditionEstimate);

  // Backward-stable. The only remaining question is whether conditioning has
  // eaten the answer anyway, and whether anything can be done about it.
  const double kappaEps = a.conditionEstimate * double(NumTraits<RealScalar>::epsilon());
  if (kappaEps < 1.0 || !(numext::isfinite)(kappaEps)) {
    if (extendable && kappaEps >= 0.001 && int(m_maxStrategy) >= int(extendedLabel)) {
      // Backward-stable but losing digits to conditioning, and still inside
      // the range where extra residual precision can recover them. This rung
      // re-solves the SAME factors -- one extra solve, no refactorization.
      // It is kept only if the probe accepts it: on the factors of a perturbed
      // matrix the stationary refinement it uses can diverge, and a rejected
      // re-solve restores the refinement settings it found.
      Attempt ext = resolveExtended(matrix, extendedLabel);
      m_attempts.push_back(ext);
      if (ext.accepted) {
        m_strategy = ext.strategy;
        m_backwardError = RealScalar(ext.backwardError);
        m_conditionEstimate = RealScalar(ext.conditionEstimate);
      }
    }
    // In the same band a backward-stable LU answer can come from a matrix that
    // is numerically singular: the probe is consistent, so the LU returns *a*
    // solution, but an arbitrary one, and a wrong one for an inconsistent b.
    // kappa alone cannot tell (it sits just below 1/eps either way), so the
    // QR's verified rank decides. Measured on the corpus, the band held six
    // matrices, three of them rank deficient; every matrix below it was full
    // rank.
    if (kappaEps >= 0.001) checkRank(matrix);
    return;
  }
  // kappa * eps >= 1: no digit of the answer is supported and no rung can
  // change that. Escalating here would burn full factorizations to rediscover
  // a property of the matrix -- and a rung reached by escalation is no
  // exception: it repaired the backward error, not the conditioning.
  m_outcome = Outcome::IllConditioned;
  m_info = NumericalIssue;
  m_lastError =
      "RobustLU: the factorization is backward stable and its residual is small, but the "
      "estimated condition number leaves no correct digits guaranteed. The answer may still be "
      "accurate -- a condition number is a worst-case bound, not a measurement -- and there is "
      "no way to tell from the residual, which is exactly why this is flagged. This is the "
      "matrix, not the solver: no fallback strategy can recover it in this precision.";
}

template <typename MatrixType>
robust_lu::Attempt RobustLU<MatrixType>::runSymmetric(const MatrixType& matrix,
                                                      bool& directAnalyzed) {
  using namespace robust_lu;
  Attempt a;
  a.strategy = Strategy::SymmetricLDLT;
  const auto t0 = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  m_symmetric.reset(new SymmetricSolver());
  if (m_maxFactorNonzeros > 0) m_symmetric->setMaxFactorNonzeros(m_maxFactorNonzeros);
  m_symmetric->analyzePattern(matrix);
  if (m_symmetric->info() != Success) {
    a.milliseconds = elapsed();
    a.note = m_symmetric->lastErrorMessage();
    return a;
  }

  // IS IT ACTUALLY CHEAPER? Ask, rather than assume. Dropping U is worth about
  // half the arena FOR THE SAME STRUCTURE, but the two solvers do not produce the
  // same structure: this one orders the symmetric graph with AMD, while
  // LeftRightLU brings block triangular form and a matching to the same matrix,
  // and on some symmetric matrices that wins by more than the factor of two being
  // saved. Measured on GHS_indef/sit100, the LDL^T predicts 5.49M scalars against
  // LeftRightLU's 2.50M, and factors in 673 ms against 99 ms -- so the "cheaper
  // answer to the same question" is 7x more expensive there.
  //
  // Both predictions come from analyzePattern() alone, before either solver
  // allocates anything, so the comparison is decided on structure and costs one
  // symbolic analysis. The LU analysis is not wasted when the answer comes back
  // "no": runDirect reuses it.
  m_direct.reset(new DirectSolver());
  m_direct->setErrorBounds(true);
  if (m_maxFactorNonzeros > 0) m_direct->setMaxFactorNonzeros(m_maxFactorNonzeros);
  m_direct->analyzePattern(matrix);
  directAnalyzed = m_direct->info() == Success;

  const long long ldltFill = (long long)m_symmetric->predictedFactorNonzeros();
  const long long luFill = (long long)m_direct->predictedFactorNonzeros();
  a.factorNonzeros = ldltFill;
  if (directAnalyzed && luFill > 0 && ldltFill > luFill) {
    char buf[300];
    std::snprintf(buf, sizeof(buf),
                  "declined on structure: this factorization would store %lld scalars against the "
                  "LU rung's %lld (%.2fx), so dropping U does not pay here",
                  ldltFill, luFill, double(ldltFill) / double(luFill));
    a.note = buf;
    a.milliseconds = elapsed();
    return a;
  }

  m_symmetric->factorize(matrix);
  if (m_symmetric->info() != Success) {
    a.milliseconds = elapsed();
    a.note = m_symmetric->lastErrorMessage();
    return a;
  }
  a.factored = true;

  const DenseVector probe = probeFor(matrix);
  const DenseVector x = m_symmetric->solve(probe);
  a.milliseconds = elapsed();
  // Like PointBlockLU, this solver publishes no backward error of its own, so it
  // is measured with the same Oettli-Prager routine every other rung is judged
  // by -- the comparison would be meaningless otherwise.
  a.backwardError = double(left_right_lu::componentwiseBackwardError(matrix, probe, x));
  a.replacedPivots = (long long)m_symmetric->replacedPivots();
  a.factorNonzeros = (long long)m_symmetric->nnzL();  // there is no U; that is the point
  const RealScalar bn = probe.norm();
  a.probeResidual = double(bn > RealScalar(0) ? (matrix * x - probe).norm() / bn
                                              : (matrix * x - probe).norm());

  // Without a kappa the symmetric rung would be a hole in the one guarantee this
  // class exists for: "ill-conditioned" and "the solver did badly" look identical
  // from a residual, and only a kappa separates them. SupernodalLDLT computes one
  // on demand (Hager-Higham over its own factor solve), so the rung just asks.
  a.conditionEstimate = double(m_symmetric->conditionEstimate());
  a.milliseconds = elapsed();

  // ACCEPTED ONLY WHEN UNAMBIGUOUSLY GOOD. Beyond the usual backward error and
  // residual: nothing perturbed, and comfortably enough conditioned that no
  // further rung could add anything. Every other case -- a perturbed pivot, a
  // kappa large enough to be losing digits, a kappa large enough that nothing can
  // help -- falls through to the ladder proper, which has the matching, the
  // extended-precision residual and the structural-singularity diagnosis that
  // this rung has none of. The cost of falling through is one LDL^T, about half
  // an LU; the cost of NOT falling through would be a quieter answer than the
  // class promises.
  const double kappaEps = a.conditionEstimate * double(NumTraits<RealScalar>::epsilon());
  const bool wellConditioned = (numext::isfinite)(kappaEps) && kappaEps < 0.001;
  a.accepted = acceptable(a, x.allFinite()) && a.replacedPivots == 0 && wellConditioned;
  if (!a.accepted) {
    a.note = rejection(a);
    char buf[260];
    if (a.replacedPivots > 0)
      std::snprintf(buf, sizeof(buf),
                    "; %lld pivots were perturbed, so the ladder runs anyway -- it can diagnose "
                    "that and this rung cannot",
                    a.replacedPivots);
    else if (!wellConditioned)
      std::snprintf(buf, sizeof(buf),
                    "; kappa*eps=%.2e leaves digits at stake, and recovering or diagnosing them "
                    "is the ladder's job, not this rung's",
                    kappaEps);
    else
      buf[0] = '\0';
    a.note += buf;
  } else {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "symmetric: %lld 2x2 pivot blocks, inertia (%lld+, %lld-, %lld0)",
                  (long long)m_symmetric->pivotBlocks2x2(),
                  (long long)m_symmetric->inertia().positive,
                  (long long)m_symmetric->inertia().negative,
                  (long long)m_symmetric->inertia().zero);
    a.note = buf;
  }
  return a;
}

template <typename MatrixType>
robust_lu::Attempt RobustLU<MatrixType>::runRankRevealing(const MatrixType& matrix) {
  using namespace robust_lu;
  Attempt a;
  a.strategy = Strategy::RankRevealing;
  const auto t0 = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  m_rankRevealing.reset(new RankRevealingSolver());
  m_rankRevealing->analyzePattern(matrix);
  const long long predicted = (long long)m_rankRevealing->predictedFactorNonzeros();
  if (m_maxRankRevealingFill > 0 && predicted > m_maxRankRevealingFill) {
    a.milliseconds = elapsed();
    a.factorNonzeros = predicted;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "not attempted: the QR analysis predicts %lld scalars in R, past the "
                  "rank-revealing fill guard of %lld (see setMaxRankRevealingFill)",
                  predicted, m_maxRankRevealingFill);
    a.note = buf;
    return a;
  }
  m_rankRevealing->factorize(matrix);
  if (m_rankRevealing->info() != Success) {
    a.milliseconds = elapsed();
    a.note = "rank-revealing QR failed to factorize: " + m_rankRevealing->lastErrorMessage();
    return a;
  }
  a.factored = true;
  a.rank = (long long)m_rankRevealing->rank();
  a.factorNonzeros = (long long)m_rankRevealing->nnzR();
  const DenseVector probe = probeFor(matrix);
  const DenseVector x = m_rankRevealing->solve(probe);
  a.milliseconds = elapsed();

  const DenseVector r = matrix * x - probe;
  const RealScalar rnorm = r.norm();
  const RealScalar bnorm = probe.norm();
  a.probeResidual = double(bnorm > RealScalar(0) ? rnorm / bnorm : rnorm);
  a.backwardError = double(left_right_lu::componentwiseBackwardError(matrix, probe, x));

  // Least-squares optimality: for the true minimiser of ||Ax - b||, the residual
  // is orthogonal to the range of A, so ||A^T r|| / (||A|| ||r||) is ~eps.
  const DenseVector atr = matrix.adjoint() * r;
  const RealScalar anorm = left_right_lu::oneNorm(matrix);
  a.leastSquaresOptimality =
      double((rnorm > RealScalar(0) && anorm > RealScalar(0)) ? atr.norm() / (anorm * rnorm)
                                                             : RealScalar(0));
  a.accepted = acceptableLeastSquares(a, x.allFinite());
  char buf[300];
  if (!a.accepted) {
    std::snprintf(buf, sizeof(buf),
                  "rejected: rank=%lld, relative residual=%.2e, optimality=%.2e", a.rank,
                  a.probeResidual, a.leastSquaresOptimality);
  } else {
    // What the rank rests on, in the terms MultifrontalQR reports it.
    const auto& sigma = m_rankRevealing->smallestSingularValues();
    std::snprintf(buf, sizeof(buf), "%s engine, rank %s%s, sigma_min(R11) %s %.2e, dropped %.2e",
                  m_rankRevealing->engineUsed() == multifrontal_qr::Engine::Scalar ? "scalar"
                                                                                   : "multifrontal",
                  m_rankRevealing->rankIsVerified() ? "verified" : "UNVERIFIED",
                  m_rankRevealing->repairIterations() > 0 ? " after repair" : "",
                  m_rankRevealing->singularValuesAreBound() ? ">=" : "~",
                  sigma.size() ? double(sigma[0]) : 0.0, double(m_rankRevealing->droppedNorm()));
  }
  a.note = buf;
  return a;
}

template <typename MatrixType>
bool RobustLU<MatrixType>::rankRevealingAllowed(const MatrixType& matrix, const char* purpose) {
  using namespace robust_lu;
  if (int(m_maxStrategy) < int(Strategy::RankRevealing)) {
    Attempt a;
    a.strategy = Strategy::RankRevealing;
    a.note = std::string(purpose) + "not attempted: setMaxStrategy caps the ladder below this rung";
    m_attempts.push_back(a);
    return false;
  }
  if (m_maxRankRevealingRows > 0 && matrix.rows() > m_maxRankRevealingRows) {
    Attempt a;
    a.strategy = Strategy::RankRevealing;
    char buf[220];
    std::snprintf(buf, sizeof(buf),
                  "not attempted: %lld rows exceeds the rank-revealing size cap of %lld "
                  "(see setMaxRankRevealingSize)",
                  (long long)matrix.rows(), (long long)m_maxRankRevealingRows);
    a.note = std::string(purpose) + buf;
    m_attempts.push_back(a);
    return false;
  }
  return true;
}

template <typename MatrixType>
bool RobustLU<MatrixType>::tryRankRevealing(const MatrixType& matrix) {
  if (!rankRevealingAllowed(matrix, "")) return false;
  robust_lu::Attempt a = runRankRevealing(matrix);
  m_attempts.push_back(a);
  if (!a.accepted) return false;
  adoptRankRevealing(matrix, a);
  return true;
}

template <typename MatrixType>
void RobustLU<MatrixType>::checkRank(const MatrixType& matrix) {
  using namespace robust_lu;
  const char* purpose = "rank check: ";
  if (!rankRevealingAllowed(matrix, purpose)) return;
  Attempt a = runRankRevealing(matrix);
  a.note = purpose + a.note;
  if (a.accepted && a.rank >= (long long)matrix.cols()) {
    // Full rank, verified: the LU answer is what it claims to be. Keep it -- its
    // solves are cheaper -- and release the QR.
    a.note += "; full rank, the LU answer stands";
    m_attempts.push_back(a);
    m_rank = Index(a.rank);
    m_rankRevealing.reset();
    return;
  }
  m_attempts.push_back(a);
  if (!a.accepted) {
    // Declined (fill guard) or unverified: the LU answer stands, unconfirmed, and
    // report() shows why.
    m_rankRevealing.reset();
    return;
  }
  adoptRankRevealing(matrix, a);
}

template <typename MatrixType>
void RobustLU<MatrixType>::adoptRankRevealing(const MatrixType& matrix, const robust_lu::Attempt& a) {
  using namespace robust_lu;
  m_useRankRevealing = true;
  m_usePivoting = false;
  m_strategy = Strategy::RankRevealing;
  m_rank = Index(a.rank);
  m_backwardError = RealScalar(a.backwardError);
  m_conditionEstimate = NumTraits<RealScalar>::quiet_NaN();

  if (m_rank < Index(matrix.cols())) {
    // A verified answer, but to a DIFFERENT question than the caller asked: it
    // minimises ||Ax - b|| rather than solving A x = b. info() stays Success
    // because the answer is trustworthy; the outcome and the message are what
    // say it is a least-squares answer, and isLeastSquares() is the
    // programmatic check.
    m_outcome = Outcome::RankDeficient;
    m_info = Success;
    const bool basic = !m_rankRevealing->lastSolveMessage().empty();
    char buf[400];
    std::snprintf(buf, sizeof(buf),
                  "RobustLU: no LU factorization exists (numerical rank %lld of %lld). The "
                  "answer is a verified %s least-squares solution%s. See rank() and "
                  "isLeastSquares().",
                  (long long)m_rank, (long long)matrix.cols(), basic ? "BASIC" : "minimum-norm",
                  basic ? " -- free variables set to zero, because the null space was too large "
                          "to form; it may differ from the minimum-norm one by a null-space vector"
                        : "");
    m_lastError = buf;
  } else {
    m_outcome = Outcome::Solved;
    m_info = Success;
  }
}

template <typename MatrixType>
void RobustLU<MatrixType>::compute(const MatrixType& matrix) {
  using namespace robust_lu;
  eigen_assert(matrix.rows() == matrix.cols() && "RobustLU requires a square matrix");
  m_size = StorageIndex(matrix.rows());
  m_attempts.clear();
  m_lastError.clear();
  m_usePivoting = false;
  m_useRankRevealing = false;
  m_useSymmetric = false;
  m_matrixIsSymmetric = false;
  m_rank = -1;
  m_denseRowCount = -1;
  m_denseRowPenalty = NumTraits<double>::quiet_NaN();
  m_info = NumericalIssue;
  m_outcome = Outcome::Exhausted;
  m_isInitialized = true;

  const int ceiling = int(m_maxStrategy);

  // ---- the symmetric fast path ------------------------------------------
  // Not an escalation: a cheaper answer to the same question, taken when the
  // matrix admits it. Rejection here costs one LDL^T -- roughly half an LU -- and
  // the ladder proceeds exactly as it would have.
  m_matrixIsSymmetric = m_size > 0 && symmetricEnough(matrix);
  bool directAnalyzed = false;
  if (m_matrixIsSymmetric) {
    Attempt sym = runSymmetric(matrix, directAnalyzed);
    m_attempts.push_back(sym);
    if (sym.accepted) {
      m_useSymmetric = true;
      m_strategy = Strategy::SymmetricLDLT;
      m_outcome = Outcome::Solved;
      m_info = Success;
      m_backwardError = RealScalar(sym.backwardError);
      m_conditionEstimate = RealScalar(sym.conditionEstimate);
      return;
    }
    m_symmetric.reset();  // rejected: do not leave a solve pointing at it
  }

  // ---- rung 0: the default strategy ------------------------------------
  Attempt first = runDirect(matrix, Strategy::Default, directAnalyzed);
  m_attempts.push_back(first);
  if (first.factored) m_denseRowCount = Index(first.denseRows);

  // Structural singularity is checked BEFORE the acceptance test, not only when
  // a rung is rejected. A singular matrix can still produce a small backward
  // error on a consistent right-hand side -- static pivoting bumps the zero
  // pivot, the probe happens to lie in the range of A, and the answer looks
  // fine. It is not: the factors are of a perturbed matrix, and a different b
  // will expose that. Saying so is the whole point of the class.
  if (first.factored && !m_direct->matchingIsPerfect()) {
    m_strategy = Strategy::Default;
    m_backwardError = RealScalar(first.backwardError);
    m_conditionEstimate = RealScalar(first.conditionEstimate);
    // No zero-free diagonal means no LU exists, so every LU rung is waste. This
    // is exactly the diagnosis the rank-revealing rung is for, and the only one
    // that reaches it without an LU failure first.
    if (tryRankRevealing(matrix)) return;
    m_outcome = Outcome::StructurallySingular;
    m_info = NumericalIssue;
    m_lastError =
        "RobustLU: the matrix is structurally singular (no zero-free diagonal exists), so no LU "
        "strategy can succeed -- the factors are of a perturbed matrix and another right-hand "
        "side will expose it. The rank-revealing rung did not produce a verified answer either "
        "(see report()).";
    return;
  }

  if (first.accepted) {
    concludeStable(matrix, first, true, Strategy::ExtendedResidual);
    return;
  }

  // ---- the diagnosis -----------------------------------------------------
  if (!first.factored && first.note.find("predicted") != std::string::npos) {
    m_outcome = Outcome::Infeasible;
    m_lastError = first.note;
    return;
  }

  // The first rung was rejected, so escalation is coming. That makes the
  // dense-row penalty actionable -- and worth its symbolic analysis, which is
  // trivial next to the refactorization about to happen.
  if (first.factored && m_denseRowCount > 0)
    m_denseRowPenalty = m_direct->denseRowFillPenalty(matrix);

  // ---- rung: MC64 --------------------------------------------------------
  // The measured workhorse: 4 of the 5 rescuable corpus failures. A large
  // backward error after static pivoting means the diagonal the ordering
  // produced was unusable, and MC64 is the one tool here that maximises it
  // globally rather than greedily.
  if (ceiling >= int(Strategy::MC64)) {
    Attempt mc = runDirect(matrix, Strategy::MC64);
    m_attempts.push_back(mc);
    if (mc.accepted) {
      concludeStable(matrix, mc, true, Strategy::MC64Extended);
      return;
    }
  }

  // ---- rung: true partial pivoting --------------------------------------
  // LeftRightLU confines pivoting to a diagonal block by construction, so a
  // failure that survives MC64 needs a factorization that can take a pivot from
  // anywhere. PointBlockLU is that factorization and it never perturbs a pivot.
  if (ceiling >= int(Strategy::PartialPivoting)) {
    Attempt pp = runPivoting(matrix);
    m_attempts.push_back(pp);
    if (pp.accepted) {
      m_usePivoting = true;
      concludeStable(matrix, pp, false, Strategy::PartialPivoting);
      return;
    }
  }

  // ---- terminal rung: rank-revealing QR ---------------------------------
  // Every LU strategy has now failed on a matrix that HAS a zero-free diagonal,
  // which means the obstacle is numerical rank rather than structure. Measured
  // on this project's corpus, this is what rescues Bai/rw5151, where no LU
  // configuration reaches a usable answer at all.
  if (tryRankRevealing(matrix)) return;

  // ---- exhausted ---------------------------------------------------------
  // Re-establish the best factors available so solve() still returns the least
  // bad answer rather than nothing -- flagged, as always.
  m_useRankRevealing = false;
  runDirect(matrix, Strategy::Default);
  m_strategy = Strategy::Default;
  m_outcome = Outcome::Exhausted;
  m_info = NumericalIssue;
  m_lastError = "RobustLU: no strategy reached an acceptable backward error. See report().";
}

template <typename MatrixType>
template <typename Rhs, typename Dest>
void RobustLU<MatrixType>::_solve_impl(const MatrixBase<Rhs>& b, MatrixBase<Dest>& x) const {
  if (m_useSymmetric)
    x = m_symmetric->solve(b.derived());
  else if (m_useRankRevealing)
    x = m_rankRevealing->solve(b.derived());
  else if (m_usePivoting)
    x = m_pivoting->solve(b.derived());
  else
    x = m_direct->solve(b.derived());
}

template <typename MatrixType>
Index RobustLU<MatrixType>::nnzL() const {
  if (m_useSymmetric) return m_symmetric->nnzL();
  if (m_useRankRevealing) return m_rankRevealing->nnzR();
  return m_usePivoting ? m_pivoting->nnzL() : m_direct->nnzL();
}
template <typename MatrixType>
Index RobustLU<MatrixType>::nnzU() const {
  // The symmetric rung stores no U at all -- L^H is read in its place, which is
  // the whole of what it saves -- so 0 here is the fact, not a missing value.
  if (m_useSymmetric) return 0;
  if (m_useRankRevealing) return m_rankRevealing->nnzR();
  return m_usePivoting ? m_pivoting->nnzU() : m_direct->nnzU();
}

template <typename MatrixType>
std::string RobustLU<MatrixType>::report() const {
  std::string out = "RobustLU: ";
  out += robust_lu::outcomeName(m_outcome);
  if (m_outcome == robust_lu::Outcome::Solved) {
    out += " by ";
    out += robust_lu::strategyName(m_strategy);
  }
  out += "\n";
  char buf[512];
  for (std::size_t k = 0; k < m_attempts.size(); ++k) {
    const robust_lu::Attempt& a = m_attempts[k];
    if (a.strategy == robust_lu::Strategy::RankRevealing)
      std::snprintf(buf, sizeof(buf),
                    "  %zu. %-38s %-8s rank=%lld resid=%.2e optimality=%.2e %.1f ms", k + 1,
                    robust_lu::strategyName(a.strategy),
                    a.accepted ? "ACCEPT" : (a.factored ? "reject" : "declined"), a.rank,
                    a.probeResidual, a.leastSquaresOptimality, a.milliseconds);
    else
      std::snprintf(buf, sizeof(buf),
                    "  %zu. %-38s %-8s omega=%.2e kappa=%.2e growth=%.2e pivots=%lld %.1f ms",
                    k + 1, robust_lu::strategyName(a.strategy),
                    a.accepted ? "ACCEPT" : (a.factored ? "reject" : "declined"), a.backwardError,
                    a.conditionEstimate, a.growthFactor, a.replacedPivots, a.milliseconds);
    out += buf;
    if (!a.note.empty()) {
      out += "\n       ";
      out += a.note;
    }
    out += "\n";
  }
  // Only worth saying when it is both true and actionable: a penalty of 1.00 is
  // AMD having already dealt with the dense rows, which is the common case.
  if ((numext::isfinite)(m_denseRowPenalty) && m_denseRowPenalty > 1.2) {
    std::snprintf(buf, sizeof(buf),
                  "  note: %lld dense rows are costing %.2fx the fill a bordered factorization "
                  "would need. A different ordering (METIS, COLAMD) usually recovers most of "
                  "that and costs nothing to try.\n",
                  (long long)m_denseRowCount, m_denseRowPenalty);
    out += buf;
  }
  if (!m_lastError.empty()) {
    out += "  ";
    out += m_lastError;
    out += "\n";
  }
  return out;
}

}  // namespace Eigen

#endif  // ROBUST_LU_H
