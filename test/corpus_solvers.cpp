// Runs ONE solver on ONE matrix and prints one JSON result line. Driven by
// test/corpus_run.py, which isolates every (matrix, solver) pair in its own
// process so that a crash, hang or out-of-memory costs only that pair.
//
//   corpus_solvers list
//   corpus_solvers convert <in.mtx> <out.bin>
//   corpus_solvers run <in.bin> <solver> [--threads N] [--mem-gb G]
//
// Optional columns: HAVE_PARDISO, HAVE_UMFPACK, HAVE_KLU, HAVE_CHOLMOD.

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <Eigen/SparseQR>
#ifdef HAVE_PARDISO
#include <Eigen/PardisoSupport>
#endif
#ifdef HAVE_UMFPACK
#include <Eigen/UmfPackSupport>
#endif
#ifdef HAVE_KLU
#include <Eigen/KLUSupport>
#endif
#ifdef HAVE_CHOLMOD
#include <Eigen/CholmodSupport>
#endif

#include "HeaderOnlyMetis.h"
#include "LeftRightLU.h"
#include "MultifrontalQR.h"
#include "PointBlockLU.h"
#include "RobustLU.h"
#include "SupernodalLDLT.h"
#include "SupernodalLU.h"
#include "SupernodalLUExecutorTBB.h"
#include "testing/MatrixMarket.h"

#include <oneapi/tbb/global_control.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

#include <chrono>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <new>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using Eigen::Index;
using Exec = Eigen::supernodal_lu::TBBExecutor;

// --- binary matrix cache ---------------------------------------------------

struct BinHeader {
  char magic[4];
  std::int32_t isComplex;
  std::int64_t rows, cols, nnz;
};

template <typename Scalar>
void writeBinary(const Eigen::SparseMatrix<Scalar>& A, const std::string& path) {
  std::ofstream out(path, std::ios::binary);
  BinHeader h = {{'D', 'L', 'U', '1'}, Eigen::NumTraits<Scalar>::IsComplex, A.rows(), A.cols(), A.nonZeros()};
  out.write(reinterpret_cast<const char*>(&h), sizeof h);
  out.write(reinterpret_cast<const char*>(A.outerIndexPtr()), (A.cols() + 1) * sizeof(int));
  out.write(reinterpret_cast<const char*>(A.innerIndexPtr()), A.nonZeros() * sizeof(int));
  out.write(reinterpret_cast<const char*>(A.valuePtr()), A.nonZeros() * sizeof(Scalar));
  if (!out) throw std::runtime_error("cannot write " + path);
}

template <typename Scalar>
Eigen::SparseMatrix<Scalar> readBinary(std::ifstream& in, const BinHeader& h) {
  Eigen::SparseMatrix<Scalar> A(h.rows, h.cols);
  A.resizeNonZeros(h.nnz);
  in.read(reinterpret_cast<char*>(A.outerIndexPtr()), (h.cols + 1) * sizeof(int));
  in.read(reinterpret_cast<char*>(A.innerIndexPtr()), h.nnz * sizeof(int));
  in.read(reinterpret_cast<char*>(A.valuePtr()), h.nnz * sizeof(Scalar));
  if (!in) throw std::runtime_error("truncated binary matrix");
  return A;
}

// --- result ----------------------------------------------------------------

struct Result {
  std::string status = "ok";  // ok | failed | solve_failed | skipped | oom | exception
  std::string message;
  double analyzeMs = -1, factorMs = -1, solveMs = -1;
  double residual = -1, backward = -1, forward = -1;
  long long factorNnz = -1, rank = -1;
};

std::string jsonNumber(double v) {
  if (!std::isfinite(v)) return "\"nonfinite\"";
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.6g", v);
  return buf;
}

std::string jsonString(const std::string& s) {
  std::string out = "\"";
  for (char c : s.substr(0, 400)) {
    if (c == '"' || c == '\\') out += '\\';
    out += static_cast<unsigned char>(c) < 32 ? ' ' : c;
  }
  return out + "\"";
}

void print(const Result& r) {
  long long peakMb = -1;
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) peakMb = pmc.PeakPagefileUsage >> 20;
#endif
  std::printf(
      "RESULT {\"status\":%s,\"message\":%s,\"analyze_ms\":%s,\"factor_ms\":%s,\"solve_ms\":%s,"
      "\"residual\":%s,\"backward\":%s,\"forward\":%s,\"factor_nnz\":%lld,\"rank\":%lld,\"peak_mb\":%lld}\n",
      jsonString(r.status).c_str(), jsonString(r.message).c_str(), jsonNumber(r.analyzeMs).c_str(),
      jsonNumber(r.factorMs).c_str(), jsonNumber(r.solveMs).c_str(), jsonNumber(r.residual).c_str(),
      jsonNumber(r.backward).c_str(), jsonNumber(r.forward).c_str(), r.factorNnz, r.rank, peakMb);
  std::fflush(stdout);
}

void stage(const char* name) {
  std::printf("STAGE %s\n", name);
  std::fflush(stdout);
}

double since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// --- generic run -----------------------------------------------------------

template <typename S, typename = void>
struct HasMessage : std::false_type {};
template <typename S>
struct HasMessage<S, std::void_t<decltype(std::declval<const S&>().lastErrorMessage())>> : std::true_type {};

template <typename S>
std::string messageOf(const S& s) {
  if constexpr (HasMessage<S>::value) return s.lastErrorMessage();
  else return std::string();
}

// accuracy(): b = A*xTrue. residual = ||Ax-b||2/||b||2, backward = the normwise
// backward error ||r||inf / (||A||inf ||x||inf + ||b||inf), forward =
// ||x-xTrue||2/||xTrue||2 (not meaningful for a singular matrix).
template <typename Scalar>
struct Problem {
  typedef Eigen::SparseMatrix<Scalar> SpMat;
  typedef Eigen::Matrix<Scalar, Eigen::Dynamic, 1> Vec;
  const SpMat& A;
  Vec xTrue, b;

  explicit Problem(const SpMat& a) : A(a), xTrue(a.cols()) {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (Index i = 0; i < xTrue.size(); ++i) {
      if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
        const double re = dist(rng), im = dist(rng);
        xTrue[i] = Scalar(re, im);
      } else {
        xTrue[i] = dist(rng);
      }
    }
    b = A * xTrue;
  }

  void accuracy(const Vec& x, Result& out) const {
    const Vec r = b - A * x;
    Eigen::VectorXd rowSums = Eigen::VectorXd::Zero(A.rows());
    for (Index j = 0; j < A.outerSize(); ++j)
      for (typename SpMat::InnerIterator it(A, j); it; ++it) rowSums[it.row()] += std::abs(it.value());
    const double rInf = r.template lpNorm<Eigen::Infinity>();
    const double denom = rowSums.maxCoeff() * x.template lpNorm<Eigen::Infinity>() +
                         b.template lpNorm<Eigen::Infinity>();
    const double bNorm = b.stableNorm();
    out.residual = bNorm > 0 ? r.stableNorm() / bNorm : r.stableNorm();
    out.backward = denom > 0 ? rInf / denom : rInf;
    out.forward = (x - xTrue).stableNorm() / xTrue.stableNorm();
    if (!x.allFinite()) out.residual = out.backward = out.forward = std::numeric_limits<double>::infinity();
  }
};

// Factorizes (analysis timed apart from the numeric phase) and solves.
template <typename Solver, typename Scalar, typename Matrix>
void solveWith(Solver& solver, const Matrix& M, const Problem<Scalar>& p, Result& r) {
  stage("analyze");
  auto t0 = std::chrono::steady_clock::now();
  solver.analyzePattern(M);
  r.analyzeMs = since(t0);
  stage("factorize");
  t0 = std::chrono::steady_clock::now();
  solver.factorize(M);
  r.factorMs = since(t0);
  if (solver.info() != Eigen::Success) {
    r.status = "failed";
    r.message = messageOf(solver);
    return;
  }
  stage("solve");
  t0 = std::chrono::steady_clock::now();
  const typename Problem<Scalar>::Vec x = solver.solve(p.b);
  r.solveMs = since(t0);
  if (solver.info() != Eigen::Success) {
    r.status = "solve_failed";  // the solver itself rejects the answer
    r.message = messageOf(solver);
  }
  p.accuracy(x, r);
}

// --- solver table ----------------------------------------------------------

const char* const kSolvers[] = {
    "LeftRightLU", "LeftRightLU-METIS", "SupernodalLU", "SupernodalLDLT", "PointBlockLU", "MultifrontalQR",
    "RobustLU", "Eigen-SparseLU", "Eigen-SparseQR", "Eigen-SimplicialLDLT",
#ifdef HAVE_PARDISO
    "PARDISO-LU", "PARDISO-LDLT",
#endif
#ifdef HAVE_UMFPACK
    "UMFPACK",
#endif
#ifdef HAVE_KLU
    "KLU",
#endif
#ifdef HAVE_CHOLMOD
    "CHOLMOD",
#endif
};

template <typename Scalar>
bool isSelfAdjoint(const Eigen::SparseMatrix<Scalar>& A) {
  const Eigen::SparseMatrix<Scalar> D = A - Eigen::SparseMatrix<Scalar>(A.adjoint());
  for (Index j = 0; j < D.outerSize(); ++j)
    for (typename Eigen::SparseMatrix<Scalar>::InnerIterator it(D, j); it; ++it)
      if (it.value() != Scalar(0)) return false;
  return true;
}

template <typename Scalar>
void dispatch(const std::string& name, const Eigen::SparseMatrix<Scalar>& A, Result& r) {
  typedef Eigen::SparseMatrix<Scalar> SpMat;
  typedef Eigen::AMDOrdering<int> Amd;
  const Problem<Scalar> p(A);

  const bool symmetricOnly = name == "SupernodalLDLT" || name == "Eigen-SimplicialLDLT" ||
                             name == "PARDISO-LDLT" || name == "CHOLMOD";
  if (symmetricOnly && !isSelfAdjoint(A)) {
    r.status = "skipped";
    r.message = "not self-adjoint";
    return;
  }

  if (name == "LeftRightLU") {
    Eigen::LeftRightLU<SpMat, Amd, Exec> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.nnzL() + s.nnzU();
  } else if (name == "LeftRightLU-METIS") {
    Eigen::LeftRightLU<SpMat, Eigen::HeaderOnlyMetisOrdering<int>, Exec> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.nnzL() + s.nnzU();
  } else if (name == "SupernodalLU") {
    // SupernodalLU takes a symmetric pattern: add the missing mirrors as zeros.
    const SpMat mirror = SpMat(A.transpose()) * Scalar(0);
    SpMat Asym = A + mirror;
    Asym.makeCompressed();
    Eigen::SupernodalLU<SpMat, Amd, Exec> s;
    solveWith(s, Asym, p, r);
    r.factorNnz = s.nnzL() + s.nnzU();
  } else if (name == "SupernodalLDLT") {
    Eigen::SupernodalLDLT<SpMat, Eigen::Lower, Amd, Exec> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.nnzL();
  } else if (name == "PointBlockLU") {
    Eigen::PointBlockLU<SpMat> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.nnzL() + s.nnzU();
  } else if (name == "MultifrontalQR") {
    Eigen::MultifrontalQR<SpMat, Exec> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.nnzR();
    r.rank = s.rank();
  } else if (name == "RobustLU") {
    Eigen::RobustLU<SpMat> s;
    stage("compute");
    auto t0 = std::chrono::steady_clock::now();
    s.compute(A);
    r.factorMs = since(t0);
    if (s.info() != Eigen::Success) {
      r.status = "failed";
      r.message = s.lastErrorMessage();
      return;
    }
    stage("solve");
    t0 = std::chrono::steady_clock::now();
    const typename Problem<Scalar>::Vec x = s.solve(p.b);
    r.solveMs = since(t0);
    if (s.info() != Eigen::Success) {
      r.status = "solve_failed";
      r.message = s.lastErrorMessage();
    } else {
      r.message = "strategy " + std::to_string(static_cast<int>(s.strategy()));
    }
    r.rank = s.rank();
    p.accuracy(x, r);
  } else if (name == "Eigen-SparseLU") {
    Eigen::SparseLU<SpMat> s;
    solveWith(s, A, p, r);
    if (s.info() == Eigen::Success) r.factorNnz = s.nnzL() + s.nnzU();
  } else if (name == "Eigen-SparseQR") {
    Eigen::SparseQR<SpMat, Eigen::COLAMDOrdering<int>> s;
    solveWith(s, A, p, r);
    if (s.info() == Eigen::Success) r.rank = s.rank();
  } else if (name == "Eigen-SimplicialLDLT") {
    Eigen::SimplicialLDLT<SpMat> s;
    solveWith(s, A, p, r);
#ifdef HAVE_PARDISO
  } else if (name == "PARDISO-LU") {
    Eigen::PardisoLU<SpMat> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.pardisoParameterArray()[17];
  } else if (name == "PARDISO-LDLT") {
    Eigen::PardisoLDLT<SpMat, Eigen::Lower> s;
    solveWith(s, A, p, r);
    r.factorNnz = s.pardisoParameterArray()[17];
#endif
#ifdef HAVE_UMFPACK
  } else if (name == "UMFPACK") {
    Eigen::UmfPackLU<SpMat> s;
    solveWith(s, A, p, r);
#endif
#ifdef HAVE_KLU
  } else if (name == "KLU") {
    Eigen::KLU<SpMat> s;
    solveWith(s, A, p, r);
#endif
#ifdef HAVE_CHOLMOD
  } else if (name == "CHOLMOD") {
    Eigen::CholmodDecomposition<SpMat, Eigen::Lower> s;
    solveWith(s, A, p, r);
#endif
  } else {
    r.status = "exception";
    r.message = "unknown solver " + name;
  }
}

// One untimed solve of a small SPD system with the same solver, so that library
// loading and thread-pool start-up do not land in the timed phases.
template <typename Scalar>
void warmUp(const std::string& name) {
  const int n = 200;
  std::vector<Eigen::Triplet<Scalar>> t;
  for (int i = 0; i < n; ++i) {
    t.emplace_back(i, i, Scalar(4));
    if (i + 1 < n) {
      t.emplace_back(i, i + 1, Scalar(-1));
      t.emplace_back(i + 1, i, Scalar(-1));
    }
  }
  Eigen::SparseMatrix<Scalar> A(n, n);
  A.setFromTriplets(t.begin(), t.end());
  Result ignored;
  dispatch(name, A, ignored);
}

// Caps this process's committed memory, so a runaway factorization fails with an
// allocation error instead of exhausting the machine.
void limitMemory(double gigabytes) {
#ifdef _WIN32
  HANDLE job = CreateJobObjectW(nullptr, nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = {};
  info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
  info.ProcessMemoryLimit = static_cast<SIZE_T>(gigabytes * (1ull << 30));
  if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info) ||
      !AssignProcessToJobObject(job, GetCurrentProcess()))
    std::fprintf(stderr, "warning: memory limit not applied\n");
#else
  (void)gigabytes;
#endif
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);  // no crash dialogs
#endif
  const std::string cmd = argc > 1 ? argv[1] : "";
  if (cmd == "list") {
    for (const char* s : kSolvers) std::printf("%s\n", s);
    return 0;
  }
  if (argc < 4 || (cmd != "convert" && cmd != "run")) {
    std::fprintf(stderr, "usage: corpus_solvers list | convert in.mtx out.bin | run in.bin solver\n");
    return 2;
  }

  int threads = 16;
  double memGb = 64;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
    if (!std::strcmp(argv[i], "--mem-gb")) memGb = std::atof(argv[i + 1]);
  }
  limitMemory(memGb);
  oneapi::tbb::global_control cap(oneapi::tbb::global_control::max_allowed_parallelism,
                                  static_cast<std::size_t>(threads));

  Result r;
  try {
    if (cmd == "convert") {
      lu_testing::MatrixMarketHeader h;
      std::ifstream probe(argv[2]);
      std::string banner;
      std::getline(probe, banner);
      if (banner.find("complex") != std::string::npos)
        writeBinary(lu_testing::loadMatrixMarketAs<std::complex<double>>(argv[2], &h), argv[3]);
      else
        writeBinary(lu_testing::loadMatrixMarketAs<double>(argv[2], &h), argv[3]);
      return 0;
    }
    std::ifstream in(argv[2], std::ios::binary);
    BinHeader h;
    if (!in.read(reinterpret_cast<char*>(&h), sizeof h) || std::memcmp(h.magic, "DLU1", 4))
      throw std::runtime_error("not a binary matrix");
    if (h.isComplex) {
      const auto A = readBinary<std::complex<double>>(in, h);
      warmUp<std::complex<double>>(argv[3]);
      dispatch(argv[3], A, r);
    } else {
      const auto A = readBinary<double>(in, h);
      warmUp<double>(argv[3]);
      dispatch(argv[3], A, r);
    }
  } catch (const std::bad_alloc&) {
    r.status = "oom";
  } catch (const std::exception& e) {
    r.status = "exception";
    r.message = e.what();
  }
  if (cmd == "convert") {
    std::fprintf(stderr, "convert: %s %s\n", r.status.c_str(), r.message.c_str());
    return 1;
  }
  print(r);
  // Skip destructors: results are out, and tearing down a half-built or huge
  // factorization can only turn a reported outcome into a crash.
  std::_Exit(0);
}
