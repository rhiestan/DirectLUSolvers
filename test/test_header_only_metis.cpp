// Oracle test harness for the header-only METIS nested-dissection port.
//
// checkGraph() below runs the reference METIS_NodeND(options=NULL) and the
// port's nodeND() on the SAME xadj/adjncy and checks two things:
//
//   * with METIS's sort installed in the port (testing/MetisSortHook.h),
//     perm/iperm are element-wise identical to the reference. This is the gate
//     on the translation: everything but the order among equal sort keys.
//   * with the port's own sort, which is what ships, the result is a
//     reproducible pair of mutually inverse permutations whose fill is close to
//     the reference's.
//
// It also checks the reference itself (determinism across repeated calls,
// permutation validity), since a broken or nondeterministic reference would
// make the comparison meaningless.
//
// Build + run via CTest (from the DirectLUSolvers directory), requires METIS:
//   cmake -S . -B build -G Ninja -DDLU_WITH_METIS=ON && cmake --build build
//   ctest --test-dir build -R test_header_only_metis --output-on-failure

#include <Eigen/SparseCore>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "testing/Check.h"
#include "testing/MatrixMarket.h"
#include "testing/MetisGraph.h"
#include "testing/TestData.h"
#include "testing/TestMatrices.h"

#ifdef HAVE_METIS
#include <metis.h>

#include "HeaderOnlyMetis/NestedDissection.h"
#include "testing/MetisSortHook.h"
#endif

using Eigen::SparseMatrix;
using lu_testing::checkTrue;
using lu_testing::fail;
using lu_testing::note;

namespace {

#ifdef HAVE_METIS

// Entries below the diagonal of the Cholesky factor of the permuted graph, from
// the elimination tree: row i of L holds the vertices on the tree paths from
// the neighbours of i up to i.
long long choleskyFill(const std::vector<idx_t>& xadj, const std::vector<idx_t>& adjncy,
                       const std::vector<idx_t>& perm, const std::vector<idx_t>& iperm) {
  const std::size_t n = perm.size();
  std::vector<idx_t> parent(n, -1), mark(n, -1);
  long long nnz = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t v = static_cast<std::size_t>(perm[i]);
    const idx_t row = static_cast<idx_t>(i);
    mark[i] = row;
    for (idx_t p = xadj[v]; p < xadj[v + 1]; ++p) {
      idx_t j = iperm[static_cast<std::size_t>(adjncy[static_cast<std::size_t>(p)])];
      if (j >= row) continue;
      while (mark[static_cast<std::size_t>(j)] != row) {
        mark[static_cast<std::size_t>(j)] = row;
        ++nnz;
        if (parent[static_cast<std::size_t>(j)] == -1) parent[static_cast<std::size_t>(j)] = row;
        j = parent[static_cast<std::size_t>(j)];
      }
    }
  }
  return nnz;
}

double worstFillRatio = 0.0;
double bestFillRatio = 1e300;

// Runs METIS_NodeND(options=NULL, vwgt=NULL) and the port on (xadj, adjncy);
// see the top of this file for what is checked.
void checkGraph(const std::string& name, std::vector<idx_t>& xadj, std::vector<idx_t>& adjncy) {
  idx_t nvtxs = static_cast<idx_t>(xadj.size()) - 1;
  if (nvtxs <= 0) {
    note(name + ": nvtxs=0, skipping (nothing for METIS_NodeND to order)");
    return;
  }

  std::vector<idx_t> perm1(static_cast<std::size_t>(nvtxs)), iperm1(static_cast<std::size_t>(nvtxs));
  std::vector<idx_t> perm2(static_cast<std::size_t>(nvtxs)), iperm2(static_cast<std::size_t>(nvtxs));

  const int rc1 = METIS_NodeND(&nvtxs, xadj.data(), adjncy.data(), nullptr, nullptr, perm1.data(), iperm1.data());
  const int rc2 = METIS_NodeND(&nvtxs, xadj.data(), adjncy.data(), nullptr, nullptr, perm2.data(), iperm2.data());

  if (!checkTrue(rc1 == METIS_OK && rc2 == METIS_OK, name + ": METIS_NodeND returns METIS_OK")) return;

  // perm/iperm must each be a permutation of [0, nvtxs): every value in
  // [0, nvtxs) appears exactly once. Checked independently of the
  // determinism comparison below, since two calls could agree with each
  // other while both being wrong in the same way.
  auto isPermutation = [&](const std::vector<idx_t>& p) {
    std::vector<char> seen(static_cast<std::size_t>(nvtxs), 0);
    for (idx_t v : p) {
      if (v < 0 || v >= nvtxs || seen[static_cast<std::size_t>(v)]) return false;
      seen[static_cast<std::size_t>(v)] = 1;
    }
    return true;
  };
  checkTrue(isPermutation(perm1), name + ": perm is a valid permutation");
  checkTrue(isPermutation(iperm1), name + ": iperm is a valid permutation");

  checkTrue(perm1 == perm2, name + ": perm deterministic across repeated calls");
  checkTrue(iperm1 == iperm2, name + ": iperm deterministic across repeated calls");

  std::vector<idx_t> permPort(static_cast<std::size_t>(nvtxs)), ipermPort(static_cast<std::size_t>(nvtxs));
  {
    const lu_testing::ScopedMetisSort metisSort;
    header_only_metis::nodeND<idx_t, real_t>(nvtxs, xadj.data(), adjncy.data(), nullptr, permPort.data(),
                                             ipermPort.data());
  }
  checkTrue(permPort == perm1, name + ": port perm identical to reference (METIS's sort)");
  checkTrue(ipermPort == iperm1, name + ": port iperm identical to reference (METIS's sort)");

  // The shipped path.
  header_only_metis::nodeND<idx_t, real_t>(nvtxs, xadj.data(), adjncy.data(), nullptr, permPort.data(),
                                           ipermPort.data());
  if (!checkTrue(isPermutation(permPort) && isPermutation(ipermPort), name + ": port returns permutations")) return;
  bool inverse = true;
  for (idx_t i = 0; i < nvtxs; ++i)
    inverse = inverse && permPort[static_cast<std::size_t>(ipermPort[static_cast<std::size_t>(i)])] == i;
  checkTrue(inverse, name + ": port perm and iperm are inverses");
  std::vector<idx_t> permAgain(static_cast<std::size_t>(nvtxs)), ipermAgain(static_cast<std::size_t>(nvtxs));
  header_only_metis::nodeND<idx_t, real_t>(nvtxs, xadj.data(), adjncy.data(), nullptr, permAgain.data(),
                                           ipermAgain.data());
  checkTrue(permAgain == permPort && ipermAgain == ipermPort, name + ": port reproducible");

  // Diagonal included, so that graphs without fill have a defined ratio.
  const long long refFill = choleskyFill(xadj, adjncy, perm1, iperm1) + nvtxs;
  const long long portFill = choleskyFill(xadj, adjncy, permPort, ipermPort) + nvtxs;
  const double ratio = static_cast<double>(portFill) / static_cast<double>(refFill);
  worstFillRatio = std::max(worstFillRatio, ratio);
  bestFillRatio = std::min(bestFillRatio, ratio);
  if (!checkTrue(ratio <= 1.15, name + ": fill within 15% of the reference"))
    note("  fill " + std::to_string(portFill) + " against " + std::to_string(refFill));
}

void checkMatrix(const std::string& name, const SparseMatrix<double>& A) {
  if (A.rows() != A.cols()) {
    fail(name + ": not square, skipping");
    return;
  }
  lu_testing::SymmetrizedGraph<idx_t> g = lu_testing::buildSymmetrizedGraph<idx_t>(A);
  checkGraph(name, g.xadj, g.adjncy);
}

// Hand-built edge cases, straight in xadj/adjncy form (no matrix needed).
void checkHandBuiltGraphs() {
  // n=1, isolated vertex.
  {
    std::vector<idx_t> xadj = {0, 0};
    std::vector<idx_t> adjncy;
    checkGraph("edge: single isolated vertex", xadj, adjncy);
  }
  // Fully disconnected: 40 isolated vertices, no edges at all.
  {
    std::vector<idx_t> xadj(41, 0);
    std::vector<idx_t> adjncy;
    checkGraph("edge: fully disconnected (n=40)", xadj, adjncy);
  }
  // Path graph (chain): trivial separator, exercises the MMD fallback and the
  // multilevel path once long enough.
  {
    const idx_t n = 200;
    std::vector<idx_t> xadj(static_cast<std::size_t>(n) + 1, 0);
    std::vector<idx_t> adjncy;
    adjncy.reserve(static_cast<std::size_t>(2 * (n - 1)));
    for (idx_t i = 0; i < n; ++i) {
      xadj[static_cast<std::size_t>(i)] = static_cast<idx_t>(adjncy.size());
      if (i > 0) adjncy.push_back(i - 1);
      if (i + 1 < n) adjncy.push_back(i + 1);
    }
    xadj[static_cast<std::size_t>(n)] = static_cast<idx_t>(adjncy.size());
    checkGraph("edge: path graph (n=200)", xadj, adjncy);
  }
  // Star graph: one hub connected to every other vertex -- a degenerate
  // separator (the hub alone separates everything).
  {
    const idx_t n = 200;
    std::vector<idx_t> xadj(static_cast<std::size_t>(n) + 1, 0);
    std::vector<idx_t> adjncy;
    adjncy.reserve(static_cast<std::size_t>(2 * (n - 1)));
    for (idx_t i = 0; i < n; ++i) {
      xadj[static_cast<std::size_t>(i)] = static_cast<idx_t>(adjncy.size());
      if (i == 0) {
        for (idx_t k = 1; k < n; ++k) adjncy.push_back(k);
      } else {
        adjncy.push_back(0);
      }
    }
    xadj[static_cast<std::size_t>(n)] = static_cast<idx_t>(adjncy.size());
    checkGraph("edge: star graph (n=200)", xadj, adjncy);
  }
  // Complete graph: worst case for fill, no good separator at all.
  {
    const idx_t n = 60;
    std::vector<idx_t> xadj(static_cast<std::size_t>(n) + 1, 0);
    std::vector<idx_t> adjncy;
    adjncy.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(n - 1));
    for (idx_t i = 0; i < n; ++i) {
      xadj[static_cast<std::size_t>(i)] = static_cast<idx_t>(adjncy.size());
      for (idx_t k = 0; k < n; ++k)
        if (k != i) adjncy.push_back(k);
    }
    xadj[static_cast<std::size_t>(n)] = static_cast<idx_t>(adjncy.size());
    checkGraph("edge: complete graph K60", xadj, adjncy);
  }
  // One dense hub in a large graph. CompressGraph keys every vertex by the sum
  // of its neighbour indices, and the hub's sum passes 2^31: the reference's
  // idx_t wraps, and the port must wrap to the same bits (it accumulates in
  // the unsigned type for exactly this case) or its sort orders differently.
  {
    const idx_t n = 70000;
    std::vector<std::vector<idx_t>> adj(static_cast<std::size_t>(n));
    for (idx_t i = 1; i < n; ++i) {
      adj[0].push_back(i);
      adj[static_cast<std::size_t>(i)].push_back(0);
      if (i + 1 < n && i % 3 != 0) {
        adj[static_cast<std::size_t>(i)].push_back(i + 1);
        adj[static_cast<std::size_t>(i) + 1].push_back(i);
      }
    }
    std::vector<idx_t> xadj(static_cast<std::size_t>(n) + 1, 0);
    std::vector<idx_t> adjncy;
    for (idx_t i = 0; i < n; ++i) {
      xadj[static_cast<std::size_t>(i)] = static_cast<idx_t>(adjncy.size());
      adjncy.insert(adjncy.end(), adj[static_cast<std::size_t>(i)].begin(), adj[static_cast<std::size_t>(i)].end());
    }
    xadj[static_cast<std::size_t>(n)] = static_cast<idx_t>(adjncy.size());
    checkGraph("edge: dense hub, compression key overflows int32 (n=70000)", xadj, adjncy);
  }
  // A connected component plus more isolated vertices than MMDSWITCH: the
  // first separator leaves an EDGELESS side too large to recurse into, which
  // is ordered by MMD on an empty adjacency (the null-pointer path).
  {
    const idx_t n = 400;
    std::vector<idx_t> xadj(static_cast<std::size_t>(n) + 1, 0);
    std::vector<idx_t> adjncy;
    for (idx_t i = 0; i < n; ++i) {
      xadj[static_cast<std::size_t>(i)] = static_cast<idx_t>(adjncy.size());
      if (i < 200) {  // a path on the first 200 vertices; the other 200 are isolated
        if (i > 0) adjncy.push_back(i - 1);
        if (i + 1 < 200) adjncy.push_back(i + 1);
      }
    }
    xadj[static_cast<std::size_t>(n)] = static_cast<idx_t>(adjncy.size());
    checkGraph("edge: path + 200 isolated vertices (edgeless MMD subgraph)", xadj, adjncy);
  }
}

// Synthetic grids sized to straddle both sides of every size threshold in
// ometis.c's recursion (MMDSWITCH=120; the 1000/2000 cutoff in
// MlevelNodeBisectionMultiple; the 5000 cutoff in MlevelNodeBisectionL2), so
// every branch of that size-based dispatch gets exercised at least once.
void checkSyntheticGrids() {
  const int sizes2d[][2] = {{10, 10},    // 100   < 120  (pure MMD)
                            {11, 11},    // 121   > 120
                            {30, 30},    // 900
                            {32, 32},    // 1024  > 1000
                            {45, 45},    // 2025  > 2000
                            {70, 70},    // 4900  < 5000
                            {71, 71},    // 5041  > 5000
                            {100, 100}};  // 10000
  for (const auto& s : sizes2d) {
    const std::string name = "laplacian2d " + std::to_string(s[0]) + "x" + std::to_string(s[1]);
    checkMatrix(name, lu_testing::laplacian2d(s[0], s[1]));
  }

  const int sizes3d[][3] = {{10, 10, 10}, {12, 12, 14}, {20, 20, 5}};
  for (const auto& s : sizes3d) {
    const std::string name =
        "laplacian3d " + std::to_string(s[0]) + "x" + std::to_string(s[1]) + "x" + std::to_string(s[2]);
    checkMatrix(name, lu_testing::laplacian3d(s[0], s[1], s[2]));
  }
}

void checkBenchmarkCorpus() {
  for (const lu_testing::BenchmarkMatrix& m : lu_testing::benchmarkMatrices()) {
    const std::string path = lu_testing::testdataPath(m.relative);
    try {
      SparseMatrix<double> A = lu_testing::loadMatrixMarket(path);
      checkMatrix(std::string("benchmark: ") + m.label, A);
    } catch (const std::exception& e) {
      fail(std::string("benchmark: ") + m.label + ": " + e.what());
    }
  }
}

void checkSuiteSparseCorpus() {
  std::vector<lu_testing::SuiteSparseMatrix> matrices = lu_testing::suitesparseMatrices();
  if (matrices.empty()) {
    note("SuiteSparse manifest not found or empty -- skipping");
    return;
  }
  int present = 0;
  for (const auto& m : matrices) present += m.available ? 1 : 0;
  note("SuiteSparse corpus: " + std::to_string(present) + " of " + std::to_string(matrices.size()) +
       " matrices unpacked (reconfigure with DLU_UNPACK_SUITESPARSE=ON for the rest)");
  for (const auto& m : matrices) {
    if (!m.available) continue;
    try {
      SparseMatrix<double> A = lu_testing::loadMatrixMarket(m.path);
      checkMatrix(std::string("suitesparse: ") + m.label(), A);
    } catch (const std::exception& e) {
      fail(std::string("suitesparse: ") + m.label() + ": " + e.what());
    }
  }
}

#endif  // HAVE_METIS

}  // namespace

int main() {
#ifdef HAVE_METIS
  checkHandBuiltGraphs();
  checkSyntheticGrids();
  checkBenchmarkCorpus();
  checkSuiteSparseCorpus();
  note("fill of the shipped ordering relative to METIS: " + std::to_string(bestFillRatio) + " to " +
       std::to_string(worstFillRatio));
#else
  note("built without DLU_WITH_METIS -- nothing to check, pass by default");
#endif
  return lu_testing::summarize("test_header_only_metis");
}
