# Third-party notices

DirectLUSolvers is licensed under the **Mozilla Public License 2.0** (`LICENSE`).

This file records the external work these solvers build on. The distinction it
draws throughout is between:

- **Algorithmic lineage** — published algorithms and designs, reimplemented from
  their descriptions. Algorithms are not copyrightable; this section is
  attribution and scholarship, not a licensing obligation.
- **Code derivation** — where source was translated or copied. That *is* a
  licensing matter.

**`src/HeaderOnlyMetis/` contains translated third-party code**, under its
authors' licenses, one of them the LGPL; see
[Translated code](#translated-code-srcheaderonlymetis). The rest of `src/` is
original code written for this project, under MPL-2.0.

---

## Translated code: `src/HeaderOnlyMetis/`

These headers are a translation of parts of
[METIS](https://github.com/KarypisLab/METIS) and
[GKlib](https://github.com/KarypisLab/GKlib) from C into C++ templates, so that
`Eigen::HeaderOnlyMetisOrdering` produces METIS's ordering with nothing to link.
Each translated file names its license and copyright holders at the top.

| File | Translated from | License |
|---|---|---|
| `Coarsen.h`, `Compress.h`, `Ctrl.h`, `Graph.h`, `InitialSeparator.h`, `NestedDissection.h`, `NestedDissectionParallel.h`, `SeparatorRefinement.h` | METIS (`libmetis/`); the parallel driver restructures the translated serial one | Apache-2.0 |
| `MinimumDegree.h` | METIS `mmd.c`, developed from SPARSPAK (Chu, George, Liu, Ng; C transformation by Chunguang Sun) | Apache-2.0 |
| `PQueue.h` | GKlib `gk_mkpqueue.h` | Apache-2.0 |
| `Random.h` | GKlib `random.c`: the MT19937-64 generator of Matsumoto and Nishimura, and GKlib's wrappers | BSD-3-Clause and Apache-2.0 |
| `Sorting.h`, `gkQsort()` | GKlib `gk_mksort.h`, adopted from the GNU C Library (Douglas C. Schmidt) | **LGPL-2.1-or-later** |
| `Sorting.h`, the rest | METIS `bucketsort.c`, GKlib wrappers | Apache-2.0 |

`Executor.h`, `Workspace.h` and `src/HeaderOnlyMetis.h` are original code
(MPL-2.0).

- METIS: Copyright 1995-2013, Regents of the University of Minnesota
- GKlib: Copyright 1995-2018, Regents of the University of Minnesota
- MT19937-64: Copyright (C) 2004, Makoto Matsumoto and Takuji Nishimura
- GNU C Library: Copyright (C) 1991, 1992, 1996, 1997, 1999 Free Software Foundation, Inc.

The license texts are in `LICENSES/`: `Apache-2.0.txt`, `BSD-3-Clause-MT.txt`
and `LGPL-2.1.txt`.

**Who this affects.** Only `src/HeaderOnlyMetis.h` includes these files, and no
other header of this project includes it. A program that does not include it
contains none of this code. A program that does compiles all of it in, the
LGPL sort among it, and takes on those licenses' conditions.

---

## Dependencies

| Project | License | Relationship |
|---|---|---|
| [Eigen](https://eigen.tuxfamily.org) | MPL-2.0 | Required. Used through its public API only (`SparseSolverBase`, `SparseCore`, `OrderingMethods`, dense kernels). No Eigen internals are copied or vendored; in particular no code is taken from `Eigen::SparseLU`, which these solvers are compared against but do not reuse. Same license as this project. |
| [METIS](https://github.com/KarypisLab/METIS) + GKlib | Apache-2.0 | **Optional.** Used only via `SupernodalLUMetis.h` / `SupernodalLUAutoOrdering.h`, through Eigen's own `MetisSupport` wrapper. Linked, never vendored. |
| [Intel oneMKL](https://www.intel.com/oneMKL) (PARDISO) | Intel proprietary | **Optional, test-only.** `compare_testdata.cpp` benchmarks against MKL PARDISO when `DLU_WITH_PARDISO=ON`. Not required to build or use the solvers. |
| [oneTBB](https://github.com/uxlfoundation/oneTBB) | Apache-2.0 | **Optional.** `SupernodalLUExecutorTBB.h` forwards `parallelFor` to `oneapi::tbb::parallel_for`. Linked, never vendored. |
| OpenMP runtime | per toolchain (LLVM: Apache-2.0 WITH LLVM-exception) | **Optional.** `SupernodalLUExecutorOpenMP.h` uses `#pragma omp` and `<omp.h>`. |
| [SuiteSparse Matrix Collection](https://sparse.tamu.edu) | CC BY 4.0 (`test/matrices/CC-BY_4.0_License.txt`) | **Test data, distributed here.** The 38 matrices named by `test/matrices/suitesparse.manifest` are checked in under `test/matrices/suitesparse/`, repackaged to hold only the `.mtx` file of each; attribution, citation and the changes made are in `test/matrices/suitesparse/README.md`. Used by the tests only, never by the solvers. |

## Algorithmic lineage

These are designs and published algorithms that shaped the implementation. Each
was reimplemented from its description; no source was consulted line-by-line.

**PaStiX** — <https://gitlab.inria.fr/solverstack/pastix>, license **CeCILL v2**.
The overall design of `SupernodalLU` follows PaStiX's approach, as documented in
`pastix_algorithms.md` at the repository root: a fully precomputed static
symbolic block structure, static pivoting with iterative refinement in place of
partial pivoting, BLAS-3 supernodal kernels, elimination-tree level scheduling,
contiguous per-supernode factor storage (PaStiX calls these `coeftab`/`ucoeftab`),
and capping supernode width (`MAX_BLOCKSIZE`).

> **CeCILL v2 is a copyleft license and is not compatible with redistributing
> derived work under MPL-2.0.** This is why the project holds itself to
> reimplementation from published descriptions rather than translation of PaStiX
> source.

**PARDISO** — the design of `LeftRightLU`, as documented in
`pardiso_algorithms.md`: left-right-looking numeric factorization driven by a
barrier-free dynamic scheduler, in-block complete pivoting (`DGETC2`-style),
refinement gated on whether a pivot was perturbed (`IPARM(8)`), and the
log-determinant (`IPARM(33)`). Reimplemented from the published papers in
`PardisoPapers/`; no PARDISO source was available or consulted.

**MC64 / maximum-product matching** — `src/SupernodalLUMC64.h` implements the
maximum-product assignment of I. S. Duff and J. Koster, *"On algorithms for
permuting large entries to the diagonal of a sparse matrix"* (SIAM J. Matrix
Anal. Appl., 2001), including the dual variables that yield the row/column
scaling. Written from the published formulation. **HSL's own MC64
implementation is proprietary and was not obtained, consulted, or copied.** The
implementation here is validated independently against a brute-force optimal
assignment (`test/test_mc64.cpp`).

**Other standard algorithms**, implemented from the general literature: Ruiz
row/column equilibration; Liu's elimination-tree and symbolic-factorization
algorithms; supernode amalgamation; Chase–Lev-style work-stealing deques;
BiCGStab; and the shortest-augmenting-path / Hungarian family of linear
assignment methods.
