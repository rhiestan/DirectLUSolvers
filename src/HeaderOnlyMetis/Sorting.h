// SPDX-License-Identifier: Apache-2.0
// Copyright 1995-2013, Regents of the University of Minnesota
// Modified: translated from METIS (C) into C++ templates for DirectLUSolvers.
// See THIRD-PARTY-NOTICES.md and LICENSES/.
//
// The two sorts the nested-dissection path needs.
//
// Faithful port of libmetis/bucketsort.c's BucketSortKeysInc: a plain counting
// sort, used three times in coarsen.c to sort vertices by degree before
// matching. Deterministic, no RNG involved.
//
// The reference threads this through GKlib's workspace-stack allocator
// (WCOREPUSH/iwspacemalloc/WCOREPOP); this port uses a local std::vector
// instead, which only changes when the scratch memory is freed, not the
// arithmetic or iteration order, so it cannot affect the result.

#ifndef DIRECTLUSOLVERS_HEADER_ONLY_METIS_SORTING_H
#define DIRECTLUSOLVERS_HEADER_ONLY_METIS_SORTING_H

#include <algorithm>
#include <cstddef>
#include <vector>

namespace header_only_metis {

// A (key, val) pair, sorted by key; the layout of GKlib's ikv_t.
template <typename IndexT>
struct IndexKeyValue {
  IndexT key;
  IndexT val;
};

#ifdef HEADER_ONLY_METIS_SORT_HOOK
// Test instrumentation. METIS sorts with an unstable quicksort of its own, so
// its order among equal keys differs from the one used here. A parity test that
// links METIS installs METIS's sort in this pointer, which removes that one
// difference and leaves everything else comparable element by element.
template <typename IndexT>
struct IkvSortHook {
  typedef void (*Function)(std::size_t, IndexKeyValue<IndexT>*);
  static Function& get() {
    static Function function = nullptr;
    return function;
  }
};
#endif

// Sorts by increasing key. Pairs with equal keys keep their input order, so the
// result, and with it the ordering, is the same with every standard library.
// (METIS's ikvsorti orders equal keys differently.)
template <typename IndexT>
void ikvSortInc(std::size_t n, IndexKeyValue<IndexT>* base) {
#ifdef HEADER_ONLY_METIS_SORT_HOOK
  if (IkvSortHook<IndexT>::get() != nullptr) {
    IkvSortHook<IndexT>::get()(n, base);
    return;
  }
#endif
  std::stable_sort(base, base + n, [](const IndexKeyValue<IndexT>& a, const IndexKeyValue<IndexT>& b) {
    return a.key < b.key;
  });
}

// This function uses simple counting sort to return a permutation array
// corresponding to the sorted order. The keys are assumed to start from 0 and
// be positive. This sorting is used during matching.
template <typename IndexT>
void bucketSortKeysInc(IndexT n, IndexT max, const IndexT* keys, const IndexT* tperm, IndexT* perm) {
  std::vector<IndexT> counts(static_cast<std::size_t>(max) + 2, IndexT(0));

  for (IndexT i = 0; i < n; i++) counts[static_cast<std::size_t>(keys[i])]++;

  // MAKECSR(i, max+1, counts) (GKlib/include/gk_macros.h)
  for (IndexT i = 1; i < max + 1; i++)
    counts[static_cast<std::size_t>(i)] += counts[static_cast<std::size_t>(i - 1)];
  for (IndexT i = max + 1; i > 0; i--) counts[static_cast<std::size_t>(i)] = counts[static_cast<std::size_t>(i - 1)];
  counts[0] = 0;

  for (IndexT ii = 0; ii < n; ii++) {
    const IndexT i = tperm[ii];
    perm[counts[static_cast<std::size_t>(keys[i])]++] = i;
  }
}

}  // namespace header_only_metis

#endif  // DIRECTLUSOLVERS_HEADER_ONLY_METIS_SORTING_H
