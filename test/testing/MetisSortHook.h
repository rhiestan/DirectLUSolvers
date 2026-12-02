// Switches the header-only METIS port between its own sort and METIS's, in
// targets built with HEADER_ONLY_METIS_SORT_HOOK (see HeaderOnlyMetis/Sorting.h).
// Only with METIS's order among equal keys is the port's output comparable with
// the library's element by element.

#ifndef DIRECTLUSOLVERS_TEST_TESTING_METISSORTHOOK_H
#define DIRECTLUSOLVERS_TEST_TESTING_METISSORTHOOK_H

#include <cstddef>

#include <metis.h>

#include "HeaderOnlyMetis/Sorting.h"

// libmetis/gklib_rename.h's name for ikvsorti. IndexKeyValue<idx_t> has the
// layout of METIS's ikv_t.
extern "C" void libmetis__ikvsorti(std::size_t n, header_only_metis::IndexKeyValue<idx_t>* base);

namespace lu_testing {

// Installs METIS's sort for the lifetime of the object.
struct ScopedMetisSort {
  ScopedMetisSort() { header_only_metis::IkvSortHook<idx_t>::get() = &libmetis__ikvsorti; }
  ~ScopedMetisSort() { header_only_metis::IkvSortHook<idx_t>::get() = nullptr; }
  ScopedMetisSort(const ScopedMetisSort&) = delete;
  ScopedMetisSort& operator=(const ScopedMetisSort&) = delete;
};

}  // namespace lu_testing

#endif  // DIRECTLUSOLVERS_TEST_TESTING_METISSORTHOOK_H
