// The solvers with mpfix scalars (binary128, binary256, binary512: fixed-size
// IEEE 754 types, https://github.com/rhiestan/mpfix), side by side with double
// through the same templated checks as test_multiprecision.
//
// One translation unit per scalar type (test_mpfix_<type>.cpp) keeps the
// compiler's memory use down.
//
// Needs mpfix (header-only, C++20); built only with -DDLU_WITH_MPFIX=ON.

#include "testing/Check.h"

void runMpfixDouble();
void runMpfixBinary128();
void runMpfixBinary256();
void runMpfixBinary512();

int main() {
  runMpfixDouble();
  runMpfixBinary128();
  runMpfixBinary256();
  runMpfixBinary512();
  return lu_testing::summarize("mpfix");
}
