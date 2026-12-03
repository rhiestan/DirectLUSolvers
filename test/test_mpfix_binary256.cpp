// test_mpfix's checks in mpfix::binary256.

#include "testing/MpfixChecks.h"

static_assert(mpfix_checks::accumulatesWide<mpfix::binary256>(),
              "binary256 accumulates in a Float with twice its precision and a wider exponent range");

void runMpfixBinary256() { mpfix_checks::runAll<mpfix::binary256>(); }
