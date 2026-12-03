// test_mpfix's checks in mpfix::binary512.

#include "testing/MpfixChecks.h"

static_assert(mpfix_checks::accumulatesWide<mpfix::binary512>(),
              "binary512 accumulates in a Float with twice its precision and a wider exponent range");

void runMpfixBinary512() { mpfix_checks::runAll<mpfix::binary512>(); }
