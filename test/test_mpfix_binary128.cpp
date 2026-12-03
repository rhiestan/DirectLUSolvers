// test_mpfix's checks in mpfix::binary128.

#include "testing/MpfixChecks.h"

static_assert(mpfix_checks::accumulatesWide<mpfix::binary128>(),
              "binary128 accumulates in a Float with twice its precision and a wider exponent range");

void runMpfixBinary128() { mpfix_checks::runAll<mpfix::binary128>(); }
