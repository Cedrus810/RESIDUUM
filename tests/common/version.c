#include <residuum/version.h>
_Static_assert(RESIDUUM_VERSION_MAJOR == EXPECTED_MAJOR, "major mismatch");
_Static_assert(RESIDUUM_VERSION_MINOR == EXPECTED_MINOR, "minor mismatch");
_Static_assert(RESIDUUM_VERSION_PATCH == EXPECTED_PATCH, "patch mismatch");

int c_version(void) { return RESIDUUM_VERSION_MAJOR; }
