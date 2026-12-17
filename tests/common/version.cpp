#include <residuum/version.h>
extern "C" int c_version();
static_assert(RESIDUUM_VERSION_MAJOR == EXPECTED_MAJOR);
static_assert(RESIDUUM_VERSION_MINOR == EXPECTED_MINOR);
static_assert(RESIDUUM_VERSION_PATCH == EXPECTED_PATCH);
int main() { return c_version() != RESIDUUM_VERSION_MAJOR; }
