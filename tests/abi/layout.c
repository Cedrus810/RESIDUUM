/* The public headers in strict C11, and the frozen offsets of the versioned structs:
 * fields may only be added at the end (ADR-0005). */
#include <residuum/blas.h>
#define AT(type, field, offset)                                                \
  _Static_assert(offsetof(type, field) == (offset), #type "." #field " moved")
AT(residuum_contract, struct_size, 0);
AT(residuum_contract, accuracy, 8);
AT(residuum_contract, atol, 16);
AT(residuum_contract, rtol, 24);
AT(residuum_contract, deterministic, 32);
AT(residuum_contract, specials, 36);
AT(residuum_contract, workspace_limit, 40);
AT(residuum_contract, allow_native_fallback, 48);
AT(residuum_plan_info, path, 8);
AT(residuum_plan_info, fallback_reason, 12);
AT(residuum_plan_info, moduli, 16);
AT(residuum_plan_info, bits_a, 20);
AT(residuum_plan_info, bits_b, 24);
AT(residuum_plan_info, block_m, 32);
AT(residuum_plan_info, block_n, 40);
AT(residuum_plan_info, block_k, 48);
AT(residuum_plan_info, strassen, 56);
AT(residuum_plan_info, outliers, 60);
AT(residuum_plan_info, windows, 64);
AT(residuum_plan_info, prepared, 68);
AT(residuum_plan_info, workspace_bytes, 72);
AT(residuum_plan_info, repaired, 80);
AT(residuum_diagnostics, path, 8);
AT(residuum_diagnostics, fallback_reason, 12);
AT(residuum_diagnostics, contract_proved, 16);
AT(residuum_diagnostics, workspace_bytes, 24);
AT(residuum_diagnostics, scan_ms, 32);
AT(residuum_diagnostics, total_ms, 88);
AT(residuum_diagnostics, contract_estimated, 96);
AT(residuum_diagnostics, statistics_bytes, 104);
_Static_assert(RESIDUUM_STATUS_CONTRACT_UNSATISFIABLE == 7, "status codes are fixed");
int residuum_layout_checked(void) { return 1; }
