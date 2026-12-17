#pragma once
#include "generated/basis_tables.h"
namespace residuum::arith {
inline const basis::Table *find_basis(int s) {
  return s >= 2 && s <= basis::kMaxModuli ? basis::kTables[s - 2] : nullptr;
}
} // namespace residuum::arith
