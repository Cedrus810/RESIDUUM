#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
sums=$PWD/tools/fingerprint/SHA256SUMS
mkdir -p build/toolchain
cd build/toolchain
fetch() {
  if [[ ! -f "$1" ]]; then
    curl -fsSL --retry 2 --max-time 120 -o "$1.part" "$2"
    printf '%s  %s.part\n' "$(awk -v f="$1" '$2==f {print $1}' "$sums")" "$1" | sha256sum -c -
    mv "$1.part" "$1"
  fi
}
fetch cmake-3.31.8-linux-x86_64.tar.gz https://github.com/Kitware/CMake/releases/download/v3.31.8/cmake-3.31.8-linux-x86_64.tar.gz
fetch ninja-1.13.1-linux.zip https://github.com/ninja-build/ninja/releases/download/v1.13.1/ninja-linux.zip
sha256sum -c "$sums"
