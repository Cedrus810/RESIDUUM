#!/usr/bin/env bash
# Run a command with pinned build tools in a private, transient directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
tmp=$(mktemp -d /tmp/residuum-tools.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
cd build/toolchain
sha256sum -c "$root/tools/fingerprint/SHA256SUMS"
tar -xzf cmake-3.31.8-linux-x86_64.tar.gz -C "$tmp"
python3 -m zipfile -e ninja-1.13.1-linux.zip "$tmp"
chmod u+x "$tmp/ninja"
export PATH="$tmp/cmake-3.31.8-linux-x86_64/bin:$tmp:$PATH"
export RESIDUUM_BUILD="$tmp/build"
cd "$root"
for tool in cmake ninja; do
  "$tool" --version
  readelf -d "$(command -v "$tool")" | grep NEEDED || true
done
"$@"
