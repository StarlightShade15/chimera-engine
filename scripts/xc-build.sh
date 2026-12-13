#!/usr/bin/env bash
# Cross-build Chimera for x86-64 Linux (static musl) with Zig via CMake.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${CHIMERA_LINUX_BUILD_DIR:-build/linux-x64}
JOBS=${CHIMERA_BUILD_JOBS:-1}

if ! command -v zig >/dev/null 2>&1; then
    echo "ERROR: zig was not found on PATH" >&2
    exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake was not found on PATH" >&2
    exit 1
fi
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: CHIMERA_BUILD_JOBS must be a positive integer" >&2
    exit 2
fi

printf '== configuring x86_64-linux-musl with Zig %s ==\n' "$(zig version)"
cmake -S . -B "$OUT" \
    -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/zig-linux-musl.cmake \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$OUT" --parallel "$JOBS"
printf '== Linux binaries written to %s ==\n' "$OUT"
