#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# build_llvm_aie.sh -- the llvm-aie kernel toolchain aiehlc's --use-llvm-aie builds with: the Xilinx/llvm-aie
# nightly of one commit (headers, crt, libc, lld) with its clang rebuilt from that commit plus the patches in
# thirdparty/llvm-aie-patches/ (doc/design/llvm_aie_kernel_compiler.md says what each is for).
#
#   script/build_llvm_aie.sh --prefix /path/llvmaie --work /local/disk/llvmaie_build [-j N]
#   export LLVM_AIE_PATH=/path/llvmaie/llvm-aie        # then: aiehlc.sh --use-llvm-aie ...
#
# --work needs ~15 GB on a LOCAL disk (an NFS home is slow and may hit its quota in the checkout).
# Without patches (--no-patch) the result equals the nightly's own clang.
set -euo pipefail

NIGHTLY_VERSION="22.0.0.2026120415+f09f544d"
COMMIT="f09f544d0130215320e353682b2ac62f7ff8226a"
NIGHTLY_INDEX="https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="" WORK="" JOBS="$(nproc)" PATCH=1

while [ $# -gt 0 ]; do
    case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    -j) JOBS="$2"; shift 2 ;;
    --no-patch) PATCH=0; shift ;;
    *) echo "usage: $0 --prefix DIR --work DIR [-j N] [--no-patch]" >&2; exit 2 ;;
    esac
done
[ -n "$PREFIX" ] && [ -n "$WORK" ] || { echo "usage: $0 --prefix DIR --work DIR [-j N] [--no-patch]" >&2; exit 2; }
CMAKE="$(command -v cmake || true)"
NINJA="$(command -v ninja || true)"
[ -n "$CMAKE" ] && [ -n "$NINJA" ] || { echo "error: cmake and ninja must be on PATH" >&2; exit 1; }
mkdir -p "$PREFIX" "$WORK"

# 1. the nightly: runtime libraries, resource headers, lld (the clang in it is replaced below)
if [ ! -x "$PREFIX/llvm-aie/bin/ld.lld" ]; then
    (cd "$WORK" && pip download --no-deps "llvm_aie==${NIGHTLY_VERSION}" -f "$NIGHTLY_INDEX" -d wheel)
    (cd "$PREFIX" && python3 -m zipfile -e "$WORK"/wheel/llvm_aie-*.whl .)
    chmod +x "$PREFIX"/llvm-aie/bin/*
fi

# 2. the same commit's source, plus our patches
SRC="$WORK/llvm-aie"
if [ ! -d "$SRC/.git" ]; then
    git init -q "$SRC"
    git -C "$SRC" remote add origin https://github.com/Xilinx/llvm-aie.git
    git -C "$SRC" fetch --depth 1 origin "$COMMIT"
    git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
git -C "$SRC" checkout -q -f "$COMMIT" -- .
if [ "$PATCH" = 1 ]; then
    for p in "$ROOT"/thirdparty/llvm-aie-patches/*.patch; do
        echo "[build_llvm_aie] applying $(basename "$p")"
        git -C "$SRC" apply "$p"
    done
fi

# 3. clang only (lld, headers and libraries come from the nightly)
BUILD="$WORK/build"
mkdir -p "$BUILD"
if [ ! -f "$BUILD/build.ninja" ]; then
    LINKER=()
    if command -v ld.lld > /dev/null; then LINKER=(-DLLVM_USE_LINKER=lld)
    else LINKER=(-DLLVM_USE_LINKER="$PREFIX/llvm-aie/bin/ld.lld"); fi
    "$CMAKE" -G Ninja -S "$SRC/llvm" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
        -DLLVM_TARGETS_TO_BUILD=X86 -DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD=AIE -DLLVM_ENABLE_PROJECTS="clang;lld" \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DCLANG_INCLUDE_TESTS=OFF \
        -DLLVM_ENABLE_TERMINFO=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF "${LINKER[@]}"
fi
"$NINJA" -C "$BUILD" -j "$JOBS" clang

# 4. the rebuilt clang into the nightly tree (a static binary: the nightly's libclang-cpp is not used)
B="$PREFIX/llvm-aie/bin"
rm -f "$B/clang" "$B/clang++" "$B/clang-22" "$B/clang-cpp"
cp "$BUILD/bin/clang-22" "$B/clang-22"
ln -s clang-22 "$B/clang"
ln -s clang-22 "$B/clang++"
ln -s clang-22 "$B/clang-cpp"
"$B/clang++" --version | head -1
echo "[build_llvm_aie] done: export LLVM_AIE_PATH=$PREFIX/llvm-aie"
