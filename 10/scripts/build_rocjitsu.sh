#!/usr/bin/env bash
# Build the rocjitsu CLI, race plugin, and rj_waitcheck from a pinned
# rocm-systems checkout, using this Pixi environment's GCC 14 toolchain.
# The ROCm 10.1 SDK already bundles librocjitsu/mirage (see check-rocjitsu);
# this adds the standalone CLI and plugins the SDK does not ship.
# Bump ROCJITSU_REF deliberately.
set -euo pipefail

ROCJITSU_REPO="https://github.com/ROCm/rocm-systems.git"
ROCJITSU_REF="f270e2f1088ab4fea3e838c0ea0624b2fcb41d0e"  # 2026-12-30

root="${PIXI_PROJECT_ROOT:?run via pixi run build-rocjitsu}"
cache="${root}/.cache/rocjitsu"
src="${cache}/src"
build="${cache}/build"
install="${cache}/install"
mkdir -p "${cache}"

if [ ! -d "${src}/emulation/rocjitsu" ]; then
  rm -rf "${src}"
  git init -q "${src}"
  git -C "${src}" remote add origin "${ROCJITSU_REPO}"
  git -C "${src}" config core.sparseCheckout true
  printf 'emulation/rocjitsu\nruntimes/api-headers\n' \
    > "${src}/.git/info/sparse-checkout"
  git -C "${src}" fetch --depth 1 origin "${ROCJITSU_REF}"
  git -C "${src}" checkout -q FETCH_HEAD
fi

# The unprefixed cc/c++ on PATH may be the host compiler; use Pixi's GCC 14
# explicitly (its static libstdc++ is what the -static-libstdc++ link needs).
export CC="${CC:-x86_64-conda-linux-gnu-cc}"
export CXX="${CXX:-x86_64-conda-linux-gnu-c++}"

cmake -S "${src}/emulation/rocjitsu" -B "${build}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG -Wno-maybe-uninitialized" \
  -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="${install}"

# Build every target: the install rules cover all bundled plugins, so a
# partial target build would leave the install step with missing files.
cmake --build "${build}" -j "${ROCJITSU_BUILD_JOBS:-8}"
cmake --install "${build}"

test -x "${install}/bin/rocjitsu"
echo "rocjitsu built: ${install}/bin/rocjitsu"
"${install}/bin/rocjitsu" --version || true
