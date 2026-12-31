ROCM_PATH="$(rocm-sdk path --root)" || return
rocm_cmake="$(rocm-sdk path --cmake)" || return
rocm_bin="$(rocm-sdk path --bin)" || return
export ROCM_PATH
export ROCM_HOME="${ROCM_PATH}"
export HIP_PATH="${ROCM_PATH}"
export CMAKE_GENERATOR="Ninja"
export CMAKE_PREFIX_PATH="${rocm_cmake}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
export PATH="${rocm_bin}:${PATH}"
export PYTHONPATH="${ROCM_PATH}/share/amd_smi${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${ROCM_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
gcc_toolchain="${CONDA_PREFIX}/lib/gcc/x86_64-conda-linux-gnu/$(x86_64-conda-linux-gnu-c++ -dumpfullversion)"
gcc_cxx_include="${gcc_toolchain}/include/c++"
export CPLUS_INCLUDE_PATH="${gcc_cxx_include}:${gcc_cxx_include}/x86_64-conda-linux-gnu${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}"
export LIBRARY_PATH="${gcc_toolchain}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
export LDFLAGS="${LDFLAGS:-} -Wl,--sysroot=${CONDA_BUILD_SYSROOT}"
# HIP's Clang must use the same C headers and linker sysroot as Conda GCC.
export HIPFLAGS="--sysroot=${CONDA_BUILD_SYSROOT} ${HIPFLAGS:-}"

rocjitsu_bin="${PIXI_PROJECT_ROOT}/.cache/rocjitsu/install/bin"
if [ -d "${rocjitsu_bin}" ]; then
    export PATH="${rocjitsu_bin}:${PATH}"
fi
rocm_cache="${PIXI_PROJECT_ROOT}/.cache/rocm"
export TRITON_CACHE_DIR="${rocm_cache}/triton"
export TORCHINDUCTOR_CACHE_DIR="${rocm_cache}/torchinductor"
export FLYDSL_RUNTIME_CACHE_DIR="${rocm_cache}/flydsl"
export FLYDSL_AUTOTUNE_CACHE_DIR="${rocm_cache}/flydsl-autotune"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${rocm_cache}/cargo}"
