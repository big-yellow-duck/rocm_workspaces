# Loom / gfx1152 workspace

Native Pixi environment for AMD Radeon 860M (`gfx1152`) running
[HRX Loom](https://github.com/ROCm/hrx-system): Python 3.12, GCC 14,
development tools, and the `hrx-loom` 0.3.0 SDK with Hugging Face
acquisition support. It follows the `10/gfx1152` profiles but without the
ROCm stack: Loom ships its compiler, runtime, libamdf (native AMD GPU/NPU
access), and CLI tools inside the wheel and needs no ROCm SDK, LLVM, or
PyTorch.

From the repository root:

```bash
cd loom/gfx1152
pixi install --locked
ln -sfn .pixi/envs/default .venv
pixi run check-install
pixi run smoke
pixi run first-kernel
```

Use `pixi run` or `pixi shell` to put the Loom tools (`loom-run`, `loom-test`,
`loom-benchmark`, `loom-serve`, `loom-fetch`, and others) on `PATH`. There
is no activation script; the tools load their matching native libraries from
the installation. The optional `.venv` link supports editors. The host must
provide the `amdgpu` driver and access to `/dev/kfd` and the GPU render node.

The platform floor is glibc 2.39 rather than the 2.35 used by the `10/`
profiles, because the `hrx-loom` wheel is tagged `manylinux_2_39`.

## Smoke check

`smoke` verifies that Loom discovers the GPU, then formats, checks, and
benchmarks `examples/saxpy.loom` on `amdgpu`. It asserts that every
correctness sample passes, the benchmark result is accepted, and the live
target is `gfx1152`. Reports are kept in `logs/`.

`examples/saxpy.loom` is the first-kernel example from `ROCm/hrx-system`
(`loom/docs/examples/getting-started/first-kernel/saxpy.loom` at commit
`ca2bea57`), copied so the smoke check needs no source checkout. It is
Apache-2.0 with LLVM exceptions.

## Source checkout

`hrx-system/` (ignored by Git) can hold a shallow clone of the engineering
repository for reading the compiler, runtime, and documentation:

```bash
git clone --depth 1 https://github.com/ROCm/hrx-system.git hrx-system
```

Building from source is a compiler-contributor workflow; start with
`hrx-system/BUILDING.md`. The manifest's CMake, Ninja, and GCC 14 serve that
path.

## Verified on 2026-12-28

On Bazzite 45 with Linux 7.3.9 and AMD Radeon 860M:

- `pixi install`: passed with Pixi 0.87.0 on the glibc 2.39 platform.
- Python 3.12.16, hrx-loom 0.3.0, GCC 14.4.0, CMake 3.31.11.
- `check-install`: the `amdgpu`, `rdna`, `cdna`, `xdna`, `task`, and
  `vulkan` drivers are compiled in, and one `amdgpu` device is discovered.
- `smoke`: six SAXPY correctness samples (1 to 65536 elements) passed, and
  the `saxpy_f32_64k` benchmark completed on the `gfx1152` target through
  `libamdf`, averaging about 10.9 µs per 64K-element dispatch (p50 10.5 µs).

The benchmark measures dispatch latency on a tiny kernel; it is not a
performance result. No model serving was validated.
