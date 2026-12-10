# gfx1152 GPU checks

Copy and install a gfx1152 profile using the [portable setup guide](../README.md).
From the copied profile, run:

```bash
pixi run --locked check-smi
pixi run --locked check-torch
pixi run --locked smoke
```

`smoke` checks the actual gfx1152 architecture, FP32 matrix multiplication
against a CPU reference, and autograd gradients. It then runs 2048×2048
GPU matrix multiplication for approximately 15 seconds while sampling
AMD SMI usage, power, and temperature. Unsupported telemetry fields may
appear as N/A; command failures fail the smoke check.

## Verified on 2026-10-07

On Fedora/Bazzite with Linux 7.2.7 and AMD Radeon 860M:

- `pixi install --locked`: passed.
- Python 3.12.15, ROCm package 10.1.0, Torch 2.13.0+rocm10.1.0.
- Torch reports HIP 7.15.26333; this is the wheel's embedded HIP build
  version. SDK AMD SMI reports ROCm 10.1.0.
- `check-smi`: native gfx1152, eight compute units.
- `check-torch`: GPU tensor operation passed.
- `smoke`: CPU/GPU FP32 comparison, autograd, finite results, and AMD SMI
  monitoring passed; 434 GEMMs in 15.011 seconds.
- AMD SMI sampled GPU activity up to 100%, GPU temperature approximately
  64–69°C under load, and socket power approximately 25–33 W.
- `uv pip check`: all 43 installed packages compatible.

The workload is a functional smoke check, not a controlled performance
benchmark. No vLLM or model inference validation was performed.
