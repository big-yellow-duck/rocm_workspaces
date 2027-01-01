# ROCm development workspaces

Copy a locked Pixi profile into an application checkout and use `pixi shell`
there. Each profile supplies ROCm 10.1.0, AMD PyTorch 2.13.0, GCC 14, build
tools, and GPU checks for Linux x86-64. The gfx1151 profiles also supply a
from-source RocJitsu build (`build-rocjitsu`/`check-rocjitsu` tasks); the
SDK-bundled `mirage` emulator needs no build.

| GPU target | Python 3.12 | Python 3.14 |
| --- | --- | --- |
| gfx950, Instinct MI350X | — | [py314](10/gfx950/portable/py314/) |
| gfx1100 | [py312](10/gfx1100/portable/py312/) | [py314](10/gfx1100/portable/py314/) |
| gfx1151, Radeon 8060S | [py312](10/gfx1151/portable/py312/) | [py314](10/gfx1151/portable/py314/) |
| gfx1152, Radeon 860M | [py312](10/gfx1152/portable/py312/) | [py314](10/gfx1152/portable/py314/) |
| gfx1201, Radeon AI PRO R9700 | [py312](10/gfx1201/portable/py312/) | [py314](10/gfx1201/portable/py314/) |

- [Copy, install, and validate a profile](10/README.md)
- [Develop vLLM in parallel worktrees](10/gfx1151/portable/README.md)
- [gfx1152 GPU and AMD SMI checks](10/gfx1152/README.md)

## Loom on gfx1152 (no ROCm)

The [Loom gfx1152 workspace](loom/gfx1152/README.md) runs AMD's HRX Loom SDK
on the Radeon 860M without the ROCm stack. Pixi provides Python 3.12 and build
tools; the `hrx-loom` wheel carries the compiler, runtime, and native GPU
access. That wheel is `manylinux_2_39`, so this workspace uses a glibc 2.39
platform floor.

```bash
cd loom/gfx1152
pixi install --locked
pixi run check-install
pixi run smoke
```
