# ROCm development workspaces

Copy a locked Pixi profile into an application checkout and use `pixi shell`
there. Each profile supplies ROCm 10.1.0, AMD PyTorch 2.13.0, GCC 14, build
tools, and GPU checks for Linux x86-64.

| GPU target | Python 3.12 | Python 3.14 |
| --- | --- | --- |
| gfx1100 | [py312](10/gfx1100/portable/py312/) | [py314](10/gfx1100/portable/py314/) |
| gfx1151, Radeon 8060S | [py312](10/gfx1151/portable/py312/) | [py314](10/gfx1151/portable/py314/) |
| gfx1152, Radeon 860M | [py312](10/gfx1152/portable/py312/) | [py314](10/gfx1152/portable/py314/) |
| gfx1201, Radeon AI PRO R9700 | [py312](10/gfx1201/portable/py312/) | [py314](10/gfx1201/portable/py314/) |

- [Copy, install, and validate a profile](10/README.md)
- [Develop vLLM in parallel worktrees](10/gfx1151/portable/README.md)
- [gfx1152 GPU and AMD SMI checks](10/gfx1152/README.md)
