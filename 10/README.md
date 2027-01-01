# Portable ROCm 10 profiles

Use the profile for the GPU and Python version your application needs.
Each profile contains a Pixi manifest, a lockfile, and ROCm helpers under
`.rocm/`. GPU checks require a host AMD driver and read/write access to
`/dev/kfd` and the DRM render nodes. The profiles were checked with Pixi 0.87.0.

The gfx950 Python 3.14 profile targets CDNA 4 and was tested on an
Instinct MI350X. It includes the gfx950 device packages and FlyDSL 0.5.5.
For kernel traces, use `pixi run --locked rocprofv3` to load the profiler
from the same ROCm distribution as the application.

Older copies may warn about the `platform` field. Change just that key to
`subdir` in the `platforms` array and run `pixi lock --check`. Keep the
existing platform name, glibc version and lockfile. If your CLI rejects
`subdir`, update it with `pixi self-update`.

To check all portable profiles from the repository root, run
`bash 10/scripts/check_profiles.sh`. It fails on Pixi warnings or stale
locks and requires neither a GPU nor an environment install.

## Copy a profile into a checkout

Set `templates` to the location of this repository. The example selects
the gfx1151 Python 3.14 profile from your application checkout.

```bash
templates=/absolute/path/to/rocm_workspaces
arch=gfx1151
profile=py314
cp -RL "$templates/10/$arch/portable/$profile/." .
```

The `-L` copies the shared ROCm helpers as regular files. Keep the
manifest, lockfile, and `.rocm/` together when copying or refreshing a
profile.

To keep these local setup files out of application commits, add these
patterns to the local Git exclude file once per repository. Git shares the
file across linked worktrees.

```bash
printf '\n/pixi.toml\n/pixi.lock\n/.pixi/\n/.rocm/\n' \
  >> "$(git rev-parse --git-path info/exclude)"
```

## Install and check the base

```bash
pixi install --locked
pixi run --locked patch-rocprim
pixi run --locked check-torch
pixi shell
```

`patch-rocprim` applies a ROCm 10 device-compilation workaround inside the
SDK prefix. It is safe to rerun after an SDK reinstall. `check-torch`
checks the AMD Torch version and runs a tensor operation on the selected
architecture. The gfx1152 profiles also have `check-smi` and `smoke` tasks.
The gfx1151 profiles also have `build-rocjitsu` and `check-rocjitsu`: the
former builds the RocJitsu CLI, race plugin, and `rj_waitcheck` from a pinned
`rocm-systems` checkout into `.cache/rocjitsu/install` (the SDK's bundled
`mirage`/`librocjitsu` need no build), and the latter runs a small emulated
matmul with the race plugin to qualify the result.

Pixi creates a private `.pixi/` prefix at the checkout's final path and
shares package storage where the filesystem supports it. Copy the profile
files when moving to another checkout or machine. Open each checkout with
`pixi shell` and install application dependencies there. The PyPI
constraints in `.rocm/constraints.txt` match the profile's lockfile.

See the [vLLM worktree guide](gfx1151/portable/README.md) for editable
installs and branch comparisons.
