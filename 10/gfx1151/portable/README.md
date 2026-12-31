# vLLM development with portable ROCm profiles

Keep one vLLM worktree per branch. Copy a profile into the worktree, run
`pixi shell` there, and install that checkout with uv. The
[portable setup guide](../../README.md) covers every supported GPU.

| gfx1151 profile | Python | FlyDSL | Use |
| --- | --- | --- | --- |
| [py314](py314/) | 3.14 | 0.5.5 | NVFP4 development and new worktrees |
| [py312](py312/) | 3.12 | 0.5.3 | Existing gfx1151 MXFP4 and AITER experiments |

## Prepare a worktree

From the directory containing `rocm_workspaces` and `vllm`, create a
worktree or set `tree` to an existing vLLM checkout.

```bash
root="$PWD"
tree="$root/vllm/nvfp4"

git -C "$root/vllm/main" worktree add -b feat/nvfp4 "$tree" main
cd "$tree"
```

Copy the matching profile into that worktree and prepare its base.

```bash
cp -RL "$root/rocm_workspaces/10/gfx1151/portable/py314/." .
pixi install --locked
pixi run --locked patch-rocprim
pixi run --locked check-torch
pixi shell
```

The [local Git exclude instructions](../../README.md#copy-a-profile-into-a-checkout)
keep these files out of vLLM commits.

## Install vLLM in the Pixi shell

Use the constraints copied with the profile to keep AMD Torch and the
other Pixi packages fixed while uv resolves the branch's runtime
dependencies. The first editable install compiles the native extensions.
Rerun it with `--reinstall-package vllm` after changing native code or
build requirements. Python edits take effect through the editable
install. For the MXFP4 branch, run the AITER install below first.

```bash
export MAX_JOBS=4
export FETCHCONTENT_BASE_DIR="$PWD/.cache/rocm/fetchcontent"
VLLM_TARGET_DEVICE=rocm uv pip install --python "$CONDA_PREFIX/bin/python" \
  --no-build-isolation --constraint .rocm/constraints.txt \
  --index-url https://pypi.org/simple \
  --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ \
  --index-strategy unsafe-best-match --editable .
uv pip check --python "$CONDA_PREFIX/bin/python"
python -I -c 'import vllm; print(vllm.__file__)'
vllm --help
```

For the existing MXFP4 branch, use `py312` and the AITER
`flydsl-gfx1151-mxfp4-w4a16` revision `fefed2a4d`. Install AITER
from the MXFP4 worktree's Pixi shell. Set `aiter` to the matching checkout
and initialize its submodules if the kernels need Composable Kernel.

```bash
aiter=/path/to/aiter-mxfp4
AITER_USE_SYSTEM_TRITON=1 PIP_CONSTRAINT="$PWD/.rocm/constraints.txt" \
  uv pip install --python "$CONDA_PREFIX/bin/python" \
  --no-build-isolation --constraint .rocm/constraints.txt \
  --index-url https://pypi.org/simple \
  --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ \
  --index-strategy unsafe-best-match --editable "$aiter"
```

## Run kernels on CPU with RocJitsu

The ROCm SDK in these profiles already bundles RocJitsu 0.3.0 as `mirage`
plus `librocjitsu.so`. For the standalone `rocjitsu` CLI, the race plugin,
and static `rj_waitcheck`, build from the pinned `rocm-systems` source with
this environment's GCC 14 toolchain:

```bash
pixi run --locked build-rocjitsu
pixi run --locked check-rocjitsu
pixi shell  # puts .cache/rocjitsu/install/bin on PATH
rocjitsu --config .cache/rocjitsu/install/share/rocjitsu/configs/gfx1151_8060s.json \
  --wait-checking=on --plugin race -- python -c \
  "import torch; print(torch.randn(4, 4, device='cuda') @ torch.randn(4, 4, device='cuda'))"
```

## Switch worktrees and compare

Exit the current Pixi shell, change into the other vLLM worktree, and run
`pixi shell` again. Each checkout selects its own Python, vLLM install,
and compiler caches. Set `VLLM_CACHE_ROOT="$PWD/.cache/rocm/vllm"` and,
for AITER work, `AITER_JIT_DIR="$PWD/.cache/rocm/aiter"` in the active
shell to isolate those runtime caches. Use the same `HF_HUB_CACHE` in
each shell to share downloaded models.

For A/B benchmarks, prepare a baseline with the same profile as the
feature. For example, use `git worktree add --detach ../main-py312 main`
from a vLLM worktree to check out another baseline at the same commit.
Record the vLLM and AITER commits and model revision. Run one GPU
benchmark at a time, and link the standalone kernel experiment in
`flydsl-layout-notes` from the integration.
