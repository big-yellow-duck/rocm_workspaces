"""Qualify the from-source rocjitsu build: CLI, race plugin, and a workload.

Fails closed on plugin-load errors in the log (rocjitsu can exit 0 while
logging "rj_vm_load_plugins failed"). Run after `build-rocjitsu`.
"""

import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(os.environ["PIXI_PROJECT_ROOT"])
install = root / ".cache" / "rocjitsu" / "install"
rocjitsu = install / "bin" / "rocjitsu"
waitcheck = install / "bin" / "rj_waitcheck"
config = install / "share" / "rocjitsu" / "configs" / "gfx1151_8060s.json"
for path in (rocjitsu, config):
    assert path.exists(), f"missing {path}; run `pixi run build-rocjitsu` first"

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
env = dict(os.environ)
for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    env.pop(name, None)  # empty values would also hide the emulated GPU
tmpdir = root / ".cache" / "rocjitsu" / "tmp"
tmpdir.mkdir(parents=True, exist_ok=True)
env["TMPDIR"] = str(tmpdir)
env["OMP_NUM_THREADS"] = "2"

workload = (
    "import torch;"
    "torch.manual_seed(0);"
    "x = torch.randn(8, 8, device='cuda');"
    "y = x @ x;"
    "assert torch.isfinite(y).all(), 'non-finite result';"
    "print(f'VALUE matmul PASS sum={y.float().sum().item():.6f}')"
)
run = subprocess.run(
    [
        str(rocjitsu), "--config", str(config),
        "--wait-checking=on", "--plugin", "race", "--",
        sys.executable, "-u", "-c", workload,
    ],
    capture_output=True, text=True, env=env, timeout=600,
)
print(run.stdout)
print(run.stderr, file=sys.stderr)
assert run.returncode == 0, f"rocjitsu exited {run.returncode}"
assert "VALUE matmul PASS" in run.stdout, "workload marker missing"
for bad in ("rj_vm_load_plugins failed", "RACE"):
    assert bad not in run.stderr, f"{bad!r} in rocjitsu log"

if waitcheck.exists():
    help_run = subprocess.run(
        [str(waitcheck), "--help"], capture_output=True, text=True, timeout=60,
    )
    assert help_run.returncode == 0, help_run.stderr
    print("rj_waitcheck: runs")
else:
    print("rj_waitcheck: not installed, skipping (built: "
          f"{root / '.cache' / 'rocjitsu' / 'build' / 'tools' / 'rj_waitcheck'})")

mirage = shutil.which("mirage")
if mirage:
    version = subprocess.run(
        [mirage, "--version"], capture_output=True, text=True, timeout=60,
    )
    print(f"SDK mirage: {version.stdout.strip() or version.stderr.strip()}")
print("rocjitsu checks: PASS")
