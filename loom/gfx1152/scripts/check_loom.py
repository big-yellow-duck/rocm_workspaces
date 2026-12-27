"""Check the Loom SDK install and native AMD GPU discovery."""

import subprocess
from importlib.metadata import version


def run(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def main() -> None:
    print(f"hrx-loom={version('hrx-loom')}")
    drivers = run("loom-run", "--list_drivers")
    assert "amdgpu:" in drivers, drivers
    devices = [
        line.strip()
        for line in run("loom-run", "--list_devices=amdgpu").splitlines()
        if line.strip().startswith("amdgpu://")
    ]
    assert devices, "no amdgpu device discovered"
    print(f"device={devices[0]}")
    print("Loom SDK check: PASS")


if __name__ == "__main__":
    main()
