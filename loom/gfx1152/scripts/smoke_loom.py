"""Validate native gfx1152 execution with the Loom first-kernel example.

Runs the SAXPY correctness samples and the named 64K benchmark on the AMD GPU
through libamdf, asserts on the structured reports, and keeps them in logs/.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

workspace = Path(__file__).resolve().parent.parent
source = workspace / "examples" / "saxpy.loom"
logs = workspace / "logs"
logs.mkdir(exist_ok=True)


def run(*args: str) -> None:
    print(f"$ {' '.join(args)}", flush=True)
    subprocess.run(args, check=True)


def main() -> None:
    assert source.is_file(), f"missing example source: {source}"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    test_report = logs / f"saxpy-test-{stamp}.json"
    benchmark_report = logs / f"saxpy-benchmark-{stamp}.json"

    run("loom-format", "--check", str(source))

    with test_report.open("w") as handle:
        subprocess.run(
            ["loom-test", str(source), "--device=amdgpu"],
            check=True,
            stdout=handle,
        )
    test = json.loads(test_report.read_text())
    assert test["failed_sample_count"] == 0, test
    assert all(sample["passed"] for sample in test["samples"]), test

    run(
        "loom-benchmark",
        str(source),
        "--device=amdgpu",
        "--benchmark=@saxpy_f32_64k",
        "--measure=dispatch_complete",
        "--batch-size=64",
        f"--output={benchmark_report}",
    )
    benchmark = json.loads(benchmark_report.read_text())
    assert benchmark["summary"]["failures"]["failed_benchmark_count"] == 0
    assert benchmark["summary"]["correctness"]["failed_sample_count"] == 0
    assert all(entry["state"] == "ok" for entry in benchmark["benchmarks"])

    spec = benchmark["device"]["device_spec"]
    target_keys = [target["target_key"] for target in spec["executables"]["targets"]]
    assert "gfx1152" in target_keys, target_keys
    timing = benchmark["work_items"][0]["measurement"]["operation_timing_ns"]

    print(
        json.dumps(
            {
                "status": "PASS",
                "device": spec["identity"]["display_name"],
                "backend": spec["identity"]["backend_id"],
                "target": target_keys[0],
                "correctness_samples": test["sample_count"],
                "benchmark": "saxpy_f32_64k",
                "batch_size": 64,
                "mean_us_per_saxpy": round(timing["mean"] / 1000, 3),
                "p50_us_per_saxpy": round(timing["p50"] / 1000, 3),
                "reports": [test_report.name, benchmark_report.name],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, subprocess.CalledProcessError) as exc:
        print(f"smoke: FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
