import os

import torch

target_arch = os.environ["PYTORCH_ROCM_ARCH"]
print(f"torch={torch.__version__}, HIP={torch.version.hip}, target={target_arch}")
assert torch.__version__.startswith("2.13.0+rocm10.1.0")
assert torch.version.hip is not None
assert torch.cuda.is_available(), "ROCm GPU is unavailable"

matched = False
for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print(f"device={index}: {props.name}, arch={props.gcnArchName}")
    if props.gcnArchName.split(":", 1)[0] != target_arch:
        continue
    result = (torch.ones(2, device=f"cuda:{index}") + 1).cpu().tolist()
    assert result == [2.0, 2.0], result
    matched = True

assert matched, f"No GPU matches {target_arch}"
print(f"{target_arch} GPU tensor checks: PASS")
