"""Work around ROCm 10 rocPRIM placement-new in HIP device compilation."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

header = (
    Path(os.environ["ROCM_PATH"])
    / "include/rocprim/types/uninitialized_array.hpp"
)
original = "        return *new(ptr) T(std::forward<Args>(args)...);"
replacement = """#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(std::is_trivially_copyable_v<T>);
        *ptr = T(std::forward<Args>(args)...);
        return *ptr;
#else
        return *new(ptr) T(std::forward<Args>(args)...);
#endif"""

source = header.read_text()
if replacement in source:
    print("rocPRIM HIP workaround already applied")
elif source.count(original) == 1:
    with NamedTemporaryFile(dir=header.parent, delete=False, mode="w") as temp:
        patched_header = Path(temp.name)
        try:
            temp.write(source.replace(original, replacement))
            temp.flush()
            patched_header.chmod(header.stat().st_mode & 0o777)
            patched_header.replace(header)
        finally:
            patched_header.unlink(missing_ok=True)
    print("Applied rocPRIM HIP workaround")
else:
    raise SystemExit(f"Unexpected rocPRIM header layout: {header}")
