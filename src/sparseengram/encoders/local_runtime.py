"""Device, precision and GPU helpers for local encoders.

torch is imported lazily so that the package works without it (hashing and
remote encoders do not need it).
"""

import inspect
import shutil
import subprocess
from typing import Any, Dict, Optional


def _nvidia_smi_free_mib(index: int) -> Optional[float]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        output = subprocess.run(
            [
                executable,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                str(index),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        return float(output.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def free_gpu_memory_gib(index: int = 0) -> float:
    """Free memory of one GPU in GiB.

    On Windows (WDDM) CUDA's own query does not count memory held by other
    programs such as the desktop or browsers, so the smaller of CUDA's value and
    nvidia-smi's value is used.
    """
    import torch

    free, _ = torch.cuda.mem_get_info(index)
    values = [free / 1024**3]
    smi = _nvidia_smi_free_mib(index)
    if smi is not None:
        values.append(smi / 1024)
    return min(values)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_device(device: str) -> str:
    """Map 'auto' to 'cuda' when a GPU is visible, otherwise 'cpu'."""
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported device {device!r}.")
    if device != "auto":
        if device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "encoder_device='cuda' was requested, but torch does not see a CUDA GPU."
                )
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(
    precision: str,
    device: str,
    default_gpu: str = "float16",
    default_cpu: str = "float32",
):
    """torch dtype for a precision name; 'auto' picks a sensible default per device."""
    import torch

    if precision == "auto":
        precision = default_gpu if device == "cuda" else default_cpu
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[precision]


def dtype_name(dtype) -> Optional[str]:
    return None if dtype is None else str(dtype).replace("torch.", "")


def to_numpy(values):
    """Convert a torch tensor (any device, any dtype) or array-like to float32 numpy."""
    import numpy as np

    if hasattr(values, "detach"):
        values = values.detach()
        if hasattr(values, "float"):
            values = values.float()
        values = values.cpu().numpy()
    return np.asarray(values, dtype=np.float32)


def gpu_info() -> Dict[str, Any]:
    """Visible GPUs and their memory, or the reason none can be reported."""
    try:
        import torch
    except ImportError:
        return {
            "torch": False,
            "cuda": False,
            "devices": [],
            "note": "torch is not installed",
        }
    info: Dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "devices": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            info["devices"].append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_gb": round(total / 1024**3, 2),
                    "free_gb": round(free / 1024**3, 2),
                    "allocated_gb": round(
                        torch.cuda.memory_allocated(index) / 1024**3, 2
                    ),
                }
            )
    return info


def supported_kwargs(callable_obj, **candidates) -> Dict[str, Any]:
    """Keep the keyword arguments that ``callable_obj`` accepts and that are not None."""
    parameters = inspect.signature(callable_obj).parameters
    accepts_any = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    return {
        key: value
        for key, value in candidates.items()
        if value is not None and (accepts_any or key in parameters)
    }
