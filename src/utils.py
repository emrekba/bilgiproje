"""Reproducibility, deterministic seeding, timing, and environment utilities."""

from __future__ import annotations

import json
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Fix all random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@contextmanager
def seeded_eigsh(seed: int) -> Generator[None, None, None]:
    """
    Make UMAP's starting positions repeatable. Recent SciPy versions give eigsh an `rng` argument and draw
    fresh random numbers when it is None; UMAP does not pass its random_state on, so the same seed gave
    different layouts. Inside this block eigsh receives the seed; the algorithm itself is unchanged.
    """
    import inspect

    import scipy.sparse.linalg as spla
    import sklearn.manifold._spectral_embedding as skse

    original = spla.eigsh
    if "rng" not in inspect.signature(original).parameters:  # older SciPy: nothing to pass
        yield
        return

    def eigsh_with_seed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("rng") is None:
            kwargs["rng"] = np.random.default_rng(seed)
        return original(*args, **kwargs)

    sk_original = skse.eigsh
    spla.eigsh = skse.eigsh = eigsh_with_seed
    try:
        yield
    finally:
        spla.eigsh, skse.eigsh = original, sk_original


def get_device() -> torch.device:
    """Return CUDA device if available and supported, otherwise CPU."""
    if torch.cuda.is_available():
        try:
            # Verify kernel compatibility (e.g. older Maxwell GPUs vs modern CUDA wheels)
            _ = torch.zeros(1, device="cuda") + 1.0
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def collect_environment_info() -> Dict[str, Any]:
    """Record exact software and hardware metadata required for reproducibility."""
    import sklearn
    import transformers
    import umap

    gpu_name = "None (CPU execution)"
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "CUDA device detected (fallback)"

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "gpu": gpu_name,
        "execution_device": str(get_device()),
        "packages": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "umap_learn": umap.__version__,
        },
    }


@contextmanager
def timer() -> Generator[Dict[str, float], None, None]:
    """Context manager measuring elapsed wall-clock seconds and milliseconds."""
    stats: Dict[str, float] = {"seconds": 0.0, "ms": 0.0}
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        elapsed = time.perf_counter() - t0
        stats["seconds"] = elapsed
        stats["ms"] = elapsed * 1000.0


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load JSON experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    """Save dictionary or list to formatted UTF-8 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
