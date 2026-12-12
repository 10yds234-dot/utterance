"""Compute device detection utilities (CUDA / Apple Silicon MPS / CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DeviceInfo:
    device_type: str  # "cuda" | "mps" | "cpu"
    display_name: str
    torch_available: bool
    cuda_available: bool
    mps_available: bool
    gpu_name: Optional[str] = None


def get_device_info() -> DeviceInfo:
    """Inspect available PyTorch compute accelerators."""
    try:
        import torch
    except ImportError:
        return DeviceInfo(
            device_type="cpu",
            display_name="CPU (PyTorch 미설치)",
            torch_available=False,
            cuda_available=False,
            mps_available=False,
        )

    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )

    if cuda_ok:
        name = torch.cuda.get_device_name(0)
        return DeviceInfo(
            device_type="cuda",
            display_name=f"CUDA ({name})",
            torch_available=True,
            cuda_available=True,
            mps_available=mps_ok,
            gpu_name=name,
        )

    if mps_ok:
        return DeviceInfo(
            device_type="mps",
            display_name="Apple Silicon (MPS)",
            torch_available=True,
            cuda_available=False,
            mps_available=True,
            gpu_name="Apple Silicon GPU",
        )

    return DeviceInfo(
        device_type="cpu",
        display_name="CPU",
        torch_available=True,
        cuda_available=False,
        mps_available=False,
    )


def resolve_device(preference: str = "auto") -> str:
    """Resolve user device preference ('auto', 'cuda', 'mps', 'cpu') safely."""
    info = get_device_info()
    pref = (preference or "auto").lower().strip()

    if pref == "cuda" and info.cuda_available:
        return "cuda"
    if pref == "mps" and info.mps_available:
        return "mps"
    if pref == "cpu":
        return "cpu"
    return info.device_type
