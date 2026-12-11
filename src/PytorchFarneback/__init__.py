"""Batched Farneback optical flow in PyTorch with an OpenCV-like API."""
from .core import farneback_flow, pick_device, poly_expansion_kernels
from .pt_farneback import TorchFarneback, calcOpticalFlowFarneback

__all__ = [
    "TorchFarneback",
    "calcOpticalFlowFarneback",
    "farneback_flow",
    "poly_expansion_kernels",
    "pick_device",
]
__version__ = "0.0.1"
