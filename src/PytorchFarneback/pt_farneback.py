"""User-facing API: `TorchFarneback` (reusable, batched) and `calcOpticalFlowFarneback` (cv2 drop-in)."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Union

import numpy as np
import torch

from .core import farneback_flow, pick_device, poly_expansion_kernels

OPTFLOW_USE_INITIAL_FLOW = 4       # same values as cv2
OPTFLOW_FARNEBACK_GAUSSIAN = 256   # not supported (box window only)

ArrayLike = Union[np.ndarray, torch.Tensor]


class TorchFarneback:
    """Farneback optical flow on CUDA / Apple MPS / CPU, using OpenCV's parameter names and conventions.

    Info
    =========
    Parameters mirror ``cv2.calcOpticalFlowFarneback``: pyr_scale, levels, winsize, iterations,
    poly_n, poly_sigma. Extra: ``device`` ('auto' | 'cuda' | 'mps' | 'cpu') and ``fine_iterations``
    (iterations on the full-resolution level onlyr).

    Batch usage
    =========
    prev, next might either be single images or batches of images. The output flow has the same batch shape as the input.
    Input shapes:
        (H, W)       single pair  -> returns (H, W, 2)  [numpy]   or (2, H, W)    [torch]
        (B, H, W)    batch        -> returns (B, H, W, 2) [numpy] or (B, 2, H, W) [torch]
        (B, 1, H, W) batch        -> same as (B, H, W)
    NumPy in -> NumPy out (OpenCV layout, on CPU). Torch in -> Torch out (stays on the compute device).
    Flow channel 0 is x (columns), channel 1 is y (rows); positive = content moves right/down from prev to next.

    Usage
    =========
    We highly recommend using batched inputs (B,H,W) or (B,1,H,W) for performance. The flow is computed in a single forward pass for the whole batch.
    1. Create a reusable estimator:
        est = TorchFarneback(pyr_scale=0.5, levels=5, winsize=25, iterations=5, poly_n=5, poly_sigma=1.2, device='auto', fine_iterations=None)
    2. Compute flow:
        flow = est.calc(prev, next, flow=None)  # flow is optional initial estimate
    

    WARNING
    =========
    If used in single-image mode (H,W), it will likely be rather slow, especially compared to than OpenCV's C++ implementation.
    This is because the kernel launch overhead is time expensive. Use batched inputs for best performance.
    """

    def __init__(self, pyr_scale: float = 0.5, levels: int = 5, winsize: int = 25, iterations: int = 5,
                 poly_n: int = 5, poly_sigma: float = 1.2, device="auto",
                 fine_iterations: Optional[int] = None,
                 motion_model='translation', return_grad=False):
        # if not 0.0 < pyr_scale < 1.0:
        #     raise ValueError("pyr_scale must be in (0, 1)")
        # if levels < 1 or winsize < 1 or iterations < 1:
        #     raise ValueError("levels, winsize and iterations must be >= 1")
        # if poly_n < 3 or poly_n % 2 == 0:
        #     raise ValueError("poly_n must be odd and >= 3 (OpenCV uses 5 or 7)")
        if levels < 0:
            raise ValueError("levels must be >= 0 (0 means no pyramid)")
        if winsize < 1 or iterations < 1:
            raise ValueError("winsize and iterations must be >= 1")
        if poly_n < 1:
            raise ValueError("poly_n must be >= 1 (OpenCV uses 5 or 7)")
        self.pyr_scale, self.levels, self.winsize = pyr_scale, levels, winsize
        self.iterations, self.poly_n, self.poly_sigma = iterations, poly_n, poly_sigma
        self.fine_iterations = fine_iterations
        self.device = pick_device(device)
        self._filters = poly_expansion_kernels(poly_n, poly_sigma, self.device)
        self.motion_model = motion_model
        self.return_grad = return_grad

    # ------------------------------------------------------------------ helpers
    def _to_batch(self, x: ArrayLike, name: str):
        if isinstance(x, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(x))
        elif isinstance(x, torch.Tensor):
            t = x
        else:
            raise TypeError(f"{name} must be a numpy array or torch tensor, got {type(x)}")
        batched = t.ndim > 2
        if t.ndim == 2:
            t = t[None, None]
        elif t.ndim == 3:
            t = t[:, None]
        elif t.ndim != 4 or t.shape[1] != 1:
            raise ValueError(f"{name}: expected (H,W), (B,H,W) or (B,1,H,W), got {tuple(x.shape)}")
        return t.to(self.device, non_blocking=True).to(torch.float32), batched

    # ------------------------------------------------------------------ main entry
    def calc(
        self,
        prev: ArrayLike,
        next: ArrayLike,
        flow: Optional[ArrayLike] = None,
        enable_grad: bool = False,
    ) -> ArrayLike:
        """Compute flow prev -> next.
        
        Arguments
        ==========
        prev: (H,W)/(B,H,W) grayscale image, uint8 or float on the 0..255 scale.
        next: (H,W)/(B,H,W) grayscale image, uint8 or float on the 0..255 scale.
        flow: (H,W,2)/(B,H,W,2) initial flow estimate (optional).
        enable_grad: bool, if True keeps the autograd computation graph for PyTorch tensor inputs.
        
        Returns
        ===========
        flow: (H,W,2)/(B,H,W,2) flow estimate from prev to next. If the input was a torch tensor, the output is also a torch tensor on the same device.
            If the input was a numpy array, the output is a numpy array on CPU.
        """
        return_numpy = isinstance(prev, np.ndarray)
        if enable_grad and (return_numpy or isinstance(next, np.ndarray)):
            raise ValueError("enable_grad=True requires torch.Tensor inputs, not numpy arrays")

        p, batched = self._to_batch(prev, "prev")
        n, _ = self._to_batch(next, "next")
        if p.shape != n.shape:
            raise ValueError(f"prev and next must have the same shape, got {tuple(p.shape)} vs {tuple(n.shape)}")

        init = None
        if flow is not None:
            f = torch.from_numpy(np.ascontiguousarray(flow)) if isinstance(flow, np.ndarray) else flow
            if isinstance(flow, np.ndarray):
                f = f.movedim(-1, -3)                      # (...,H,W,2) -> (...,2,H,W)
            init = (f[None] if f.ndim == 3 else f).to(self.device, torch.float32)
            if init.shape[0] != p.shape[0] or init.shape[-2:] != p.shape[-2:]:
                raise ValueError("initial flow shape does not match images")

        out = farneback_flow(
            p, n, self._filters, self.winsize, self.levels, self.pyr_scale,
            self.iterations, self.fine_iterations, init, enable_grad=enable_grad,
            motion_model=self.motion_model, return_grad=self.return_grad
        )                                                                          # (B,2,H,W)
        
        outs = list(out) if self.return_grad else [out]      # flow (B,2,H,W), grad (B,4,H,W)
        if return_numpy:
            outs = [o.permute(0, 2, 3, 1).cpu().numpy() for o in outs]  # channels last
        if not batched:
            outs = [o[0] for o in outs]
        return tuple(outs) if self.return_grad else outs[0]

    __call__ = calc


@lru_cache(maxsize=8)
def _cached(pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, device, motion_model, return_grad):
    return TorchFarneback(pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, device, motion_model=motion_model, return_grad=return_grad)


def calcOpticalFlowFarneback(
    prev, next, flow, pyr_scale, levels, winsize, iterations, poly_n, poly_sigma,
    flags=0, device="auto", enable_grad: bool = False,
    motion_model = 'translation', return_grad = False
):
    """Mirrors ``cv2.calcOpticalFlowFarneback`` argument order.
    
    Returns
    =========
    flow: (H,W,2)/(B,H,W,2) flow estimate from prev to next. If the input was a torch tensor, the output is also a torch tensor on the same device.
        If the input was a numpy array, the output is a numpy array on CPU.
    """
    if flags & OPTFLOW_FARNEBACK_GAUSSIAN:
        raise NotImplementedError("OPTFLOW_FARNEBACK_GAUSSIAN is not supported (box window only)")
    est = _cached(pyr_scale, levels, winsize, iterations, poly_n, poly_sigma,
                  str(pick_device(device)), motion_model, return_grad
            )
    return est.calc(
        prev,
        next,
        flow if (flags & OPTFLOW_USE_INITIAL_FLOW) else None,
        enable_grad=enable_grad,
    )
