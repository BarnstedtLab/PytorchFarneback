"""
Author: Jakob Faust (j.faust(at)eni-g.de)
Date: 11.12.2026

Implementation of Farneback optical flow in PyTorch, based on the original OpenCV implementation ('Two Frame Motion Estimation Based on Polynomial Expansion' (Farneback, 2003)).
This implementation is designed to be compatible with CUDA, Apple MPS, and CPU.
It follows the parameter names and conventions used in OpenCV's `cv2.calcOpticalFlowFarneback` function.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F


def pick_device(device=None) -> torch.device:
    """
    Pick a torch.device based on the input string or availability of CUDA/MPS.

     If 'auto' or no device is provided, it will select 'cuda' if available, then 'mps', and finally 'cpu'.
     If a specific device is requested but not available, it will fall back to 'cpu'.

    Arguments
    ==========
    device: 'auto' | None | 'cuda' | 'mps' | 'cpu'

    Returns
    ==========
    torch.device: The selected and/or available device.
    """

    if device not in (None, "auto"):
        d = torch.device(device)
        if d.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if d.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return torch.device("cpu")
        return d
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# def poly_expansion_kernels(poly_n: int, poly_sigma: float, device: torch.device) -> torch.Tensor:
#     """Gaussian-weighted least-squares polynomial expansion filters, shape (5, 1, n, n).

#     Arguments
#     ==========
#     poly_n: odd kernel size (5 or 7)
#     poly_sigma: Gaussian smoothing sigma (1.1 for n=5, 1.5 for n=7)
#     device: torch.device

#     Returns
#     ==========
#     filters: (5, 1, n, n) float32 tensor on the specified device. Output channels: [xx, yy, 0.5*xy, x, y].
#     """
#     n = poly_n // 2
#     x = torch.arange(-n, n + 1, dtype=torch.float64)
#     g = torch.exp(-(x ** 2) / (2.0 * poly_sigma ** 2))
#     yy, xx = torch.meshgrid(x, x, indexing="ij")
#     w = torch.outer(g, g).reshape(-1)
#     basis = torch.stack([torch.ones_like(xx), xx, yy, xx ** 2, yy ** 2, xx * yy], dim=-1).reshape(-1, 6)
#     G = (basis * w[:, None]).T @ basis
#     K = (torch.linalg.inv(G) @ (basis * w[:, None]).T).reshape(6, poly_n, poly_n)  # [1,x,y,xx,yy,xy]
#     out = torch.stack([K[3], K[4], 0.5 * K[5], K[1], K[2]], dim=0).unsqueeze(1)
#     return out.to(device=device, dtype=torch.float32).contiguous()


def poly_expansion_kernels(poly_n: int, poly_sigma: float, device: torch.device) -> torch.Tensor:
    """Gaussian-weighted least-squares polynomial expansion filters, shape (5, 1, 2n+1, 2n+1).

    Arguments
    ==========
    poly_n: neighbourhood half-size as in OpenCV (typically 5 or 7); kernels are (2n+1) x (2n+1)
    poly_sigma: Gaussian smoothing sigma (1.1 for n=5, 1.5 for n=7)
    device: torch.device

    Returns
    ==========
    filters: (5, 1, 2n+1, 2n+1) float32 tensor on the specified device. Output channels: [xx, yy, 0.5*xy, x, y].
    """
    n = poly_n
    x = torch.arange(-n, n + 1, dtype=torch.float64)
    g = torch.exp(-(x ** 2) / (2.0 * poly_sigma ** 2))
    yy, xx = torch.meshgrid(x, x, indexing="ij")
    w = torch.outer(g, g).reshape(-1)
    basis = torch.stack([torch.ones_like(xx), xx, yy, xx ** 2, yy ** 2, xx * yy], dim=-1).reshape(-1, 6)
    G = (basis * w[:, None]).T @ basis
    K = (torch.linalg.inv(G) @ (basis * w[:, None]).T).reshape(6, 2 * n + 1, 2 * n + 1)  # [1,x,y,xx,yy,xy]
    out = torch.stack([K[3], K[4], 0.5 * K[5], K[1], K[2]], dim=0).unsqueeze(1)
    return out.to(device=device, dtype=torch.float32).contiguous()


@lru_cache(maxsize=32)
def _base_grid(H: int, W: int, device: torch.device):
    """
    Normalized sampling grid of the identity map (1,H,W,2).

    Arguments
    ==========
    H: Height of the grid (frame).
    W: Width of the grid (frame).
    device: torch.device on which to create the grid.
    Returns
    ==========
    base: (1,H,W,2) float32 tensor on the specified device, representing the normalized coordinates of each pixel in the image.
    scale: (2,) float32 tensor on the specified device, representing the scaling factors for x and y coordinates to normalize them to [-1, 1].    
    """

    ys = torch.arange(H, dtype=torch.float32, device=device)
    xs = torch.arange(W, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    scale = torch.tensor([2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1)], dtype=torch.float32, device=device)
    base = (torch.stack([xx, yy], dim=-1) * scale - 1.0).unsqueeze(0).contiguous()
    return base, scale


@lru_cache(maxsize=32)
def _inv_count(H: int, W: int, k: int, device: torch.device):
    """
    Inverse of the number of valid pixels in a k x k window for each pixel in an H x W image.
    
    Valid are those pixels that fall within the image boundaries when a k x k window is centered on each pixel.
    Invalid pixels are those that fall outside the image boundaries.
    Inversed to use it as a weighting factor.
    
    Arguments
    ==========
    H: Height of the image.
    W: Width of the image.
    k: Size of the square window (must be odd).
    device: torch.device on which to create the tensor.
    
    Returns
    ==========
    inv_count: (1, 1, H, W) float32 tensor on the specified device, representing the inverse of the number of valid pixels in a k x k window for each pixel in the image.
    """
    r = k // 2

    def cnt(N):
        i = torch.arange(N, device=device)
        return (torch.clamp(i + r, max=N - 1) - torch.clamp(i - r, min=0) + 1).to(torch.float32)

    return (1.0 / (cnt(H)[:, None] * cnt(W)[None, :])).view(1, 1, H, W)


def _window_sum(x, k, dim):
    """
    Sum over valid in-image pixels via cumulative sums (cost independent of k).
    
    Arguments
    ==========
    x: (B,C,H,W) float32 tensor, input image.
    k: int, size of the square window (must be odd).
    dim: int, dimension along which to compute the sum (2 for height, 3 for width).
    
    Returns
    ==========
    sum: (B,C,H,W) float32 tensor, sum of valid pixels in a k-wide window along the specified dimension.
    """
    r, n = k // 2, x.shape[dim]
    pad = (r + 1, r, 0, 0) if dim == 3 else (0, 0, r + 1, r)
    cs = torch.cumsum(F.pad(x, pad), dim=dim)
    return cs.narrow(dim, 2 * r + 1, n) - cs.narrow(dim, 0, n)


def _box(x, k):
    """
    k x k mean over valid in-image pixels via cumulative sums.
    mean means summing pixels in a k x k window and dividing by the number of valid pixels in that window.

    Arguments
    ==========
    x: (B,C,H,W) float32 tensor, input image.
    k: int, size of the square window (must be odd).

    Returns
    ==========
    mean: (B,C,H,W) float32 tensor, mean of valid pixels.
    """
    s = _window_sum(_window_sum(x, k, 3), k, 2)
    return s * _inv_count(x.shape[2], x.shape[3], k, x.device)

def _affine_solve(pack, k, eps=1e-3, return_grad=False):
    """Fit an affine motion model in each k x k window; return the flow at its centre."""
    r = k // 2
    t = torch.arange(-r, r + 1, device=pack.device, dtype=pack.dtype) / max(r, 1)  # offsets in [-1, 1]

    def moment(px, py):  # window mean of pack * dx**px * dy**py
        kx = (t ** px).view(1, 1, 1, -1).repeat(5, 1, 1, 1) / k
        ky = (t ** py).view(1, 1, -1, 1).repeat(5, 1, 1, 1) / k
        return F.conv2d(F.conv2d(pack, kx, padding=(0, r), groups=5), ky, padding=(r, 0), groups=5)

    basis = [(0, 0), (1, 0), (0, 1)]  # 1, dx, dy
    m = {e: moment(*e) for e in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]}

    def block(c):  # 3x3 block for tensor component c
        return torch.stack([torch.stack([m[i + u, j + v][:, c] for u, v in basis], -1) for i, j in basis], -2)

    G = torch.cat([torch.cat([block(0), block(1)], -1), torch.cat([block(1), block(2)], -1)], -2)
    h = torch.stack([m[e][:, c] for c in (3, 4) for e in basis], -1)
    p = torch.linalg.solve(G + eps * torch.eye(6, device=pack.device, dtype=pack.dtype), h)  # u, ux, uy, v, vx, vy
    flow = torch.stack([p[..., 0], p[..., 3]], dim=1)
    if not return_grad:
        return flow
    grad = torch.stack([p[..., 1], p[..., 2], p[..., 4], p[..., 5]], dim=1) / max(r, 1)
    return flow, grad


def _lk_step(flow, q1, l1, c2, base, scale, win_size, motion_model="translation", return_grad=False):
    """
    One iteration of the Lucas-Kanade update step performed in Farneback optical flow.
    In contrast to the original LK, this step is performed on the polynomial expansion coefficients of the images and not on the raw pixel values.

    Arguments
    ==========
    flow: (B,2,H,W) float32 tensor, current flow estimate.
    q1: (B,3,H,W) float32 tensor, polynomial expansion coefficients of the previous image (A_xx, A_yy, 0.5*A_xy).
    l1: (B,2,H,W) float32 tensor, polynomial expansion coefficients of the previous image (b_x, b_y).
    c2: (B,5,H,W) float32 tensor, polynomial expansion coefficients of the current image (A_xx, A_yy, 0.5*A_xy, b_x, b_y).
    base: (1,H,W,2) float32 tensor, normalized sampling grid of the identity map.
    scale: (2,) float32 tensor, scaling factors for x and y coordinates to normalize them to [-1, 1].
    win_size: int, size of the square window for local averaging (must be odd).

    Returns
    ==========
    flow: (B,2,H,W) float32 tensor, updated flow estimate after one Lucas-Kanade step.
    """
    grid = torch.addcmul(base, flow.permute(0, 2, 3, 1), scale) # Add flow to the base grid and scale to normalized coordinates
    in_b = (grid.abs().amax(dim=-1, keepdim=True) <= 1.0).permute(0, 3, 1, 2).to(flow.dtype)
    c2w = F.grid_sample(c2, grid, mode="bilinear", padding_mode="zeros", align_corners=True) # Sample the polynomial expansion coefficients of the current image at the warped locations defined by the flow.

    # Determine the local (windowed) polynomial expansion coefficients of the current image at the warped locations.
    A = 0.5 * (q1 + c2w[:, :3])
    dl = 0.5 * (l1 - c2w[:, 3:])
    A_xx, A_yy, A_xy = A[:, 0:1], A[:, 1:2], A[:, 2:3]
    fx, fy = flow[:, 0:1], flow[:, 1:2]
    db_x = dl[:, 0:1] + A_xx * fx + A_xy * fy
    db_y = dl[:, 1:2] + A_xy * fx + A_yy * fy

    # Compute the local least-squares solution for the flow update using the windowed polynomial expansion coefficients and the local gradients.
    # This is basically just lukas-kanade on the polynomial expansion coefficients and not on the raw pixel values.
    pack = torch.cat([
        A_xx * A_xx + A_xy * A_xy,
        A_xy * (A_xx + A_yy),
        A_xy * A_xy + A_yy * A_yy,
        A_xx * db_x + A_xy * db_y,
        A_xy * db_x + A_yy * db_y,
    ], dim=1) * in_b


    if motion_model == "affine":
        return _affine_solve(pack, win_size, return_grad=return_grad)

    g = _box(pack, win_size)
    G11 = g[:, 0:1] + 1e-3
    G12 = g[:, 1:2]
    G22 = g[:, 2:3] + 1e-3
    h1, h2 = g[:, 3:4], g[:, 4:5]
    inv_det = 1.0 / (G11 * G22 - G12 * G12 + 1e-6)
    return torch.cat([(G22 * h1 - G12 * h2) * inv_det, (G11 * h2 - G12 * h1) * inv_det], dim=1)


def _cudnn_ctx(device):
    """
    Context manager to set cuDNN flags for optimal performance and precision.
    Since Polynomial expansion on 0..255 images is precision sensitive, we disable TensorFloat-32 (TF32) for convolutions when using cuDNN and use float32 instead.
    
    Info
    =========
    TensorFloat-32 has only a mantissa of 10 bits, while float32 has a mantissa of 23 bits.

    Arguments
    ==========
    device: torch.device, the device on which to set the cuDNN flags.
    
    Returns
    ==========
    context: A context manager that sets the cuDNN flags when entering and restores them when exiting.
    """
    if device.type == "cuda":
        return torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False, allow_tf32=False)
    return nullcontext()


# def farneback_flow(
#     prev_batch: torch.Tensor,
#     cur_batch: torch.Tensor,
#     poly_filters: torch.Tensor,
#     win_size: int = 25,
#     num_levels: int = 5,
#     pyr_scale: float = 0.5,
#     n_iters: int = 5,
#     fine_iters: Optional[int] = None,
#     init_flow: Optional[torch.Tensor] = None,
#     enable_grad: bool = False,
# ) -> torch.Tensor:
#     """
#     Compute Farneback optical flow between two batches of grayscale images.
#     Each frame in the prev batch must have its corresponding (next) frame in the cur batch.

#     Arguments
#     ==========
#     prev_batch: (B,1,H,W) float32 tensor on the 0..255 scale, previous frames.
#     cur_batch: (B,1,H,W) float32 tensor on the 0..255 scale, current frames.
#     poly_filters: (5,1,n,n) float32 tensor, polynomial expansion filters.
#     win_size: int, window size for local averaging (must be odd).
#     num_levels: int, number of pyramid levels.
#     pyr_scale: float, pyramid scale factor between levels.
#     n_iters: int, number of iterations at each pyramid level.
#     fine_iters: Optional[int], number of iterations at the finest level (if None, uses n_iters).
#     init_flow: Optional[torch.Tensor], initial flow estimate (B,2,H,W) at full resolution.

#     Returns
#     ==========
#     flow: (B,2,H,W) float32 tensor representing the estimated optical flow from prev to cur.

#     """
#     B, _, H0, W0 = prev_batch.shape
#     device = prev_batch.device
#     win_size = int(win_size) | 1
#     pad_poly = poly_filters.shape[-1] // 2

#     with torch.set_grad_enabled(enable_grad), _cudnn_ctx(device):
#         pyr_sigma = 0.5 * (1.0 / pyr_scale - 1.0)
#         pyr_rad = max(1, int(round(2.5 * pyr_sigma)))
#         px = torch.arange(-pyr_rad, pyr_rad + 1, dtype=torch.float32, device=device)
#         pg = torch.exp(-(px ** 2) / (2.0 * max(pyr_sigma, 1e-3) ** 2))
#         pg = pg / pg.sum()
#         pyr_kx, pyr_ky = pg.view(1, 1, 1, -1), pg.view(1, 1, -1, 1)

#         pyr = [torch.cat([prev_batch, cur_batch], dim=0)]  # prev and cur as one 2B batch
#         for _ in range(1, num_levels):
#             h = int(round(pyr[-1].shape[2] * pyr_scale))
#             w = int(round(pyr[-1].shape[3] * pyr_scale))
#             if min(h, w) < 16:
#                 break
#             blur = F.conv2d(F.pad(pyr[-1], (pyr_rad,) * 4, mode="replicate"), pyr_kx)
#             blur = F.conv2d(blur, pyr_ky)
#             pyr.append(F.interpolate(blur, size=(h, w), mode="bilinear", align_corners=False))

#         flow = None
#         for lvl in reversed(range(len(pyr))):
#             img = pyr[lvl]
#             H, W = img.shape[2:]

#             if flow is None:
#                 if init_flow is None:
#                     flow = torch.zeros((B, 2, H, W), dtype=torch.float32, device=device)
#                 else:
#                     flow = F.interpolate(init_flow.to(torch.float32), size=(H, W), mode="area")
#                     flow = flow * flow.new_tensor([W / W0, H / H0]).view(1, 2, 1, 1)
#             else:
#                 sy, sx = H / flow.shape[2], W / flow.shape[3]
#                 flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False)
#                 flow = flow * flow.new_tensor([sx, sy]).view(1, 2, 1, 1)

#             coef = F.conv2d(F.pad(img, (pad_poly,) * 4, mode="replicate"), poly_filters)  # (2B,5,H,W)
#             c1, c2 = coef[:B], coef[B:].contiguous()
#             q1, l1 = c1[:, :3].contiguous(), c1[:, 3:].contiguous()

#             base, scale = _base_grid(H, W, device)
#             iters = fine_iters if (lvl == 0 and fine_iters is not None) else n_iters
#             for _ in range(iters):
#                 flow = _lk_step(flow, q1, l1, c2, base, scale, win_size)
#     return flow


def farneback_flow(
    prev_batch: torch.Tensor,
    cur_batch: torch.Tensor,
    poly_filters: torch.Tensor,
    win_size: int = 25,
    num_levels: int = 5,
    pyr_scale: float = 0.5,
    n_iters: int = 5,
    fine_iters: Optional[int] = None,
    init_flow: Optional[torch.Tensor] = None,
    enable_grad: bool = False,
    motion_model: str = "translation",
    return_grad: bool = False,
):
    """
    Compute Farneback optical flow between two batches of grayscale images.
    Each frame in the prev batch must have its corresponding (next) frame in the cur batch.

    Arguments
    ==========
    prev_batch: (B,1,H,W) float32 tensor on the 0..255 scale, previous frames.
    cur_batch: (B,1,H,W) float32 tensor on the 0..255 scale, current frames.
    poly_filters: (5,1,2n+1,2n+1) float32 tensor, polynomial expansion filters.
    win_size: int, window size for local averaging (must be odd).
    num_levels: int, number of coarser levels added to the full-resolution one (as in OpenCV).
    pyr_scale: float, pyramid scale factor between levels.
    n_iters: int, number of iterations at each pyramid level.
    fine_iters: Optional[int], number of iterations at the finest level (if None, uses n_iters).
    init_flow: Optional[torch.Tensor], initial flow estimate (B,2,H,W) at full resolution.

    Returns
    ==========
    flow: (B,2,H,W) float32 tensor representing the estimated optical flow from prev to cur.

    """

    if motion_model not in ("translation", "affine"):
        raise ValueError("motion_model must be 'translation' or 'affine'")
    if return_grad and (motion_model != "affine" or (fine_iters is not None and fine_iters < 1)):
        raise ValueError("return_grad needs motion_model='affine' and at least one finest-level iteration")
    B, _, H0, W0 = prev_batch.shape
    device = prev_batch.device
    win_size = int(win_size) | 1
    pad_poly = poly_filters.shape[-1] // 2

    with torch.set_grad_enabled(enable_grad), _cudnn_ctx(device):
        pyr_sigma = 0.5 * (1.0 / pyr_scale - 1.0)
        pyr_rad = max(1, int(round(2.5 * pyr_sigma)))
        px = torch.arange(-pyr_rad, pyr_rad + 1, dtype=torch.float32, device=device)
        pg = torch.exp(-(px ** 2) / (2.0 * max(pyr_sigma, 1e-3) ** 2))
        pg = pg / pg.sum()
        pyr_kx, pyr_ky = pg.view(1, 1, 1, -1), pg.view(1, 1, -1, 1)

        pyr = [torch.cat([prev_batch, cur_batch], dim=0)]  # prev and cur as one 2B batch
        scale = 1.0
        for _ in range(num_levels):
            scale *= pyr_scale
            if min(H0, W0) * scale < 32:  # OpenCV's minimum level size
                break
            h, w = int(round(H0 * scale)), int(round(W0 * scale))
            blur = F.conv2d(F.pad(pyr[-1], (pyr_rad,) * 4, mode="replicate"), pyr_kx)
            blur = F.conv2d(blur, pyr_ky)
            pyr.append(F.interpolate(blur, size=(h, w), mode="bilinear", align_corners=False))

        flow = None
        for lvl in reversed(range(len(pyr))):
            img = pyr[lvl]
            H, W = img.shape[2:]

            if flow is None:
                if init_flow is None:
                    flow = torch.zeros((B, 2, H, W), dtype=torch.float32, device=device)
                else:
                    flow = F.interpolate(init_flow.to(torch.float32), size=(H, W), mode="area")
                    flow = flow * flow.new_tensor([W / W0, H / H0]).view(1, 2, 1, 1)
            else:
                sy, sx = H / flow.shape[2], W / flow.shape[3]
                flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False)
                flow = flow * flow.new_tensor([sx, sy]).view(1, 2, 1, 1)

            coef = F.conv2d(F.pad(img, (pad_poly,) * 4, mode="replicate"), poly_filters)  # (2B,5,H,W)
            c1, c2 = coef[:B], coef[B:].contiguous()
            q1, l1 = c1[:, :3].contiguous(), c1[:, 3:].contiguous()

            base, scale = _base_grid(H, W, device)
            iters = fine_iters if (lvl == 0 and fine_iters is not None) else n_iters
            for i in range(iters):
                if return_grad and lvl == 0 and i == iters - 1:
                    flow, grad = _lk_step(flow, q1, l1, c2, base, scale, win_size, motion_model, return_grad=True)
                else:
                    flow = _lk_step(flow, q1, l1, c2, base, scale, win_size, motion_model)
    return (flow, grad) if return_grad else flow
