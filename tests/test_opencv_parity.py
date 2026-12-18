
import numpy as np
import pytest
import torch

from PytorchFarneback import TorchFarneback, calcOpticalFlowFarneback, poly_expansion_kernels

cv2 = pytest.importorskip("cv2")
H, W, M = 200, 280, 40


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.standard_normal((H + 2 * M, W + 2 * M)).astype(np.float32), (0, 0), 3.0)
    return (t - t.min()) / (t.max() - t.min()) * 255


def _pair(fx, fy):
    tex = _texture()
    yy, xx = np.mgrid[0:H + 2 * M, 0:W + 2 * M].astype(np.float32)
    f2 = cv2.remap(tex, xx - fx(xx, yy), yy - fy(xx, yy), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    c = (slice(M, M + H), slice(M, M + W))
    gt = np.stack([fx(xx, yy)[c], fy(xx, yy)[c]], -1)
    return tex[c].astype(np.uint8), f2[c].astype(np.uint8), gt


FIELDS = {
    "const": (lambda x, y: np.full_like(x, 2.3), lambda x, y: np.full_like(x, -1.7)),
    "smooth": (lambda x, y: 3 * np.sin(x / 60) + 1, lambda x, y: 2 * np.cos(y / 50) - 0.5),
}


@pytest.mark.parametrize("name", FIELDS)
def test_matches_opencv(name):
    a, b, gt = _pair(*FIELDS[name])
    ref = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 5, 25, 5, 5, 1.2, 0)
    out = calcOpticalFlowFarneback(a, b, None, 0.5, 5, 25, 5, 5, 1.2, 0, device="cpu")
    s = (slice(30, -30), slice(30, -30))
    assert out.shape == ref.shape == (H, W, 2)
    assert np.linalg.norm(out[s] - ref[s], axis=-1).mean() < 0.05
    assert np.linalg.norm(out[s] - gt[s], axis=-1).mean() < 0.25

def test_differentiable_grad_flow():
    a, b, _ = _pair(*FIELDS["smooth"])
    ta = torch.from_numpy(a).float().requires_grad_(True)
    tb = torch.from_numpy(b).float().requires_grad_(True)

    est = TorchFarneback(device="cpu")
    flow = est.calc(ta, tb, enable_grad=True)
    loss = flow.pow(2).mean()
    loss.backward()

    assert ta.grad is not None and torch.isfinite(ta.grad).all()
    assert tb.grad is not None and torch.isfinite(tb.grad).all()
    assert ta.grad.abs().sum() > 0


def test_batch_equals_single_and_torch_layout():
    a, b, _ = _pair(*FIELDS["smooth"])
    est = TorchFarneback(device="cpu")
    single = est.calc(a, b)
    batch = est.calc(np.stack([a, a]), np.stack([b, b]))
    assert batch.shape == (2, H, W, 2)
    np.testing.assert_allclose(batch[1], single, atol=1e-4)
    t = est.calc(torch.from_numpy(a), torch.from_numpy(b))
    assert t.shape == (2, H, W)
    np.testing.assert_allclose(t.permute(1, 2, 0).numpy(), single, atol=1e-4)

def _localized_elastic_deform_pair(
    h: int = 200,
    w: int = 280,
    patch_shift: tuple[float, float] = (2.2, -2.0),
    patch_strain: tuple[float, float] = (-0.015, 0.015),
    seed: int = 42,
):
    """
    Synthesizes two frames with a localized, non-rigidly deforming textured region
    (translation + axial strain) over a stationary background, overlaid with faint
    semi-transparent foreground motion streaks.
    """
    rng = np.random.default_rng(seed)
    M = 30
    yy, xx = np.mgrid[0:h + 2 * M, 0:w + 2 * M].astype(np.float32)

    # Multi-scale background texture
    fine_tex = cv2.GaussianBlur(
        rng.standard_normal((h + 2 * M, w + 2 * M)).astype(np.float32),
        (0, 0), sigmaX=2.2, sigmaY=0.9,
    )
    coarse_tex = cv2.GaussianBlur(
        rng.standard_normal((h + 2 * M, w + 2 * M)).astype(np.float32),
        (0, 0), sigmaX=9.0, sigmaY=9.0,
    )
    tex = 0.65 * (fine_tex / fine_tex.std()) + 0.35 * (coarse_tex / coarse_tex.std())
    tex = np.clip(tex * 24.0 + 135.0, 20, 235)

    # High-contrast point landmarks embedded in the deforming region
    cx, cy = M + 0.32 * w, M + 0.52 * h
    for row in range(-2, 3):
        for col in range(-3, 3):
            lx = cx + col * 14.0 + row * 3.0 + rng.normal(0, 1.0)
            ly = cy + row * 15.0 - col * 2.0 + rng.normal(0, 1.0)
            cv2.circle(tex, (int(round(lx)), int(round(ly))), radius=2, color=55.0, thickness=-1, lineType=cv2.LINE_AA)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.8)

    # Smooth Gaussian spatial envelope for localized non-rigid motion
    rx, ry = 0.24 * w, 0.34 * h
    region_weight = np.exp(-0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)).astype(np.float32)

    dx0, dy0 = patch_shift
    exx, eyy = patch_strain
    u_full = region_weight * (dx0 + exx * (xx - cx))
    v_full = region_weight * (dy0 + eyy * (yy - cy))

    f1_full = cv2.remap(
        tex,
        xx - u_full,
        yy - v_full,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )

    c = (slice(M, M + h), slice(M, M + w))
    f0 = tex[c]
    f1 = f1_full[c]
    gt_flow = np.stack([u_full[c], v_full[c]], axis=-1)
    region_roi = region_weight[c] > 0.5

    # Semi-transparent defocused foreground streaks (independent motion distractor)
    def foreground_streaks(angle_offset: float):
        haze = np.zeros((h, w), dtype=np.float32)
        for k in range(8):
            th = -0.35 + k * 0.11 + angle_offset
            x0, y0 = 0.25 * w, (0.28 + k * 0.06) * h
            x1 = x0 + 0.65 * w * np.cos(th)
            y1 = y0 + 0.65 * w * np.sin(th)
            cv2.line(haze, (int(x0), int(y0)), (int(x1), int(y1)), color=1.0, thickness=2, lineType=cv2.LINE_AA)
        return cv2.GaussianBlur(haze, (0, 0), 2.5) * 0.14

    f0 = np.clip(f0 * (1.0 - foreground_streaks(0.0)), 0, 255).astype(np.uint8)
    f1 = np.clip(f1 * (1.0 - foreground_streaks(0.18)), 0, 255).astype(np.uint8)

    return f0, f1, gt_flow, region_roi


def test_localized_elastic_deformation_with_distractor():
    f0, f1, gt_flow, region_roi = _localized_elastic_deform_pair()
    flags = 0
    ref = cv2.calcOpticalFlowFarneback(f0, f1, None, 0.5, 4, 25, 4, 5, 1.2, flags)
    out = calcOpticalFlowFarneback(f0, f1, None, 0.5, 4, 25, 4, 5, 1.2, flags, device="cpu")

    # Full-frame parity with OpenCV
    epe_opencv = np.linalg.norm(out - ref, axis=-1)
    assert epe_opencv.mean() < 0.05
    assert np.percentile(epe_opencv, 99) < 0.20

    # Ground-truth accuracy inside the deforming ROI
    epe_gt_roi = np.linalg.norm(out[region_roi] - gt_flow[region_roi], axis=-1)
    assert epe_gt_roi.mean() < 0.20

    # Mean ROI displacement vector accuracy
    np.testing.assert_allclose(out[region_roi].mean(axis=0), gt_flow[region_roi].mean(axis=0), atol=0.12)


@pytest.mark.parametrize("levels", [0, 3])
def test_levels_and_large_motion_match_opencv(levels):
    """A large shift needs every pyramid level; levels=0 means full resolution only."""
    rng = np.random.default_rng(1)
    h, w, m = 480, 640, 40
    tex = cv2.GaussianBlur(rng.standard_normal((h + 2 * m, w + 2 * m)).astype(np.float32), (0, 0), 3.0)
    tex = ((tex - tex.min()) / (tex.max() - tex.min()) * 255).astype(np.uint8)
    dx, dy = (15, -10) if levels else (2, -1)
    a = tex[m:m + h, m:m + w]
    b = tex[m - dy:m - dy + h, m - dx:m - dx + w]  # content moves by (dx, dy)
    args = (None, 0.5, levels, 25, 5, 5, 1.2, 0)

    ref = cv2.calcOpticalFlowFarneback(a, b, *args)
    out = calcOpticalFlowFarneback(a, b, *args, device="cpu")
    s = (slice(30, -30), slice(30, -30))
    assert np.linalg.norm(out[s] - ref[s], axis=-1).mean() < 0.05


@pytest.mark.parametrize("poly_n", [5, 7])
def test_poly_n_is_half_size(poly_n):
    filters = poly_expansion_kernels(poly_n, 1.2, torch.device("cpu"))
    assert filters.shape == (5, 1, 2 * poly_n + 1, 2 * poly_n + 1)


def test_affine_model_beats_translation_on_stretch():
    rng = np.random.default_rng(0)
    h = w = 160
    tex = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.0)
    a = (tex - tex.mean()) / tex.std() * 40 + 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # b samples a at (x - u, y - v) with u = 0.05 * x_b, so the true flow at x_a is u = x_a * 0.05 / 0.95
    b = cv2.remap(a, xx * 0.95 + 4, yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    gt = np.stack([(xx - 4) / 0.95 - xx, np.zeros_like(yy)], axis=-1)

    def err(model):
        out = TorchFarneback(levels=2, device="cpu", motion_model=model).calc(a, b)
        return np.linalg.norm(out - gt, axis=-1)[30:-30, 30:-30].mean()

    assert err("affine") < 0.5 * err("translation")


def test_affine_model_is_differentiable():
    a = (torch.rand(1, 1, 64, 64) * 255).requires_grad_()
    of = TorchFarneback(levels=1, iterations=2, device="cpu", motion_model="affine")
    of.calc(a, a.detach().roll(1, -1), enable_grad=True).sum().backward()
    assert torch.isfinite(a.grad).all()


def test_affine_gradients_recover_stretch():
    rng = np.random.default_rng(0)
    h = w = 160
    tex = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.0)
    a = (tex - tex.mean()) / tex.std() * 40 + 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    b = cv2.remap(a, xx * 0.95 + 4, yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    flow, grad = TorchFarneback(levels=2, device="cpu", motion_model="affine", return_grad=True).calc(a, b)
    assert flow.shape == (h, w, 2) and grad.shape == (h, w, 4)
    mean = grad[30:-30, 30:-30].mean(axis=(0, 1))  # du/dx, du/dy, dv/dx, dv/dy
    np.testing.assert_allclose(mean, [0.05 / 0.95, 0, 0, 0], atol=0.005)
