import numpy as np
import pytest
import torch

from torchfarneback import TorchFarneback, calcOpticalFlowFarneback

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
