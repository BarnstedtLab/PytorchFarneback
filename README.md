# torchfarneback

Batched Farneback optical flow in PyTorch (CUDA / Apple MPS / CPU) with an OpenCV-like API.

```python
import cv2
from torchfarneback import TorchFarneback, calcOpticalFlowFarneback

# 1) cv2 drop-in (same argument order, returns numpy (H, W, 2))
flow = calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 5, 25, 5, 5, 1.2, 0)

# 2) reusable, batched estimator (poly filters are built once)
of = TorchFarneback(winsize=25, levels=5, iterations=5, device="auto", fine_iterations=2)
flow  = of.calc(prev_gray, next_gray)             # (H, W) -> (H, W, 2)
flows = of.calc(prev_stack, next_stack)           # (B, H, W) -> (B, H, W, 2)
flows_t = of.calc(torch_prev, torch_next)         # torch in -> torch out (B, 2, H, W), stays on device
```

Inputs are grayscale, uint8 or float on the 0..255 scale. Not supported: `OPTFLOW_FARNEBACK_GAUSSIAN`.

## Install
Install the PyTorch build you need first (see pytorch.org), then:
```
pip install .            # or: pip install -e ".[test]"
pytest
```
Video decoding is deliberately **not** part of this package; use OpenCV, PyAV, decord, ... in your own code.
