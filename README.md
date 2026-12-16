
# PytorchFarneback

Batched, fully differentiable Farnebäck optical flow implementation in PyTorch (CUDA / Apple MPS / CPU) with an OpenCV-like API.

```python
from PytorchFarneback import TorchFarneback, calcOpticalFlowFarneback

# 1) cv2 drop-in (same argument order, returns numpy (H, W, 2))
flow = calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 5, 25, 5, 5, 1.2, 0)

# 2) reusable, batched estimator (poly filters are built once)
of = TorchFarneback(winsize=25, levels=5, iterations=5, device="auto", fine_iterations=2)
flow  = of.calc(prev_gray, next_gray)                          # (H, W) -> (H, W, 2)
flows = of.calc(prev_stack, next_stack)                        # (B, H, W) -> (B, H, W, 2)
flows_t = of.calc(torch_prev, torch_next)                      # torch in -> torch out (B, 2, H, W), stays on device
flows_grad = of.calc(torch_prev, torch_next, enable_grad=True) # differentiable wrt input tensors (autograd-compatible)
````
### Notes on differentiable optical flow
Because the entire pyramid, polynomial expansion, and iterative solver are implemented with native differentiable PyTorch ops (`enable_grad=True`), you can backpropagate directly through the flow field into upstream models or parameters.
Use cases might include:
- **Upstream network supervision:** Train neural networks using motion/flow consistency losses without needing a heavy neural optical-flow backbone such as RAFT with sufficient accuracy.
- **Differentiable physics & registration:** Optimize parameterized warps, biomechanical tissue models, or non-rigid alignment fields by matching rendered frames against observed video flow.
- **End-to-end video pipelines:** Use classical dense motion features inside PyTorch training loops without breaking the computation graph or transferring tensors to CPU/OpenCV.

## Benchmarks

### Methodology & Hardware
* **Baseline:** OpenCV's Farnebäck optical flow implementation with CUDA support (compiled on the machine directly).
* **Dataset:** Synthetic video data with known ground truth displacement fields.
* **Hardware:** NVIDIA A100 GPU slice (14 SMs, 10 GB VRAM).

---

### Runtime Performance
Execution time evaluated across batch sizes (baseline: `640x480`):

<img width="2250" height="1200" alt="benchmark_runtime_resolution_640x480_bkrnd" src="https://github.com/user-attachments/assets/84e2f35c-bb37-4685-adcd-41628887314d" />

---

<img width="800" height="192" alt="farneback_gif" src="https://github.com/user-attachments/assets/3d2408cd-8db8-4c55-8410-d9ea8239503c" />


### Accuracy (Endpoint Error)
Accuracy is measured using **Endpoint Error (EPE)**—the Euclidean distance between the ground truth displacement vector and the estimated displacement vector.
Directional accuracy is measured using Angular Error (AE)—the 3D spatiotemporal angle between the ground truth flow vector $(u_{\text{gt}}, v_{\text{gt}}, 1)$ and the estimated flow vector $(u, v, 1)$ 

#### Multi-Frame Sequence Comparison
<img width="2354" height="951" alt="output" src="https://github.com/user-attachments/assets/1df1c22d-af19-490a-b312-d48770bb2d0e" />

#### Single-Frame Comparison
<img width="4800" height="1140" alt="benchmark_precision_epe_farneback_singleframe_bkrnd" src="https://github.com/user-attachments/assets/4a25526a-ada2-426e-a625-10d35d2921ef" />




