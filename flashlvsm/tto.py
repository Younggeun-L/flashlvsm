"""Optional test-time optimization (paper App. "Optional Test-Time Optimization with Joint
Encoding"), restricted to the setting the paper reports:

    method        LoRA on the frozen renderer (rlora); encoder, renderer weights and the
                  cached source tokens stay frozen
    adapters      rank 8, alpha 8 on q_proj, k_proj, v_proj, proj, fc1, fc2 (90 Linear,
                  1.51M parameters); B = 0 at init, so step 0 is the untouched renderer
    step          hold out 2 random context views; for each, view selection picks 8 of
                  the remaining views from the input cameras, render the held-out pose,
                  loss = L1 + 0.2 (1 - SSIM) + 0.1 LPIPS against the held-out image
    deployed path the same view selection, 50% pruning before block 2, and FP8 renderer
                  as a fake quant with a straight-through estimator (block 0 in BF16)
    optimizer     Adam, lr 1e-4, cosine to 5e-6
    steps         500 / 1000 / 1500 / 2000 at 32 / 64 / 128 / 256 views (256x256 model);
                  500 / 1000 / 1500 / 1500 for the 512x512 model
    evaluation    native FP8 (torch._scaled_mm) with the adapters applied unmerged

Ported from the paper's TTO code with unused experimental branches removed (token
quantization, virtual-camera teacher, geometry priors, feature residual); they were off
in the paper setting.
"""

import contextlib
import time
from types import SimpleNamespace

import numpy as np
import torch

from flashlvsm import lora
from flashlvsm.accel import KEEP_VIEWS, flash
from flashlvsm.metrics import _ssim, create_window
from flashlvsm.viewselect import gather_views

PAPER_STEPS = {32: 500, 64: 1000, 128: 1500, 256: 2000}          # 256x256 model
PAPER_STEPS_512 = {32: 500, 64: 1000, 128: 1500, 256: 1500}      # 512x512 model


def paper_steps(n_views, im_size=256):
    """TTO steps used in the paper for this view count and render size (500 otherwise)."""
    return (PAPER_STEPS_512 if im_size == 512 else PAPER_STEPS).get(n_views, 500)

PAPER = SimpleNamespace(
    keep=KEEP_VIEWS, lr=1e-4, n_holdout=2, w_ssim=0.2, w_lpips=0.1,
    lora_rank=8, lora_alpha=8.0,
    lora_targets=("q_proj", "k_proj", "v_proj", "proj", "fc1", "fc2"),
    seed=0, log_every=250,
)

_WINDOW, _LPIPS = {}, {}


def lpips_net(device):
    key = str(device)
    if key not in _LPIPS:
        import lpips as lpips_lib
        net = lpips_lib.LPIPS(net="vgg").to(device).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        _LPIPS[key] = net
    return _LPIPS[key]


def image_loss(pred, gt, w_ssim=0.2, w_lpips=0.0):
    """pred, gt: (1, 3, H, W) in [0, 1]. Differentiable."""
    key = (pred.device, pred.dtype)
    if key not in _WINDOW:
        _WINDOW[key] = create_window(11, 3).to(device=pred.device, dtype=pred.dtype)
    l1 = (pred - gt).abs().mean()
    loss = l1 + w_ssim * (1.0 - _ssim(pred, gt, _WINDOW[key], 11, 3))
    if w_lpips > 0:
        loss = loss + w_lpips * lpips_net(pred.device)(pred * 2 - 1, gt * 2 - 1).mean()
    return loss, l1.detach()


def tto_scene(rend, S0, P, scene, vs, steps, cfg=PAPER, snap_at=(), log=print):
    """Optimize fresh LoRA adapters for one scene. S0: (V*P, C) jointly encoded context
    tokens, vs: CameraViewSelect over the context cameras.
    Returns (lstate, {step: adapter snapshot})."""
    dev = S0.device
    V, C = scene.num_cond, S0.shape[-1]
    # adapters are re-initialized per scene, before anything else touches the renderer
    lstate = lora.init_state(rend, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets,
                             device=dev)
    opt = torch.optim.Adam([dict(params=lora.params(lstate), lr=cfg.lr)])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=cfg.lr * 0.05)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    snap_at = set(snap_at) | {steps}
    snaps = {}
    t0 = time.time()
    # deployed arithmetic during training: pruning + fake-quant FP8, adapters on top
    with flash(rend, P, cfg.keep, fp8_mode="fake", hw=scene.hw, device=dev), \
            lora.apply(rend, lstate):
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loo_l1 = 0.0
            hold = torch.randperm(V, generator=g)[:cfg.n_holdout].to(dev)
            allowed = torch.ones(V, dtype=torch.bool, device=dev)
            allowed[hold] = False                  # held-out views cannot be selected
            for j in hold.tolist():
                vid = vs.pick(scene.c2w[j:j + 1], cfg.keep, allowed,
                              n_allowed=V - int(hold.numel()))[0]
                Z = gather_views(S0, vid, V, P, C)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = rend(Z.to(torch.bfloat16), scene.rays(j)).float().clamp(0, 1)
                loss, l1 = image_loss(pred[:, 0], scene.gt(j)[:, 0].float(),
                                      cfg.w_ssim, cfg.w_lpips)
                (loss / cfg.n_holdout).backward()
                loo_l1 += float(l1) / cfg.n_holdout
            opt.step()
            sched.step()
            if step + 1 in snap_at:
                snaps[step + 1] = lora.snapshot(lstate)
            if log and (step % cfg.log_every == 0 or step == steps - 1):
                log(f"    step {step:5d}  LOO L1 {loo_l1:.4f}  {time.time() - t0:6.0f}s")
    return lstate, snaps


@torch.no_grad()
def evaluate_joint(rend, S0, P, scene, vs, mc, keep=KEEP_VIEWS, dense=False):
    """Per-target metrics with view selection (or every context view when dense).
    Wrap the call in flash(...) / lora.apply(...) for the PQ / TTO variants. The render
    runs under BF16 autocast; metrics are computed in FP32."""
    V, C = scene.num_cond, S0.shape[-1]
    out = {"psnr": [], "ssim": [], "lpips": []}
    vid = None if dense else vs.pick(scene.tgt_c2w, keep)
    for t in range(scene.n_target):
        i = scene.num_cond + t
        Z = S0[None] if dense else gather_views(S0, vid[t], V, P, C)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = rend(Z.to(torch.bfloat16), scene.rays(i)).float().clamp(0, 1)
        m = mc.compute_all(pred[0, 0], scene.gt(i)[0, 0].float())
        for k in out:
            out[k].append(m[k])
    return {k: float(np.mean(v)) for k, v in out.items()}


@contextlib.contextmanager
def deployed(rend, P, hw, lstate=None, ab=None, keep=KEEP_VIEWS, device="cuda"):
    """Evaluation arithmetic: pruning + native FP8, adapters (if any) applied unmerged."""
    with flash(rend, P, keep, fp8_mode="native", hw=hw, device=device), \
            lora.apply(rend, lstate, ab):
        yield
