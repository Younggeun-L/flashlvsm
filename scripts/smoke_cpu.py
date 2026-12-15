"""CPU-only checks (no GPU, no dataset).

  1. the FlashLVSM weights (Hub or --weights) build the full model with a strict load
  2. camera view selection vs the old Plücker-ray selection on a synthetic trajectory
  3. grouping: every view placed, groups of exactly K, duplicate counts
  4. renderer with pruning (token counts) + fake-quant FP8 (75 Linear) + a few LoRA TTO
     steps on random tokens (renderer runs in CPU BF16 autocast)
  5. (--im-size 512) one full-size 512x512 render with pruning + fake-quant FP8
  6. (--encoder) DA3 joint encoding of two random views

    python scripts/smoke_cpu.py [--im-size 512] [--encoder]
"""

import argparse
import contextlib
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from _common import ROOT  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# the model code calls torch.amp.autocast("cuda", ...); on a CPU-only box that only
# warns. Everything below runs under CPU BF16 autocast instead.
import warnings  # noqa: E402
warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
warnings.filterwarnings("ignore", message=".*device_type of 'cuda'.*")


def trajectory(n, seed=0):
    """A smooth forward-facing walk with some yaw, OpenCV c2w (x right, y down, z fwd)."""
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, n)
    pos = torch.stack([torch.sin(2 * math.pi * t) * 2, 0.1 * torch.randn(n, generator=g),
                       4 * t], -1)
    c2w = torch.eye(4).repeat(n, 1, 1)
    for i in range(n):
        yaw = 0.6 * math.sin(2 * math.pi * t[i]) + 0.05 * float(torch.randn(1, generator=g))
        R = torch.tensor([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0],
                          [-math.sin(yaw), 0, math.cos(yaw)]])
        c2w[i, :3, :3], c2w[i, :3, 3] = R, pos[i]
    return c2w


def old_plucker_geometry(plucker, stride=8, ridge=1e-6):
    """The paper code's Plücker-ray camera recovery (plucker_camera_geometry), for comparison."""
    import einops
    p = plucker[..., ::stride, ::stride].float()
    m, d = p[:, :, :3], p[:, :, 3:]
    n = d.norm(dim=2, keepdim=True).clamp_min(1e-6)
    d, m = d / n, m / n
    o = torch.cross(d, m, dim=2)
    d = einops.rearrange(d, "b v c h w -> b v (h w) c")
    o = einops.rearrange(o, "b v c h w -> b v (h w) c")
    P = d.shape[2]
    eye = torch.eye(3, dtype=d.dtype)
    A = P * eye - torch.einsum("bvpi,bvpj->bvij", d, d) + (ridge * P) * eye
    return torch.linalg.solve(A, o.sum(dim=2)), F.normalize(d.mean(dim=2), dim=-1)


def check_viewselect():
    from data.camera_utils import compute_plucker_rays
    from flashlvsm.viewselect import CameraViewSelect
    V, T = 64, 40
    c2w = trajectory(V + T)
    K = torch.tensor([[230., 0, 128], [0, 230., 128], [0, 0, 1]]).repeat(V + T, 1, 1)
    rays = compute_plucker_rays(c2w, K, (256, 256))[None]
    vs = CameraViewSelect(c2w[:V])
    new = vs.pick(c2w[V:], 8)
    Cs, ds = old_plucker_geometry(rays[:, :V])
    Ct, dt = old_plucker_geometry(rays[:, V:])
    scale = torch.cdist(Cs, Cs).mean()
    s_old = (dt[0] @ ds[0].T).relu() * torch.exp(-torch.cdist(Ct, Cs)[0] / (0.5 * scale))
    old = s_old.topk(8, -1).indices.sort(-1).values
    same = (new == old).all(-1).float().mean().item()
    overlap = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(new, old)) / new.numel()
    cerr = (Cs[0] - c2w[:V, :3, 3]).norm(dim=-1).max().item()
    print(f"[2] view selection: center error vs Plücker recovery {cerr:.2e}; "
          f"identical 8-view sets {same:.0%} of targets, view overlap {overlap:.1%}")


def check_grouping():
    from flashlvsm.grouped import GroupedBank
    for V in (32, 64, 128, 256):
        c2w = trajectory(V, seed=V)
        K = torch.eye(3).repeat(V, 1, 1)
        b = GroupedBank(c2w, K, 6)
        flat = b.groups.flatten().tolist()
        assert sorted(set(flat)) == list(range(V)) and b.groups.shape[1] == 6
        assert all(float((lc[0] - torch.eye(4)).abs().max()) < 2e-5 for lc in b.local_c2w)
        print(f"[3] grouping {V:3d} views -> {b.n_groups:2d} groups of 6, "
              f"{len(flat) - V} duplicated, {b.grouping_seconds * 1e3:.0f} ms")


def check_renderer(rend):
    from types import SimpleNamespace
    from flashlvsm.accel import flash, N_FP8
    from flashlvsm.quant_renderer import QuantLinear
    from flashlvsm.tto import PAPER, tto_scene
    from flashlvsm.viewselect import CameraViewSelect, gather_views

    P, keep, hw, V = 144, 8, (64, 64), 12        # small token grid so the CPU run is quick
    c2w = trajectory(V + 1)
    K = torch.tensor([[60., 0, 32], [0, 60., 32], [0, 0, 1]]).repeat(V + 1, 1, 1)
    from flashlvsm.scene import Scene
    sc = Scene("synthetic", torch.rand(V + 1, 3, *hw), c2w, K, V, device="cpu")
    S0 = torch.randn(V * P, 768) * 0.5
    vs = CameraViewSelect(sc.src_c2w)
    report = []
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        Z = gather_views(S0, vs.pick(sc.tgt_c2w, keep)[0], V, P, 768).to(torch.bfloat16)
        base = rend(Z, sc.rays(V)).float()
        with flash(rend, P, keep, fp8_mode="fake", hw=hw, device="cpu", report=report):
            nq = sum(isinstance(m, QuantLinear) for m in rend.modules())
            pq = rend(Z, sc.rays(V)).float()
    assert nq == N_FP8, nq
    assert set(report) == {(keep * P, keep * P // 2)}, set(report)
    assert not any(isinstance(m, QuantLinear) for m in rend.modules())
    print(f"[4] renderer: out {tuple(base.shape)}, pruning {report[0][0]} -> {report[0][1]} "
          f"tokens before block 2, {nq} Linear fake-FP8 (block 0 BF16), "
          f"|PQ - BF16| mean {float((pq - base).abs().mean()):.4f}")
    cfg = SimpleNamespace(**{**vars(PAPER), "w_lpips": 0.0, "log_every": 1})
    t0 = time.time()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lstate, snaps = tto_scene(rend, S0, P, sc, vs, 3, cfg, log=lambda s: print("   ", s))
    nB = sum(float(B.abs().sum()) > 0 for _, B in snaps[3].values())
    from flashlvsm import lora
    print(f"[4] TTO: {len(lstate['ab'])} adapted Linear, {lora.n_params(lstate) / 1e6:.3f}M "
          f"params (rank 8), {nB} B matrices moved after 3 steps, {time.time() - t0:.0f}s "
          f"(LPIPS term off on CPU)")
    assert not any(isinstance(m, (QuantLinear, lora._LoRAWrap)) for m in rend.modules())


def check_full_size(rend, size):
    """One render at the real token counts: 8 x 1296 source tokens, (size / 8)^2 target tokens."""
    from flashlvsm.accel import flash, N_FP8
    from flashlvsm.quant_renderer import QuantLinear
    from flashlvsm.scene import Scene
    from flashlvsm.viewselect import CameraViewSelect, gather_views
    P, keep, V = 1296, 8, 12
    c2w = trajectory(V + 1)
    f = 0.9 * size
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]]).repeat(V + 1, 1, 1)
    sc = Scene("synthetic", torch.rand(V + 1, 3, size, size), c2w, K, V, device="cpu")
    S0 = torch.randn(V * P, 768) * 0.5
    vs = CameraViewSelect(sc.src_c2w)
    report = []
    t0 = time.time()
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        Z = gather_views(S0, vs.pick(sc.tgt_c2w, keep)[0], V, P, 768).to(torch.bfloat16)
        with flash(rend, P, keep, fp8_mode="fake", hw=sc.hw, device="cpu", report=report):
            nq = sum(isinstance(m, QuantLinear) for m in rend.modules())
            out = rend(Z, sc.rays(V)).float()
    assert tuple(out.shape) == (1, 1, 3, size, size), tuple(out.shape)
    assert nq == N_FP8, nq
    assert set(report) == {(keep * P, keep * P // 2)}, set(report)
    assert bool(torch.isfinite(out).all())
    print(f"[5] full size: out {tuple(out.shape)}, {(size // 8) ** 2} target tokens, pruning "
          f"{report[0][0]} -> {report[0][1]}, {nq} Linear fake-FP8, {time.time() - t0:.0f}s on CPU")


def check_encoder(model, size):
    from flashlvsm.model import encode
    c2w = trajectory(2)
    f = 0.9 * size
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]]).repeat(2, 1, 1)
    t0 = time.time()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z, P = encode(model, torch.rand(2, 3, size, size), torch.linalg.inv(c2w), K)
    assert P == 1296, P
    print(f"[6] DA3 encoder: tokens {tuple(z.shape)}, P = {P}, {time.time() - t0:.0f}s on CPU")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="local .safetensors/.pt; default = download from the Hub")
    ap.add_argument("--im-size", type=int, default=256, choices=[256, 512],
                    help="which released checkpoint to check")
    ap.add_argument("--encoder", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(min(16, os.cpu_count()))
    from flashlvsm.model import build_model, load_weights
    sd, cfg = load_weights(args.weights, args.im_size)
    print(f"[1] weights: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f}M "
          f"params, keys {sorted({k.split('.')[0] for k in sd})}, config {cfg}")
    del sd
    model, rend = build_model(args.weights, device="cpu", with_encoder=True, im_size=args.im_size)
    print("[1] strict load OK: encoder "
          f"{sum(p.numel() for p in model.reconstructor.parameters()) / 1e6:.1f}M, renderer "
          f"{sum(p.numel() for p in rend.parameters()) / 1e6:.1f}M params, "
          f"{len(rend.renderer_core.renderer_blocks)} blocks")
    check_viewselect()
    check_grouping()
    check_renderer(rend)
    if args.im_size != 256:
        check_full_size(rend, args.im_size)
    if args.encoder:
        check_encoder(model, args.im_size)
    print("all CPU checks passed")


if __name__ == "__main__":
    main()
