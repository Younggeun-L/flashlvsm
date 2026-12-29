"""CPU-only checks (no GPU, no dataset).

  1. the FlashLVSM weights (Hub or --weights) build the full model with a strict load
  2. grouping and group selection on a synthetic trajectory
  3. renderer on one group of random tokens with pruning (token counts) + fake-quant FP8
     (75 Linear), in CPU BF16 autocast
  4. (--im-size 512) one full-size 512x512 render with pruning + fake-quant FP8
  5. (--encoder) DA3 encoding of one group of random views

    python scripts/smoke_cpu.py [--im-size 512] [--encoder]
"""

import argparse
import math
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from _common import ROOT  # noqa: E402

import torch  # noqa: E402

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


def cameras(n, size):
    c2w = trajectory(n)
    f = 0.9 * size
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]]).repeat(n, 1, 1)
    return c2w, K


def check_grouping():
    from flashlvsm.grouped import GroupedBank
    for V in (32, 64, 128, 256):
        c2w, K = cameras(V + 40, 256)
        bank = GroupedBank(c2w[:V], K[:V])
        assert bank.groups.shape == (math.ceil(V / 6), 6), bank.groups.shape
        assert set(bank.groups.flatten().tolist()) == set(range(V))
        assert all(len(set(g.tolist())) == 6 for g in bank.groups)
        choice = bank.select(c2w[V:])
        assert choice.shape == (40,) and int(choice.max()) < bank.n_groups
        # the first view of a group is its reference frame
        assert torch.allclose(bank.local_c2w[:, 0], torch.eye(4).expand(bank.n_groups, 4, 4), atol=1e-4)
        print(f"[2] grouping: {V} views -> {bank.n_groups} groups of 6 "
              f"({bank.groups.numel() - V} views used twice), 40 targets read "
              f"{choice.unique().numel()} groups, {bank.grouping_seconds * 1e3:.0f} ms")


def check_renderer(rend, tag, size, P):
    """One render from one group: 6 x P source tokens, pruned to 3 x P before block 2."""
    from flashlvsm.accel import flash, N_FP8
    from flashlvsm.grouped import GroupedBank
    from flashlvsm.quant_renderer import QuantLinear
    V, hw = 12, (size, size)
    c2w, K = cameras(V + 1, size)
    bank = GroupedBank(c2w[:V], K[:V])
    bank.features, bank.P = torch.randn(bank.n_groups, 6, P, 768) * 0.5, P
    gid = int(bank.select(c2w[V:])[0])
    rays = bank.target_rays(gid, c2w[V:], K[V:], hw)
    report = []
    t0 = time.time()
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        Z = bank.tokens(gid).to(torch.bfloat16)
        base = rend(Z, rays).float()
        with flash(rend, P, fp8_mode="fake", hw=hw, device="cpu", report=report):
            nq = sum(isinstance(m, QuantLinear) for m in rend.modules())
            pq = rend(Z, rays).float()
    assert tuple(pq.shape) == (1, 1, 3, size, size), tuple(pq.shape)
    assert nq == N_FP8, nq
    assert set(report) == {(6 * P, 3 * P)}, set(report)
    assert bool(torch.isfinite(pq).all())
    assert not any(isinstance(m, QuantLinear) for m in rend.modules())
    print(f"[{tag}] renderer: out {tuple(pq.shape)}, pruning {report[0][0]} -> {report[0][1]} "
          f"tokens before block 2, {nq} Linear fake-FP8 (block 0 BF16), "
          f"|PQ - BF16| mean {float((pq - base).abs().mean()):.4f}, {time.time() - t0:.0f}s on CPU")


def check_encoder(model, size):
    from flashlvsm.grouped import GroupedBank
    c2w, K = cameras(6, size)
    bank = GroupedBank(c2w, K)
    t0 = time.time()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bank.encode(model, torch.rand(6, 3, size, size), store_device="cpu")
    assert tuple(bank.features.shape) == (1, 6, 1296, 768), tuple(bank.features.shape)
    print(f"[5] DA3 encoder: one group -> tokens {tuple(bank.features.shape)}, "
          f"{time.time() - t0:.0f}s on CPU")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="local .safetensors/.pt; default = download from the Hub")
    ap.add_argument("--im-size", type=int, default=256, choices=[256, 512],
                    help="which released checkpoint to check")
    ap.add_argument("--patch-size", type=int, default=None, choices=[8, 16])
    ap.add_argument("--encoder", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(min(16, os.cpu_count()))
    from flashlvsm.model import build_model, load_weights
    sd, cfg = load_weights(args.weights, args.im_size)
    print(f"[1] weights: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f}M "
          f"params, keys {sorted({k.split('.')[0] for k in sd})}, config {cfg}")
    del sd
    model, rend = build_model(args.weights, device="cpu", with_encoder=True, im_size=args.im_size,
                              patch_size=args.patch_size)
    print("[1] strict load OK: encoder "
          f"{sum(p.numel() for p in model.reconstructor.parameters()) / 1e6:.1f}M, renderer "
          f"{sum(p.numel() for p in rend.parameters()) / 1e6:.1f}M params, "
          f"{len(rend.renderer_core.renderer_blocks)} blocks")
    check_grouping()
    check_renderer(rend, 3, 64, 144)             # small token grid so the CPU run is quick
    if args.im_size != 256:
        check_renderer(rend, 4, args.im_size, 1296)
    if args.encoder:
        check_encoder(model, args.im_size)
    print("all CPU checks passed")


if __name__ == "__main__":
    main()
