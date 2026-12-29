"""Rendering speed with grouped source encoding (batch 1, CUDA-event timing, median).

One frame = group selection for the target (mean camera-center distance, argmin), the
target pose moved into that group's frame, its Plücker rays, and the renderer on the
group's K x 1296 tokens. The one-time source encoding is timed separately.

    python scripts/bench_speed.py --data-root $DATA \
        --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
        --scenes 4 --out results/speed_64v.json

Reported per scene, and as the median over scenes:
    grouped       BF16 renderer, eager and replayed from a CUDA graph
    pq            token pruning + native FP8 (torch._scaled_mm), eager and CUDA graph
Native FP8 needs an FP8 GPU (e.g. RTX 5090, H100/B200); --bf16-only skips pq.
"""

import argparse
import statistics
import time

from _common import ROOT, add_data_args, seed_all, write_json  # noqa: F401


def timed(fn, warm=5, rep=50):
    import torch
    for _ in range(warm):
        out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rep):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return out, statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--set-views", type=int, default=6, help="views per group (K)")
    ap.add_argument("--keep-ratio", type=float, default=0.5)
    ap.add_argument("--bf16-only", action="store_true", help="skip pq (GPUs without native FP8)")
    ap.set_defaults(scenes=4, max_targets=1)
    args = ap.parse_args()

    import torch
    from data.camera_utils import get_ray_dirs_global, get_ray_dirs_local, get_uv_hom
    from flashlvsm.accel import flash
    from flashlvsm.graphed import GraphedRenderer
    from flashlvsm.grouped import GroupedBank
    from flashlvsm.model import build_model
    from flashlvsm.scene import load_index, load_scene

    seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    S = args.im_size
    model, rend = build_model(args.weights, dev, im_size=S, patch_size=args.patch_size)
    uv = get_uv_hom((S, S)).to(dev)

    def rays_gpu(c2w, K):
        u = uv[None].expand(c2w.shape[0], *uv.shape).reshape(c2w.shape[0], -1, 3)
        d = get_ray_dirs_global(c2w, get_ray_dirs_local(u, K)).view(c2w.shape[0], S, S, 3)
        o = c2w[:, :3, 3][:, None, None, :].expand_as(d)
        return torch.cat([torch.cross(o, d, dim=-1), d], dim=-1).permute(0, 3, 1, 2).contiguous()

    rows = []
    for name, item in load_index(args.index, args.start_scene, args.scenes):
        ctx, tgt = item["context"], item["target"][:max(1, args.max_targets)]
        V = len(ctx)
        K_views = min(args.set_views, V)
        images, c2w, K = load_scene(args.data_root, name, ctx, tgt, S, args.image_dir)
        bank = GroupedBank(c2w[:V], K[:V], K_views)
        src = images[:V].to(dev)
        bank.encode(model, src, store_device=dev)                    # warm-up
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        bank.encode(model, src, store_device=dev)
        torch.cuda.synchronize()
        encode_s = time.perf_counter() - t0
        encode_peak = torch.cuda.max_memory_allocated()
        # deployed state: BF16 cache and the per-group frames on the GPU
        feats = bank.features.to(torch.bfloat16)
        groups = bank.groups.to(dev)
        anchor_inv = torch.stack([torch.linalg.inv(a.double()).float() for a in bank.anchors]).to(dev)
        scale = torch.stack([s.float() for s in bank.scales]).to(dev)
        centers = bank.src_c2w[:, :3, 3].to(dev)
        tc2w, tK = c2w[V:].to(dev), K[V:].to(dev)
        n_src = K_views * bank.P

        def select(t):
            g = torch.cdist(tc2w[t:t + 1, :3, 3], centers)[:, groups].mean(-1).argmin(-1)
            local = anchor_inv[g] @ tc2w[t:t + 1]
            local[:, :3, 3] = local[:, :3, 3] / scale[g][:, None]
            return feats[g].flatten(1, 2), rays_gpu(local, tK[t:t + 1])[:, None]

        def frame(r):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return r(*select(0))

        def measure(tag):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _, eager = timed(lambda: frame(rend))
            peak = torch.cuda.max_memory_allocated()
            graph = GraphedRenderer(rend, n_src=n_src, hw=(S, S))
            _, replay = timed(lambda: frame(graph))
            graph.close()
            return {f"{tag}_ms": eager, f"{tag}_graph_ms": replay, f"{tag}_peak_gb": peak / 2**30}

        row = {"scene": name, "views": V, "groups": bank.n_groups, "encode_s": encode_s,
               "encode_peak_gb": encode_peak / 2**30, "cache_bf16_mib": feats.numel() * 2 / 2**20,
               **measure("grouped")}
        if not args.bf16_only:
            with flash(rend, bank.P, K_views, fp8_mode="native", keep_ratio=args.keep_ratio,
                       hw=(S, S), device=dev):
                row.update(measure("pq"))
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        del bank, feats, src
        torch.cuda.empty_cache()
        keys = [k for k in rows[0] if k.endswith("_ms")]
        summary = {k: statistics.median(r[k] for r in rows) for k in keys}
        summary.update({k.replace("_ms", "_fps"): 1000 / v for k, v in list(summary.items())})
        write_json(args.out, {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                              "args": {k: str(v) for k, v in vars(args).items()},
                              "summary": summary, "rows": rows})
    print("summary", {k: round(v, 2) for k, v in summary.items()})


if __name__ == "__main__":
    main()
