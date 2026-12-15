"""Feed-forward evaluation with grouped source encoding (paper Sec. 4.5, no TTO).

Source views are split into spatially local groups of --set-views (6 in the paper), each
group is normalized and encoded on its own, and each target renders from its nearest
group. pq adds 50% pruning before block 2 and FP8.

    python scripts/eval_grouped.py --data-root $DL3DV --index assets/indices/dl3dv_longlrm_fold8_ctx128v_tgtall.json \
        --set-views 6 --modes raw pq --out results/grouped6_128v.json

The paper's grouped-encoding numbers were produced with the
fake-quant FP8 path, which is the default here; --fp8 native uses torch._scaled_mm.
The paper reports grouped encoding for the 256x256 model only.
"""

import argparse
import time

from _common import ROOT, add_data_args, seed_all, summarize, write_json  # noqa: F401


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--set-views", type=int, default=6, help="views per group (K)")
    ap.add_argument("--keep-ratio", type=float, default=0.5)
    ap.add_argument("--modes", nargs="+", default=["raw", "pq"], choices=["raw", "pq"])
    ap.add_argument("--fp8", default="fake", choices=["fake", "native"])
    ap.add_argument("--render-batch", type=int, default=4)
    args = ap.parse_args()

    import numpy as np
    import torch
    from flashlvsm.accel import flash
    from flashlvsm.grouped import GroupedBank
    from flashlvsm.metrics import MetricsComputer
    from flashlvsm.model import build_model
    from flashlvsm.scene import load_index, load_scene

    seed_all(0)
    dev = "cuda"
    model, rend = build_model(args.weights, dev, im_size=args.im_size)
    mc = MetricsComputer(device=dev)
    rows = []
    for name, item in load_index(args.index, args.start_scene, args.scenes):
        ctx, tgt = item["context"], item["target"]
        tgt = tgt[:args.max_targets] if args.max_targets else tgt
        V = len(ctx)
        images, c2w, K = load_scene(args.data_root, name, ctx, tgt, args.im_size, args.image_dir)
        hw = tuple(images.shape[-2:])
        bank = GroupedBank(c2w[:V], K[:V], args.set_views)
        t0 = time.perf_counter()
        bank.encode(model, images[:V].to(dev), store_device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        row = {"scene": name, "n_target": len(tgt), "groups": bank.n_groups,
               "duplicated_views": int(bank.groups.numel() - V),
               "encode_s": time.perf_counter() - t0, "grouping_s": bank.grouping_seconds,
               "bank_mib": bank.nbytes() / 2**20}
        choice = bank.select(c2w[V:])
        row["selected_group"] = choice.tolist()
        gt = images[V:]
        for mode in args.modes:
            report = []
            pred = torch.empty_like(gt)
            ctxm = (flash(rend, bank.P, args.set_views, fp8_mode=args.fp8,
                          keep_ratio=args.keep_ratio, hw=hw, device=dev, report=report)
                    if mode == "pq" else torch.no_grad())
            with ctxm, torch.no_grad():
                for gid in choice.unique().tolist():
                    tids = (choice == gid).nonzero().flatten()
                    rays = bank.target_rays(gid, c2w[V:][tids], K[V:][tids], hw)
                    tok = bank.tokens(gid)
                    for s in range(0, len(tids), args.render_batch):
                        r = rays[s:s + args.render_batch].to(dev)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = rend(tok.expand(len(r), -1, -1).contiguous(), r)[:, 0]
                        pred[tids[s:s + args.render_batch]] = out.float().clamp(0, 1).cpu()
            if mode == "pq" and args.keep_ratio < 1.0:
                n_src = args.set_views * bank.P
                assert set(report) == {(n_src, max(bank.P, int(round(n_src * args.keep_ratio))))}, set(report)
            m = [mc.compute_all(p.to(dev), g.to(dev)) for p, g in zip(pred, gt)]
            row[mode] = {k: float(np.mean([x[k] for x in m])) for k in ("psnr", "ssim", "lpips")}
        rows.append(row)
        print(name, f"{bank.n_groups} groups", {m: round(row[m]["psnr"], 3) for m in args.modes}, flush=True)
        del bank
        torch.cuda.empty_cache()
        write_json(args.out, {"args": {k: str(v) for k, v in vars(args).items()},
                              "summary": summarize(rows, args.modes), "rows": rows})
    print("summary", summarize(rows, args.modes))


if __name__ == "__main__":
    main()
