"""Feed-forward evaluation with grouped source encoding.

Source views are split into spatially local groups of --set-views (default 6), each group
is normalized and encoded on its own, and each target renders from its nearest group.
With at most --set-views source views there is a single group.

    python scripts/evaluate.py --data-root $DATA \
        --index assets/indices/dl3dv_longlrm_fold8_ctx128v_tgtall.json \
        --modes grouped pq --out results/128v.json

Modes:
    grouped   grouped encoding + group selection, BF16 renderer
    prune     grouped + token pruning (keep 50% of the source tokens before block 2)
    fp8       grouped + FP8 renderer
    pq        grouped + token pruning + FP8 (the full method)
    dense     every source view encoded in one call and read by every target (no grouping)

FP8 defaults to fake quantization, which runs on any GPU; --fp8 native uses
torch._scaled_mm. Metrics are averaged over the targets of a scene, then over scenes.
"""

import argparse
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ("grouped", "prune", "fp8", "pq", "dense")


def add_data_args(ap):
    ap.add_argument("--data-root", type=Path, required=True,
                    help="<root>/<scene>/transforms.json and <root>/<scene>/<image-dir>/")
    ap.add_argument("--image-dir", default="images_4")
    ap.add_argument("--index", type=Path, required=True,
                    help="scene -> {context, target} json, e.g. "
                         "assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json")
    ap.add_argument("--scenes", type=int, default=0, help="0 = all remaining scenes")
    ap.add_argument("--start-scene", type=int, default=0)
    ap.add_argument("--max-targets", type=int, default=0, help="0 = all targets")
    ap.add_argument("--im-size", type=int, default=256,
                    help="render size; 256 or 512 also picks the released checkpoint")
    ap.add_argument("--patch-size", type=int, default=None, choices=[8, 16],
                    help="target patch size of a local --weights file (default: its config, or 8)")
    ap.add_argument("--weights", type=Path, default=None,
                    help="local .safetensors/.pt; default downloads the --im-size checkpoint "
                         "of LeeYG/FlashLVSM from the Hub")
    ap.add_argument("--out", type=Path, required=True, help="output json")


def seed_all(seed=0):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def summarize(rows, keys):
    import numpy as np
    return {k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("psnr", "ssim", "lpips")}
            for k in keys if rows and k in rows[0]}


def save_images(folder, name, frame_ids, video):
    from PIL import Image
    out = Path(folder) / name
    out.mkdir(parents=True, exist_ok=True)
    for frame_id, frame in zip(frame_ids, video):
        pixels = (frame.permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype("uint8")
        Image.fromarray(pixels).save(out / f"{frame_id:05d}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--set-views", type=int, default=6, help="views per group (K)")
    ap.add_argument("--keep-ratio", type=float, default=0.5, help="token keep ratio of prune / pq")
    ap.add_argument("--modes", nargs="+", default=["grouped", "pq"], choices=MODES)
    ap.add_argument("--fp8", default="fake", choices=["fake", "native"])
    ap.add_argument("--render-batch", type=int, default=4, help="targets per renderer call")
    ap.add_argument("--save-images", type=Path, default=None,
                    help="folder for every rendered target and its ground truth (PNG)")
    args = ap.parse_args()

    import numpy as np
    import torch
    from data.camera_utils import compute_plucker_rays
    from flashlvsm.accel import flash
    from flashlvsm.grouped import GroupedBank
    from flashlvsm.metrics import MetricsComputer
    from flashlvsm.model import build_model, encode
    from flashlvsm.scene import load_index, load_scene

    seed_all(0)
    dev = "cuda"
    model, rend = build_model(args.weights, dev, im_size=args.im_size, patch_size=args.patch_size)
    mc = MetricsComputer(device=dev)
    rows = []

    def render(tokens, rays, pred, tids):
        """tokens (1, N, C), rays (T, 1, 6, H, W) -> pred[tids]."""
        for s in range(0, len(tids), args.render_batch):
            r = rays[s:s + args.render_batch].to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = rend(tokens.expand(len(r), -1, -1).contiguous(), r)[:, 0]
            pred[tids[s:s + args.render_batch]] = out.float().clamp(0, 1).cpu()

    for name, item in load_index(args.index, args.start_scene, args.scenes):
        ctx, tgt = item["context"], item["target"]
        tgt = tgt[:args.max_targets] if args.max_targets else tgt
        V = len(ctx)
        K_views = min(args.set_views, V)         # fewer views than a group: one group
        images, c2w, K = load_scene(args.data_root, name, ctx, tgt, args.im_size, args.image_dir)
        hw = tuple(images.shape[-2:])
        gt = images[V:]
        row = {"scene": name, "n_target": len(tgt)}
        folder = args.save_images / name.replace("/", "_") if args.save_images else None
        if folder:
            save_images(folder, "gt", tgt, gt)

        if any(mode != "dense" for mode in args.modes):
            bank = GroupedBank(c2w[:V], K[:V], K_views)
            t0 = time.perf_counter()
            bank.encode(model, images[:V].to(dev), store_device=dev, dtype=torch.bfloat16)
            torch.cuda.synchronize()
            choice = bank.select(c2w[V:])
            row.update({"groups": bank.n_groups, "duplicated_views": int(bank.groups.numel() - V),
                        "encode_s": time.perf_counter() - t0, "grouping_s": bank.grouping_seconds,
                        "cache_mib": bank.nbytes() / 2**20, "selected_group": choice.tolist()})
        for mode in args.modes:
            report = []
            pred = torch.empty_like(gt)
            if mode == "dense":
                with torch.no_grad():
                    tokens, _ = encode(model, images[:V].to(dev), torch.linalg.inv(c2w[:V]), K[:V])
                    render(tokens[None], compute_plucker_rays(c2w[V:], K[V:], hw)[:, None],
                           pred, torch.arange(len(tgt)))
                del tokens
            else:
                accel = (flash(rend, bank.P, K_views, hw=hw, device=dev, report=report,
                               fp8_mode=args.fp8 if mode in ("fp8", "pq") else "none",
                               keep_ratio=args.keep_ratio if mode in ("prune", "pq") else 1.0)
                         if mode != "grouped" else nullcontext())
                with accel, torch.no_grad():
                    for gid in choice.unique().tolist():
                        tids = (choice == gid).nonzero().flatten()
                        rays = bank.target_rays(gid, c2w[V:][tids], K[V:][tids], hw)
                        render(bank.tokens(gid), rays, pred, tids)
                n_src = K_views * bank.P
                pruned = {(n_src, max(bank.P, int(round(n_src * args.keep_ratio))))}
                if set(report) != (pruned if mode in ("prune", "pq") and args.keep_ratio < 1.0 else set()):
                    raise RuntimeError(f"unexpected pruning counts {set(report)} in mode {mode}")
            if not bool(torch.isfinite(pred).all()):
                raise FloatingPointError("renderer produced non-finite pixels")
            m = [mc.compute_all(p.to(dev), g.to(dev)) for p, g in zip(pred, gt)]
            row[mode] = {k: float(np.mean([x[k] for x in m])) for k in ("psnr", "ssim", "lpips")}
            if folder:
                save_images(folder, mode, tgt, pred)
        rows.append(row)
        print(name, {m: round(row[m]["psnr"], 3) for m in args.modes}, flush=True)
        bank = None
        torch.cuda.empty_cache()
        write_json(args.out, {"args": {k: str(v) for k, v in vars(args).items()},
                              "summary": summarize(rows, args.modes), "rows": rows})
    print("summary", summarize(rows, args.modes))


if __name__ == "__main__":
    main()
