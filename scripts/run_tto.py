"""Optional LoRA test-time optimization with joint encoding (paper Table "tto").

Per scene: encode all context views once, evaluate before TTO, optimize fresh LoRA
adapters on the held-out-view loss under the deployed arithmetic (view selection +
pruning + fake-quant FP8), then evaluate again with native FP8 and the adapters.

    python scripts/run_tto.py --data-root $DL3DV --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
        --out results/tto_64v.json --save-lora results/lora_64v

Columns in the json:  vs = view selection only (BF16), pq = before TTO ("Ours"),
tto = after TTO at the last step, at = every --eval-at step.
--steps defaults to the paper's 500 / 1000 / 1500 / 2000 for 32 / 64 / 128 / 256 views
(500 / 1000 / 1500 / 1500 with --im-size 512).
"""

import argparse
import time

from _common import ROOT, add_data_args, seed_all, summarize, write_json  # noqa: F401


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--steps", type=int, default=0, help="0 = paper schedule for the view count")
    ap.add_argument("--eval-at", type=int, nargs="*", default=[],
                    help="also evaluate these intermediate steps (snapshots of the same run)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--merged", action="store_true",
                    help="also evaluate with the adapters folded into the weights before FP8")
    ap.add_argument("--save-lora", type=str, default=None)
    args = ap.parse_args()

    import copy
    import os
    import torch
    from flashlvsm import lora
    from flashlvsm.metrics import MetricsComputer
    from flashlvsm.model import build_model, encode
    from flashlvsm.scene import Scene, load_index, load_scene
    from flashlvsm.tto import PAPER, deployed, evaluate_joint, paper_steps, tto_scene
    from flashlvsm.viewselect import CameraViewSelect

    cfg = copy.copy(PAPER)
    cfg.lr, cfg.lora_rank, cfg.lora_alpha = args.lr, args.lora_rank, float(args.lora_rank)
    seed_all(0)
    dev = "cuda"
    model, rend = build_model(args.weights, dev, im_size=args.im_size)
    mc = MetricsComputer(device=dev)
    _ = mc.lpips_model
    rows = []
    for name, item in load_index(args.index, args.start_scene, args.scenes):
        ctx, tgt = item["context"], item["target"]
        tgt = tgt[:args.max_targets] if args.max_targets else tgt
        steps = args.steps or paper_steps(len(ctx), args.im_size)
        images, c2w, K = load_scene(args.data_root, name, ctx, tgt, args.im_size, args.image_dir)
        sc = Scene(name, images, c2w, K, len(ctx), dev)
        S0, P = encode(model, sc.images[:sc.num_cond], torch.linalg.inv(sc.src_c2w), sc.K[:sc.num_cond])
        vs = CameraViewSelect(sc.src_c2w)
        row = {"scene": name, "n_target": sc.n_target, "steps": steps}
        row["vs"] = evaluate_joint(rend, S0, P, sc, vs, mc)
        with deployed(rend, P, sc.hw, device=dev):
            row["pq"] = evaluate_joint(rend, S0, P, sc, vs, mc)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lstate, snaps = tto_scene(rend, S0, P, sc, vs, steps, cfg, snap_at=args.eval_at)
        torch.cuda.synchronize()
        row["tto_s"] = time.perf_counter() - t0
        row["at"] = {}
        for st, ab in sorted(snaps.items()):
            with deployed(rend, P, sc.hw, lstate, ab, device=dev):
                row["at"][st] = evaluate_joint(rend, S0, P, sc, vs, mc)
            if args.merged and st == steps:
                with lora.merged(rend, lstate, ab), deployed(rend, P, sc.hw, device=dev):
                    row["tto_merged"] = evaluate_joint(rend, S0, P, sc, vs, mc)
        row["tto"] = row["at"][steps]
        if args.save_lora:
            os.makedirs(args.save_lora, exist_ok=True)
            torch.save({"ab": {k: (A.to(torch.bfloat16).cpu(), B.to(torch.bfloat16).cpu())
                               for k, (A, B) in snaps[steps].items()},
                        "rank": cfg.lora_rank, "alpha": cfg.lora_alpha,
                        "targets": cfg.lora_targets, "step": steps, "scene": name},
                       os.path.join(args.save_lora, name.replace("/", "_") + ".pt"))
        rows.append(row)
        print(f"{name}  vs {row['vs']['psnr']:.3f}  pq {row['pq']['psnr']:.3f}  "
              f"tto {row['tto']['psnr']:.3f}  ({row['tto_s'] / 60:.1f} min)", flush=True)
        del S0, sc, lstate, snaps
        torch.cuda.empty_cache()
        write_json(args.out, {"args": {k: str(v) for k, v in vars(args).items()},
                              "summary": summarize(rows, ["vs", "pq", "tto", "tto_merged"]),
                              "rows": rows})
    print("summary", summarize(rows, ["vs", "pq", "tto", "tto_merged"]))


if __name__ == "__main__":
    main()
