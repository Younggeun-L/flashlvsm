"""Feed-forward evaluation with joint encoding (the paper's default configuration).

All context views are encoded together once; each target then reads the tokens of the 8
views picked by camera-based view selection.

    python scripts/eval_joint.py --data-root $DL3DV --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
        --modes vs pq --out results/joint_64v.json

modes:  dense  every context view, BF16                       ("Ours w/o PQ")
        vs     view selection (8 views), BF16
        pq     view selection + 50% pruning before block 2 + FP8 ("Ours")
"""

import argparse
import time

from _common import ROOT, add_data_args, seed_all, summarize, write_json  # noqa: F401


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument("--modes", nargs="+", default=["vs", "pq"], choices=["dense", "vs", "pq"])
    ap.add_argument("--fp8", default="native", choices=["native", "fake"],
                    help="pq arithmetic: native torch._scaled_mm (paper) or fake quant")
    ap.add_argument("--keep", type=int, default=8, help="views per target")
    args = ap.parse_args()

    import torch
    from flashlvsm.accel import flash
    from flashlvsm.metrics import MetricsComputer
    from flashlvsm.model import build_model, encode
    from flashlvsm.scene import Scene, load_index, load_scene
    from flashlvsm.tto import evaluate_joint
    from flashlvsm.viewselect import CameraViewSelect

    seed_all(0)
    dev = "cuda"
    model, rend = build_model(args.weights, dev, im_size=args.im_size)
    mc = MetricsComputer(device=dev)
    rows = []
    for name, item in load_index(args.index, args.start_scene, args.scenes):
        ctx, tgt = item["context"], item["target"]
        tgt = tgt[:args.max_targets] if args.max_targets else tgt
        images, c2w, K = load_scene(args.data_root, name, ctx, tgt, args.im_size, args.image_dir)
        sc = Scene(name, images, c2w, K, len(ctx), dev)
        t0 = time.perf_counter()
        S0, P = encode(model, sc.images[:sc.num_cond], torch.linalg.inv(sc.src_c2w), sc.K[:sc.num_cond])
        torch.cuda.synchronize()
        row = {"scene": name, "n_target": sc.n_target, "encode_s": time.perf_counter() - t0}
        vs = CameraViewSelect(sc.src_c2w)
        for mode in args.modes:
            if mode == "pq":
                with flash(rend, P, args.keep, fp8_mode=args.fp8, hw=sc.hw, device=dev):
                    row[mode] = evaluate_joint(rend, S0, P, sc, vs, mc, args.keep)
            else:
                row[mode] = evaluate_joint(rend, S0, P, sc, vs, mc, args.keep, dense=mode == "dense")
        rows.append(row)
        print(name, {m: round(row[m]["psnr"], 3) for m in args.modes}, flush=True)
        del S0, sc
        torch.cuda.empty_cache()
        write_json(args.out, {"args": {k: str(v) for k, v in vars(args).items()},
                              "summary": summarize(rows, args.modes), "rows": rows})
    print("summary", summarize(rows, args.modes))


if __name__ == "__main__":
    main()
