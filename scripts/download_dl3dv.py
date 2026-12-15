#!/usr/bin/env python3
# Based on https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark/blob/main/download.py
# which is licensed under Creative Commons Attribution-NonCommercial 4.0
# International (CC BY-NC 4.0).
# Modifications are Copyright (c) Meta Platforms, Inc. and affiliates,
# licensed under the license found in the LICENSE_lagernvs file in the root
# directory of this source tree.
#
# Modified for FlashLVSM from LagerNVS: https://github.com/facebookresearch/lagernvs
"""Download the DL3DV scenes that an index file needs.

    python scripts/download_dl3dv.py --output-dir /path/to/DL3DV \
        --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json

Scenes named "<N>K/<hash>" come from DL3DV/DL3DV-ALL-960P (one zip per scene). The five
"benchmark_missing_from_other_folders/<hash>" scenes are not in that repository and come
from DL3DV/DL3DV-10K-Benchmark. Both are gated: request access on Hugging Face and log in
(`huggingface-cli login`) first. Scenes already on disk are skipped, so the command can be
repeated and run once per index file.

Result:
    <output-dir>/<batch>/<hash>/transforms.json
    <output-dir>/<batch>/<hash>/images_4/frame_00001.png ...
"""

import argparse
import json
import os
import pickle
import shutil
import traceback
import zipfile
from os.path import join

REPO_960P = "DL3DV/DL3DV-ALL-960P"
REPO_BENCHMARK = "DL3DV/DL3DV-10K-Benchmark"
BENCHMARK_PREFIX = "benchmark_missing_from_other_folders"


def hf_download(api, repo, rel_path, odir, max_try=5):
    for attempt in range(1, max_try + 1):
        try:
            api.hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset",
                                local_dir=odir, cache_dir=join(odir, ".cache"))
            return True
        except KeyboardInterrupt:
            raise
        except Exception:
            traceback.print_exc()
            print(f"retry {attempt}/{max_try}: {repo}/{rel_path}")
    print(f"ERROR: could not download {repo}/{rel_path}")
    return False


def clean_cache(odir):
    shutil.rmtree(join(odir, ".cache"), ignore_errors=True)


def scene_ready(path):
    return os.path.isfile(join(path, "transforms.json")) and os.path.isdir(join(path, "images_4"))


def download_960p(api, scenes, odir, keep_cache):
    from tqdm import tqdm
    for batch, scene in tqdm(scenes, desc="DL3DV-ALL-960P"):
        target = join(odir, batch, scene)
        if scene_ready(target):
            continue
        rel = f"{batch}/{scene}.zip"
        if not hf_download(api, REPO_960P, rel, odir):
            return False
        zip_file = join(odir, rel)
        with zipfile.ZipFile(zip_file) as z:
            # a zip holds either the scene's files or one <hash>/ folder
            at_root = any(m.startswith("images") for m in z.namelist())
            z.extractall(target if at_root else join(odir, batch))
        os.remove(zip_file)
        if not keep_cache:
            clean_cache(odir)
    return True


def download_benchmark(api, scenes, odir, keep_cache):
    from tqdm import tqdm
    todo = [(p, s) for p, s in scenes if not scene_ready(join(odir, p, s))]
    if not todo:
        return True
    if not hf_download(api, REPO_BENCHMARK, ".cache/filelist.bin", odir):
        return False
    with open(join(odir, ".cache/filelist.bin"), "rb") as f:
        files_of = pickle.load(f)
    for prefix, scene in tqdm(todo, desc="DL3DV-10K-Benchmark"):
        if scene not in files_of:
            print(f"WARNING: {scene} is not in the benchmark file list")
            continue
        for rel in files_of[scene]:
            parent = os.path.basename(os.path.dirname(rel))
            if "gaussian_splat" in rel.split("/"):
                continue
            if parent == "images_4" or os.path.basename(rel) == "transforms.json":
                if not hf_download(api, REPO_BENCHMARK, rel, odir):
                    return False
        # <hash>/nerfstudio/... -> <prefix>/<hash>/...
        got = join(odir, scene, "nerfstudio")
        if os.path.isdir(got):
            os.makedirs(join(odir, prefix), exist_ok=True)
            shutil.move(got, join(odir, prefix, scene))
            if not os.listdir(join(odir, scene)):
                os.rmdir(join(odir, scene))
    if not keep_cache:
        clean_cache(odir)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True, help="DL3DV root (the scripts' --data-root)")
    ap.add_argument("--index", nargs="+", required=True,
                    help="index json file(s); the scenes they name are downloaded")
    ap.add_argument("--max-scenes", type=int, default=0, help="0 = all (use a small number to test)")
    ap.add_argument("--keep-cache", action="store_true",
                    help="keep the Hugging Face cache in <output-dir>/.cache")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    keys = []
    for path in args.index:
        with open(path) as f:
            keys += [k for k in json.load(f) if k not in keys]
    if args.max_scenes:
        keys = keys[:args.max_scenes]
    pairs = [tuple(k.split("/")) for k in keys]
    if any(len(p) != 2 for p in pairs):
        raise ValueError("scene names must look like <batch>/<hash>")
    main_scenes = [p for p in pairs if p[0] != BENCHMARK_PREFIX]
    bench_scenes = [p for p in pairs if p[0] == BENCHMARK_PREFIX]
    print(f"{len(pairs)} scenes: {len(main_scenes)} from {REPO_960P}, "
          f"{len(bench_scenes)} from {REPO_BENCHMARK}")

    os.makedirs(args.output_dir, exist_ok=True)
    api = HfApi()
    ok = (download_960p(api, main_scenes, args.output_dir, args.keep_cache)
          and download_benchmark(api, bench_scenes, args.output_dir, args.keep_cache))
    missing = [f"{b}/{s}" for b, s in pairs if not scene_ready(join(args.output_dir, b, s))]
    if not ok or missing:
        print(f"FAILED: {len(missing)} of {len(pairs)} scenes are missing, e.g. {missing[:3]}")
        raise SystemExit(1)
    print(f"done: {len(pairs)} scenes in {args.output_dir}")


if __name__ == "__main__":
    main()
