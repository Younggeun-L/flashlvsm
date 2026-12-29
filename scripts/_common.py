import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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
