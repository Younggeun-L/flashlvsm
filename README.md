<div align="center">
<h1>FlashLVSM: Efficient Neural Rendering via Target-Aware Token Budgeting</h1>

[Younggeun Lee](https://github.com/Younggeun-L)<sup>1,\*</sup>, [Byeonghyeon Lee](https://github.com/benhenryL)<sup>2,\*</sup>, [Seungtae Nam](https://github.com/stnamjef)<sup>2</sup>, [Seungryong Lee](https://github.com/sngryongLee)<sup>1</sup>, [Jungwoo Kim](https://github.com/jungcow)<sup>2</sup>,<br>
[Woonho Ko](https://github.com/kowoonho)<sup>2</sup>, [Solgil Oh](https://github.com/calisolo)<sup>3</sup>, [Jiaolong Yang](https://jlyang.org/)<sup>4</sup>, [Eunbyung Park](https://silverbottlep.github.io/)<sup>2</sup>

<sup>1</sup>Sungkyunkwan University &nbsp; <sup>2</sup>Yonsei University &nbsp; <sup>3</sup>CJ 4DPLEX &nbsp; <sup>4</sup>Microsoft Research

\*Equal contribution
</div>

<div align="center">

<!-- TODO: replace XXXX.XXXXX with the arXiv id -->
[![Project Page](https://img.shields.io/badge/Project-Page-0d9488)](https://younggeun-l.github.io/flashlvsm/)
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b)](https://arxiv.org/abs/XXXX.XXXXX)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffcc4d)](https://huggingface.co/LeeYG/FlashLVSM)

</div>

<!-- Demo video. For an inline player, drag assets/demo.mp4 into this file in the GitHub web editor
     and replace the block below with the link GitHub inserts. -->
<div align="center">
  <a href="assets/demo.mp4"><img src="assets/demo_poster.jpg" alt="FlashLVSM demo video (click to play)" width="80%"></a>
</div>

https://github.com/user-attachments/assets/61a828bc-8077-4235-a6fc-35ba487b6041

This repository has the inference code and two models (DA3-Giant encoder + 6-block renderer, target patch size 8) from the paper:
the 256×256 model of the main results and the 512×512 model of the appendix. It covers:

- **Joint encoding** with view selection, token pruning and FP8 (the paper's main configuration)
- **Grouped encoding** for many input views
- **LoRA test-time optimization (TTO)**

## Installation

```bash
git clone https://github.com/Younggeun-L/flashlvsm.git
cd flashlvsm
conda create -n flashlvsm python=3.10 -y && conda activate flashlvsm
# install torch / torchvision for your CUDA first (tested: torch 2.8.0 + cu128)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Native FP8 uses row-wise `torch._scaled_mm`, which needs an FP8 GPU (e.g. RTX 5090, H100/B200).
On other GPUs, pass `--fp8 fake`.

## Weights

The weights are on [Hugging Face](https://huggingface.co/LeeYG/FlashLVSM) (5.4 GB each, FP32):

| File | Resolution | Used for |
|---|---|---|
| `model.safetensors` | 256×256 | Main results, grouped encoding |
| `model_512.safetensors` | 512×512 | 512×512 results in the appendix |

Both have the same architecture, and the 512×512 model is the 256×256 model fine-tuned at 512×512.
They download automatically on first use: the scripts pick the file from `--im-size` (256 by default).
You can also download a file yourself and pass it with `--weights`:

```bash
huggingface-cli download LeeYG/FlashLVSM model.safetensors --local-dir weights
huggingface-cli download LeeYG/FlashLVSM model_512.safetensors --local-dir weights
```

```python
from flashlvsm.model import build_model
model, renderer = build_model()                 # 256×256, downloads LeeYG/FlashLVSM
model, renderer = build_model(im_size=512)      # 512×512
# model, renderer = build_model("weights/model_512.safetensors", im_size=512)
```

## Data

Evaluation uses [DL3DV](https://github.com/DL3DV-10K/Dataset). The scripts read `<root>/<scene>/transforms.json` and `<root>/<scene>/images_4/`.

1. Request access to [DL3DV/DL3DV-ALL-960P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P) and [DL3DV/DL3DV-10K-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark) on Hugging Face, then log in with `huggingface-cli login`.
2. Download the test scenes (140 scenes, a few hundred MB each):

```bash
export DATA=/path/to/DL3DV

python scripts/download_dl3dv.py --output-dir $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json
```

The script reads the scene names from the index file. Most scenes come from DL3DV-ALL-960P, and five that are missing there come from DL3DV-10K-Benchmark.
Scenes already on disk are skipped. All index files below use the same 140 scenes, so one download covers them.

```
$DATA/
└── <batch>/<scene>/
    ├── images_4/
    │   ├── frame_00001.png
    │   └── ...
    └── transforms.json
```

Context/target splits are in `assets/indices/`:

| File | Split |
|---|---|
| `dl3dv_{2,4,6}v.json` | DL3DV, 2/4/6 input views |
| `dl3dv_longlrm_fold8_ctx{32,64,128}v_tgtall.json`, `..._ctx256v_tgtall_139.json` | DL3DV, 32–256 input views |
| `crossdata/{mipnerf360,tandt}_{32,64,128}v_lin.json` | Mip-NeRF 360 and Tanks and Temples, same layout (data not downloaded by the script) |

## Evaluation

```bash
# Joint encoding: dense (all views) / vs (view selection) / pq (view selection + pruning + FP8 = Ours)
python scripts/eval_joint.py --data-root $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
    --modes dense pq --out results/joint_64v.json

# Grouped encoding (K = 6 views per group)
python scripts/eval_grouped.py --data-root $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx256v_tgtall_139.json \
    --set-views 6 --modes raw pq --out results/grouped6_256v.json

# LoRA TTO, evaluated at the given steps
python scripts/run_tto.py --data-root $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx128v_tgtall.json \
    --eval-at 250 500 1000 --out results/tto_128v.json --save-lora results/lora_128v
```

Shared options: `--scenes N --start-scene S` (to split scenes across GPUs), `--max-targets`, `--image-dir`, `--im-size`, `--weights`.

### 512×512

Add `--im-size 512` to `eval_joint.py` or `run_tto.py`. This loads `model_512.safetensors` and renders at 512×512;
view selection, token pruning and FP8 are the same as at 256×256.

```bash
python scripts/eval_joint.py --data-root $DATA --im-size 512 \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
    --modes dense pq --out results/joint512_64v.json

python scripts/run_tto.py --data-root $DATA --im-size 512 \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
    --out results/tto512_64v.json
```

The images are center-cropped and resized to 512×512, so use an image folder with a short side of at least 512 (`images_4` is 960×540).
The paper reports grouped encoding only for the 256×256 model.

## License

For **non-commercial research use only**. The FlashLVSM code and weights are under CC BY-NC 4.0.
Parts adapted from LagerNVS are under the FAIR Noncommercial Research License, and `depth_anything_3/` is under Apache 2.0.
See [LICENSE](LICENSE) and [LICENSE_lagernvs](LICENSE_lagernvs).

## Related Projects

- [LagerNVS](https://github.com/facebookresearch/lagernvs): this code builds on it. `models/`, `data/camera_utils.py` and `scripts/download_dl3dv.py` are modified from it and keep its license headers.
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3): the encoder.

Many thanks to both teams for open-sourcing their work.

If you use this code, please also cite LagerNVS:

```bibtex
@inproceedings{lagernvs2026,
  title     = {LagerNVS: Latent Geometry for Fully Neural Real-time Novel View Synthesis},
  author    = {Szymanowicz, Stanislaw and Chen, Minghao and Wang, Jianyuan and Rupprecht, Christian and Vedaldi, Andrea},
  booktitle = {CVPR},
  year      = {2026}
}
```

## Citation

```bibtex
@article{lee2026flashlvsm,
  title   = {FlashLVSM: Efficient Neural Rendering via Target-Aware Token Budgeting},
  author  = {Lee, Younggeun and Lee, Byeonghyeon and Nam, Seungtae and Lee, Seungryong and
             Kim, Jungwoo and Ko, Woonho and Oh, Solgil and Yang, Jiaolong and Park, Eunbyung},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
