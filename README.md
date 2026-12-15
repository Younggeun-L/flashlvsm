<div align="center">

# FlashLVSM: Efficient Neural Rendering via Target-Aware Token Budgeting

Younggeun Lee<sup>1,\*</sup>, Byeonghyeon Lee<sup>2,\*</sup>, Seungtae Nam<sup>2</sup>, Seungryong Lee<sup>1</sup>, Jungwoo Kim<sup>2</sup>,<br>
Woonho Ko<sup>2</sup>, Solgil Oh<sup>3</sup>, Jiaolong Yang<sup>4</sup>, Eunbyung Park<sup>2</sup>

<sup>1</sup>Sungkyunkwan University &nbsp; <sup>2</sup>Yonsei University &nbsp; <sup>3</sup>CJ 4DPLEX &nbsp; <sup>4</sup>Microsoft Research &nbsp; <sup>\*</sup>Equal contribution

<!-- TODO: replace XXXX.XXXXX with the arXiv id -->
[![Project Page](https://img.shields.io/badge/Project-Page-0d9488)](https://younggeun-l.github.io/flashlvsm/)
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b)](https://arxiv.org/abs/XXXX.XXXXX)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffcc4d)](https://huggingface.co/LeeYG/FlashLVSM)

</div>

**TL;DR** Each novel view reads only a fixed budget of target-relevant source views and tokens,
so the renderer stays fast however many input views there are.

> FlashLVSM is built on **[LagerNVS](https://szymanowiczs.github.io/lagernvs)** ([code](https://github.com/facebookresearch/lagernvs)) by Szymanowicz et al.
> Its model code is the starting point of this repository, and FlashLVSM makes the LagerNVS renderer target-aware.
> We thank the LagerNVS authors for releasing their code and models.

This repository has the inference code and two models (DA3-Giant encoder + 6-block renderer, target patch size 8) from the paper:
the 256×256 model of the main results and the 512×512 model of Appendix B.8. It covers:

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
| `model.safetensors` | 256×256 | Main results (Tables 1–6), grouped encoding |
| `model_512.safetensors` | 512×512 | Appendix B.8 (Tables 17–18) |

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

## Quick check (CPU, no data)

```bash
python scripts/smoke_cpu.py [--im-size 512] [--encoder]
```

It builds the full model with a strict load and runs view selection, grouping,
the pruned + FP8 renderer and a few TTO steps on random inputs.

## Data

The scripts read the DL3DV layout: `<root>/<scene>/transforms.json` and `<root>/<scene>/images_4/`.
Context/target splits are in `assets/indices/`:

| File | Split |
|---|---|
| `dl3dv_{2,4,6}v.json` | DL3DV, 2/4/6 input views |
| `dl3dv_longlrm_fold8_ctx{32,64,128}v_tgtall.json`, `..._ctx256v_tgtall_139.json` | DL3DV, 32–256 input views (Long-LRM split) |
| `crossdata/{mipnerf360,tandt}_{32,64,128}v_lin.json` | Mip-NeRF 360 and Tanks and Temples, same layout |

## Evaluation

```bash
DATA=/path/to/DL3DV   # <DATA>/<scene>/transforms.json, <DATA>/<scene>/images_4/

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

## Settings

| Step | Setting |
|---|---|
| View selection | `w = relu(d_t·d_s) · exp(-‖C_t − C_s‖ / (0.5 σ))`, σ = mean pairwise source camera distance, top 8 views per target. C = camera center, d = optical axis (from c2w, OpenCV) |
| Token pruning | Before renderer block 2, keep 50% of source tokens, scored by the head-summed cross-attention mass of block 2 |
| FP8 | Renderer Linear layers in E4M3 with row-wise scales (75 of 91; block 0 stays BF16). Attention stays BF16 |
| Grouped encoding | K = 6 views per group, ⌈V/K⌉ groups, each normalized and encoded separately. Each target uses the group with the closest mean camera center |
| TTO | LoRA rank 8 on q, k, v, proj, fc1, fc2 (1.51M params). Leave-two-out on the context views, L1 + 0.2 (1 − SSIM) + 0.1 LPIPS, Adam 1e-4 cosine, 500/1000/1500/2000 steps for 32/64/128/256 views (1500 at 256 views for the 512×512 model) |

View selection here reads the camera center and optical axis directly from c2w.
For a few targets the selected 8 views can differ from the paper's implementation, so numbers may differ slightly in the last digit.

## License

For **non-commercial research use only**. The FlashLVSM code and weights are under CC BY-NC 4.0.
Parts adapted from LagerNVS are under the FAIR Noncommercial Research License, and `depth_anything_3/` is under Apache 2.0.
See [LICENSE](LICENSE) and [LICENSE_lagernvs](LICENSE_lagernvs).

## Related Projects

- [LagerNVS](https://github.com/facebookresearch/lagernvs): this code builds on it. `models/` and `data/camera_utils.py` are modified from it and keep its license headers.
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
