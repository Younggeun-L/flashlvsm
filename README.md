<div align="center">
<h1>FlashLVSM: A Constant-Time View-Synthesis Transformer</h1>

[Younggeun Lee](https://github.com/Younggeun-L)<sup>1,\*</sup>, [Byeonghyeon Lee](https://github.com/benhenryL)<sup>2,\*</sup>, [Seungtae Nam](https://github.com/stnamjef)<sup>2</sup>, [Seungryong Lee](https://github.com/sngryongLee)<sup>1</sup>, [Jungwoo Kim](https://github.com/jungcow)<sup>2</sup>,<br>
[Woonho Ko](https://github.com/kowoonho)<sup>2</sup>, [Solgil Oh](https://github.com/calisolo)<sup>3</sup>, [Jiaolong Yang](https://jlyang.org/)<sup>4</sup>, [Eunbyung Park](https://silverbottlep.github.io/)<sup>2,†</sup>

<sup>1</sup>Sungkyunkwan University &nbsp; <sup>2</sup>Yonsei University &nbsp; <sup>3</sup>CJ 4DPLEX &nbsp; <sup>4</sup>Microsoft Research

\*Equal contribution &nbsp; †Corresponding author

**ICLR 2027**
</div>

<div align="center">

<!-- TODO: replace XXXX.XXXXX with the arXiv id -->
[![Project Page](https://img.shields.io/badge/Project-Page-0d9488)](https://younggeun-l.github.io/flashlvsm/)
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b)](https://arxiv.org/abs/XXXX.XXXXX)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffcc4d)](https://huggingface.co/LeeYG/FlashLVSM)

</div>

https://github.com/user-attachments/assets/5f5ae1f0-6653-4abd-92a0-fef1eabad78b

This repository contains the official implementation of **FlashLVSM**, a feed-forward novel view synthesis model whose rendering cost does not depend on the number of input views.

Source views are split into spatially local groups of 6 views, and each group is encoded on its own. Every target view is rendered from its nearest group only, so the renderer always reads 6 views. With token pruning and mixed-precision FP8 inference on top, FlashLVSM renders at **152 FPS at 256×256 on a single RTX 5090, from 32 to 256 input views**, and its quality keeps improving as more views are given.

The repository provides:

- **Pretrained models** at 256×256 and 512×512 resolutions
- **Feed-forward inference** with grouped source encoding, target-aware group selection, token pruning, and FP8 quantization
- **Evaluation and speed benchmark scripts** for DL3DV

## Installation

```bash
git clone https://github.com/Younggeun-L/flashlvsm.git
cd flashlvsm
conda create -n flashlvsm python=3.10 -y && conda activate flashlvsm
# install torch / torchvision for your CUDA first (tested: torch 2.8.0 + cu128)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The evaluation script emulates FP8 with fake quantization by default, which runs on any GPU.
Native FP8 (`--fp8 native`, and the speed benchmark) uses row-wise `torch._scaled_mm`, which needs an FP8 GPU (e.g. RTX 5090, H100/B200).

## Pretrained Models

We provide two pretrained checkpoints on [Hugging Face](https://huggingface.co/LeeYG/FlashLVSM) (5.4 GB each, FP32).

| Checkpoint | Resolution | Target Patch Size |
|---|---|---|
| `model.safetensors` | 256×256 | 8 |
| `model_512.safetensors` | 512×512 | 8 |

Both models use a DA3-Giant encoder and a 6-block neural renderer.
The 512×512 model is fine-tuned from the 256×256 checkpoint.

Checkpoints are automatically downloaded on first use based on the `--im-size` argument (default: 256).

```bash
hf download LeeYG/FlashLVSM model.safetensors --local-dir weights
hf download LeeYG/FlashLVSM model_512.safetensors --local-dir weights
```

To use a file you downloaded yourself, pass it with `--weights` (e.g. `--weights weights/model_512.safetensors --im-size 512`).
A checkpoint with target patch size 16 needs `--patch-size 16` as well.

## Data

Evaluation uses [DL3DV](https://github.com/DL3DV-10K/Dataset). The scripts read `<root>/<scene>/transforms.json` and `<root>/<scene>/images_4/`.

1. Request access to [DL3DV/DL3DV-ALL-960P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P) and [DL3DV/DL3DV-10K-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark) on Hugging Face, then log in with `hf auth login`.
2. Download the test scenes (140 scenes, a few hundred MB each):

```bash
export DATA=/path/to/DL3DV

python scripts/download_dl3dv.py --output-dir $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json
```

The script reads the scene names from the index file. Most scenes come from DL3DV-ALL-960P, and five that are missing there come from DL3DV-10K-Benchmark.
Scenes already on disk are skipped. The script downloads the 140 DL3DV test scenes required for evaluation. The 256-view split uses a subset of 139 scenes.
A single download covers all DL3DV evaluation splits.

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

## Evaluation

```bash
python scripts/evaluate.py --data-root $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
    --modes grouped pq --out results/64v.json
```

| Mode | Source encoding | Renderer |
|---|---|---|
| `grouped` | groups of 6 views, nearest group per target | BF16 |
| `prune` | same | BF16, half of the source tokens dropped before block 2 |
| `fp8` | same | FP8 linear layers (block 0 and attention in BF16) |
| `pq` | same | token pruning + FP8 (**FlashLVSM**) |
| `dense` | all views in one encoder call, read by every target | BF16 |

PSNR, SSIM and LPIPS are averaged over the targets of a scene, then over scenes. `--save-images DIR` writes every rendered target and its ground truth as PNG.

Options: `--set-views` (views per group, default 6), `--keep-ratio` (default 0.5), `--fp8 {fake,native}`, `--scenes N --start-scene S` (to split scenes across GPUs), `--max-targets`, `--image-dir`, `--im-size`, `--weights`.

### 512×512

Add `--im-size 512`. This loads `model_512.safetensors` and renders at 512×512; grouping, group selection, token pruning and FP8 are the same as at 256×256.

```bash
python scripts/evaluate.py --data-root $DATA --im-size 512 \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
    --modes grouped pq --out results/512_64v.json
```

The images are center-cropped and resized to 512×512, so use an image folder with a short side of at least 512 (`images_4` is 960×540).

### Rendering speed

```bash
python scripts/bench_speed.py --data-root $DATA \
    --index assets/indices/dl3dv_longlrm_fold8_ctx64v_tgtall.json \
    --scenes 4 --out results/speed_64v.json
```

One frame is group selection, the target rays, and one renderer call at batch size 1, timed with CUDA events (median of 50 after 5 warm-up frames). The script reports the BF16 renderer and the pruned FP8 renderer (native FP8), each run eagerly and replayed from a CUDA graph, and the one-time encoding of all groups. On a GPU without native FP8, `--bf16-only` skips the FP8 part.

### Quick check without a GPU

```bash
python scripts/smoke_cpu.py            # strict weight load, grouping, a small render with pruning + FP8
```

## License

For **non-commercial research use only**. The FlashLVSM code and weights are under CC BY-NC 4.0.
Parts adapted from LagerNVS are under the FAIR Noncommercial Research License, and `depth_anything_3/` is under Apache 2.0.
See [LICENSE](LICENSE) and [LICENSE_FAIR_NC](LICENSE_FAIR_NC).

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
@inproceedings{lee2027flashlvsm,
  title     = {FlashLVSM: A Constant-Time View-Synthesis Transformer},
  author    = {Lee, Younggeun and Lee, Byeonghyeon and Nam, Seungtae and Lee, Seungryong and
               Kim, Jungwoo and Ko, Woonho and Oh, Solgil and Yang, Jiaolong and Park, Eunbyung},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
