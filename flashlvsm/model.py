"""Build the DA3-giant + 6-block renderer model and load the FlashLVSM weights.

Two released checkpoints share this architecture (target patch 8, 6 renderer blocks):
    256x256   model.safetensors
    512x512   model_512.safetensors   fine-tuned from the 256x256 model
A local checkpoint with another target patch size (e.g. 16) loads with patch_size=16.
"""

import json
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_REPO = "LeeYG/FlashLVSM"          # Hugging Face model repo
HF_FILES = {256: "model.safetensors", 512: "model_512.safetensors"}   # render size -> file
HF_FILE = HF_FILES[256]
DEFAULT_WEIGHTS = None               # None = download from HF_REPO (cached by huggingface_hub)


def load_weights(path=DEFAULT_WEIGHTS, im_size=256):
    """Returns (state_dict, config).
    path: None (download the im_size checkpoint from the Hub), a .safetensors file (config
    in its metadata), or a .pt training checkpoint holding {"model": state_dict, ...}."""
    if path is None:
        if im_size not in HF_FILES:
            raise ValueError(f"no released weights for im_size={im_size}; released sizes are "
                             f"{sorted(HF_FILES)}. Pass a weight file to use another size.")
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO, HF_FILES[im_size])
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(path, "pt") as f:
            cfg = json.loads((f.metadata() or {}).get("config", "{}"))
        return load_file(path), cfg
    return _load_pt(path)["model"], {}


def _load_pt(path):
    """A .pt checkpoint, unpickled with weights_only=True (plus the config classes a
    training checkpoint carries)."""
    import collections
    import typing
    import numpy as np
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    safe = [(np.core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
            type(np.dtype("float64")), DictConfig, ListConfig, ContainerMetadata, Metadata,
            AnyNode, typing.Any, collections.defaultdict, dict, list, int]
    if hasattr(np, "_core"):        # numpy >= 2 pickles the scalar type under numpy._core
        safe.append((np._core.multiarray.scalar, "numpy._core.multiarray.scalar"))
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def build_model(weights=DEFAULT_WEIGHTS, device="cuda", with_encoder=True, im_size=256,
                patch_size=None):
    """Returns (model, renderer). Everything frozen and in eval mode; strict load.
    im_size (256 or 512) picks the checkpoint when weights is None. With a weight file it
    is only checked against the file's config. patch_size (target patch size) defaults to
    the file's config, or 8."""
    from models.encoder_decoder import EncDec_VitB8_2

    sd, cfg = load_weights(weights, im_size)
    if cfg.get("im_size") not in (None, im_size):
        import warnings
        warnings.warn(f"weights were trained at {cfg['im_size']}x{cfg['im_size']} but "
                      f"im_size={im_size} was requested", stacklevel=2)
    model = EncDec_VitB8_2(
        freeze_da3=False,
        pretrained_da3=False,           # weights come from the file
        attention_to_features_type="bidirectional_cross_attention",
        da_model_name="da3-giant",
        da_model_weights_path=None,
        patch_size=int(patch_size or cfg.get("patch_size", 8)),
    )
    model.load_state_dict(sd, strict=True)
    del sd
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if not with_encoder:
        del model.reconstructor
    return model.to(device), model.renderer


@torch.no_grad()
def encode(model, images, w2c, K, dtype=torch.bfloat16):
    """Encode V views in one encoder call. images (V,3,H,W) in [0,1], w2c (V,4,4), K (V,3,3).
    Returns tokens (V*P, 768) and P (tokens per view, 36x36 = 1296 for square input)."""
    dev = next(model.reconstructor.parameters()).device
    with torch.amp.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
        rec, src_hw = model.reconstructor(images[None].to(dev), extrinsics=w2c[None].to(dev),
                                          intrinsics=K[None].to(dev))
    return rec.reshape(-1, rec.shape[-1]).contiguous(), int(src_hw[0]) * int(src_hw[1])
