from __future__ import annotations

import time
from typing import Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY





    # def _normalize_extrinsics(self, ex_t: torch.Tensor | None) -> torch.Tensor | None:
    #     """Normalize extrinsics"""
    #     if ex_t is None:
    #         return None
    #     transform = affine_inverse(ex_t[:, :1])
    #     ex_t_norm = ex_t @ transform
    #     c2ws = affine_inverse(ex_t_norm)
    #     translations = c2ws[..., :3, 3]
    #     dists = translations.norm(dim=-1)
    #     median_dist = torch.median(dists)
    #     median_dist = torch.clamp(median_dist, min=1e-1)
    #     ex_t_norm[..., :3, 3] = ex_t_norm[..., :3, 3] / median_dist
    #     return ex_t_norm




import torchvision.transforms as T
class DepthAnything3(nn.Module, PyTorchModelHubMixin):
    _commit_hash: str | None = None  # Set by mixin when loading from Hub

    def __init__(self, model_name: str = "da3-giant", **kwargs) -> None:
        super().__init__()
        self.model_name = model_name
        self.config = load_config(MODEL_REGISTRY[self.model_name])
        self.model = create_object(self.config)
        self.returns_pyramid = (
            len(
                getattr(
                    self.model.backbone.pretrained,
                    "downsample_blocks",
                    (),
                )
            )
            > 0
        )
        
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )

    def forward(self, x, extrinsics=None, intrinsics=None, ref_view_strategy="middle"):
        x = self.normalize(x)
        output = self.model(
            x,
            extrinsics,
            intrinsics,
            ref_view_strategy=ref_view_strategy,
            return_all_features=self.returns_pyramid,
        )
        return output

    def prune_layers(self):
        # remove unused blocks to save memory
        if hasattr(self.model, 'head'):
            del self.model.head
        if hasattr(self.model, 'cam_enc'):
            del self.model.cam_enc

# self.pose_regressor = DepthAnything3(
#     model_name=config.model.da_model_name,
# )
# state_dict = load_file(config.model.da_model_weights_path)
# print(self.pose_regressor.model.backbone.pretrained.patch_embed.proj.weight.shape)
# print(self.pose_regressor.model.backbone.pretrained.pos_embed.shape)
# msg = self.pose_regressor.load_state_dict(state_dict, strict=False)
# print(f"Model missing keys: {msg.missing_keys}")
# print(f"Model unexpected keys: {msg.unexpected_keys}")
# self.pose_regressor.prune_layers() # remove unnecessary layers
