# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE_lagernvs file in the root directory of this source tree.
#
# Modified for FlashLVSM from LagerNVS: https://github.com/facebookresearch/lagernvs

import os
import time

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from depth_anything_3.da3 import DepthAnything3
from safetensors.torch import load_file

from models.renderer_lager import Renderer


# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------


def _sync_cuda_if_needed(tensor):
    if torch.is_tensor(tensor) and tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


# -----------------------------------------------------------------------------
# DA3 encoder
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Full DA3 model
# -----------------------------------------------------------------------------


class EncoderDecoder2(nn.Module):
    """
    DA3 + cleaned pyramid renderer version.
    """

    def __init__(
        self,
        depth=12,
        hidden_size=768,
        patch_size=8,
        num_heads=12,
        da_model_name="da3-giant",
        da_model_weights_path=None,
        freeze_da3=False,
        pretrained_da3=True,
        source_feature_dim=None,
        attention_to_features_type="bidirectional_cross_attention",
    ):
        super().__init__()
        # del depth

        # decoder_kwargs = _remap_decoder_kwargs(decoder_kwargs)

        self.reconstructor = Reconstructor2(
            renderer_hidden_size=hidden_size,
            da_model_name=da_model_name,
            da_model_weights_path=da_model_weights_path,
            pretrained_da3=pretrained_da3,
            freeze_da3=freeze_da3,
            source_feature_dim=source_feature_dim,
        )
        self.renderer = Renderer(
            depth=depth,
            hidden_size=hidden_size,
            patch_size=patch_size,
            num_heads=num_heads,
            attention_to_features_type=attention_to_features_type,
        )

    def forward(self, images, rays, camera_cond, num_cond_views, timeit=False):
        input_images = images[:, :num_cond_views, ...]
        target_rays = rays[:, num_cond_views:]

        extrinsics = camera_cond["extrinsics"]
        intrinsics = camera_cond["intrinsics"]
        input_extrinsics = extrinsics[:, :num_cond_views]
        target_extrinsics = extrinsics[:, num_cond_views:]
        input_intrinsics = intrinsics[:, :num_cond_views]
        target_intrinsics = intrinsics[:, num_cond_views:]

        v_target = target_rays.shape[1]

        rec_tokens, src_hw = self.reconstructor(
            input_images,
            extrinsics=input_extrinsics,
            intrinsics=input_intrinsics,
        )

        rec_tokens = einops.rearrange(rec_tokens, "b v_input p c -> b (v_input p) c")
        rec_tokens = einops.repeat(
            rec_tokens,
            "b np d -> (b v_target) np d",
            v_target=v_target,
        )


        rendered_images = self.renderer(
            rec_tokens, target_rays, timeit=False
        )
        
        if timeit and isinstance(rendered_images, tuple):
            rendered_images, elapsed = rendered_images
            print(f"Renderer elapsed: {elapsed:.4f}s")

        cond_and_rendered_images = torch.cat([input_images, rendered_images], dim=1)
        return cond_and_rendered_images


class Reconstructor2(nn.Module):
    """DA3-based source token encoder."""

    def __init__(
        self,
        renderer_hidden_size,
        da_model_name="da3-giant",
        da_model_weights_path=None,
        pretrained_da3=True,
        freeze_da3=False,
        source_feature_dim=None,
    ):
        super().__init__()
        self.da3 = DepthAnything3(model_name=da_model_name)
        self.freeze_da3 = freeze_da3
        self.da3_patch_size = 14
        self.source_feature_dim = source_feature_dim

        if pretrained_da3:
            print("Loading encoder weights from pretrained DepthAnything3")
            state_dict = load_file(da_model_weights_path)
            msg = self.da3.load_state_dict(state_dict, strict=False)
            print(f"Model missing keys: {msg.missing_keys}")
            print(f"Model unexpected keys: {msg.unexpected_keys}")
        else:
            print("DepthAnything3 weights not used for the encoder")

        # Print the keys and shapes of the DA3 backbone pretrained weights
        # backbone = self.da3.model.backbone.pretrained
        # print(f"Total {len(backbone.state_dict())} keys")
        # for k in list(backbone.state_dict().keys())[:30]:
        #     print(k, backbone.state_dict()[k].shape)

        # dinov2_sd = dinov2_vitg14_reg.state_dict()

        # # key
        # backbone_keys = set(backbone.state_dict().keys())
        # dinov2_keys = set(dinov2_sd.keys())

        # print("DA3 backbone only key:")
        # print(sorted(backbone_keys - dinov2_keys))

        # print("DINOv2 only key:")
        # print(sorted(dinov2_keys - backbone_keys))

        connector_in_dim = self.da3.model.backbone.pretrained.embed_dim * 2
        out_dim = (
            self.source_feature_dim
            if self.source_feature_dim is not None
            else renderer_hidden_size
        )
        self.geo_feature_connector = nn.Linear(connector_in_dim, out_dim)
        self.geo_feature_norm = nn.LayerNorm(out_dim, bias=False)

        if hasattr(self.da3.model.backbone.pretrained, "camera_token"):
            self.da3.model.backbone.pretrained.camera_token.requires_grad = False

    def forward(self, input_images, extrinsics=None, intrinsics=None):
        """
        input_images: [B, Vs, 3, H, W]
        extrinsics:   [B, Vs, 4, 4] or None
        intrinsics:   [B, Vs, 3, 3] or None
        """
        b, v_input, _, h, w = input_images.shape
        input_images = einops.rearrange(input_images, "b v c h w -> (b v) c h w")
        # 504 is what the encoder was trained at, and it is what every quality
        # number in this project was measured with. The override exists for speed
        # studies only: at a 960x544 render the 504 resize leaves 720 source tokens
        # per view against 8160 target tokens, a ratio of 0.7, where the 256x256
        # quality setting has 10.1. Raising it restores that ratio so the source
        # stream -- the term pruning attacks -- is the dominant cost again.
        da3_imsize = int(os.environ.get("LAGERNVS_DA3_IMSIZE", 504))

        if h > w:
            tgt_h = da3_imsize
            tgt_w = (int(tgt_h * w / h) // self.da3_patch_size) * self.da3_patch_size
        else:
            tgt_w = da3_imsize
            tgt_h = (int(tgt_w * h / w) // self.da3_patch_size) * self.da3_patch_size

        input_images = F.interpolate(
            input_images,
            size=(tgt_h, tgt_w),
            mode="bilinear",
            antialias=True,
        )
        input_images = einops.rearrange(
            input_images,
            "(b v) c h w -> b v c h w",
            b=b,
            v=v_input,
        )

        if intrinsics is not None:
            intrinsics = intrinsics.clone()
            scale_x = tgt_w / float(w)
            scale_y = tgt_h / float(h)
            intrinsics[..., 0, 0] *= scale_x
            intrinsics[..., 1, 1] *= scale_y
            intrinsics[..., 0, 2] *= scale_x
            intrinsics[..., 1, 2] *= scale_y

        # _sync_cuda_if_needed(input_images)
        # da3_start = time.perf_counter()
        if self.freeze_da3:
            with torch.no_grad():
                tokens_da3 = self.da3(input_images, extrinsics, intrinsics).detach()
        else:
            tokens_da3 = self.da3(input_images, extrinsics, intrinsics)
        # _sync_cuda_if_needed(input_images)
        # print(f"DA3 forward time: {time.perf_counter() - da3_start:.4f}s")

        if isinstance(tokens_da3, (list, tuple)):
            raise RuntimeError(
                "Reconstructor2 expects single-scale DA3 tokens. "
                "Use a non-pyramid DA3 checkpoint/model."
            )

        tokens_da3 = self.geo_feature_connector(tokens_da3)
        tokens_da3 = self.geo_feature_norm(tokens_da3)

        src_hw = (tgt_h // self.da3_patch_size, tgt_w // self.da3_patch_size)
        return tokens_da3, src_hw

def EncDec_VitB8_2(patch_size=8, **kwargs):
    return EncoderDecoder2(
        depth=6,
        hidden_size=768,
        patch_size=patch_size,
        num_heads=12,
        **kwargs,
    )

