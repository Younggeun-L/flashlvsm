# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE_lagernvs file in the root directory of this source tree.
#
# Modified for FlashLVSM from LagerNVS: https://github.com/facebookresearch/lagernvs

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from flash_attn.cute import flash_attn_func

    FLASH_ATTN_AVAILABLE = True
except ImportError:
    try:
        from flash_attn import flash_attn_func

        FLASH_ATTN_AVAILABLE = True
    except ImportError:
        flash_attn_func = None
        FLASH_ATTN_AVAILABLE = False
# src: https://github.com/pytorch/benchmark/blob/main/torchbenchmark/models/llama/model.py#L28
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)

        return output * self.weight.type_as(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias=False,
        fc_bias=False,
        attn_dropout=0.0,
        fc_dropout=0.0,
        use_qk_norm=True,
        sr_ratio=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_qk_norm = use_qk_norm
        self.sr_ratio = sr_ratio

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=fc_bias)
        self.attn_fc_dropout = nn.Dropout(fc_dropout)
        self.attn_dropout = attn_dropout

        if self.sr_ratio is not None and self.sr_ratio > 1:
            self.sr = nn.Conv2d(
                dim,
                dim,
                kernel_size=self.sr_ratio,
                stride=self.sr_ratio,
            )
            self.sr_norm = nn.LayerNorm(dim, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, q: torch.Tensor, attn_bias=None, kv=None, spatial_hw=None) -> torch.Tensor:
        # attention block that supports non-query keys and values
        is_self_attn = kv is None
        if kv is None:
            kv = q
        if self.sr_ratio is not None and self.sr_ratio > 1:
            if spatial_hw is None:
                raise ValueError("spatial_hw is required when sr_ratio > 1")
            h, w = spatial_hw
            if kv.shape[1] != h * w:
                raise ValueError(
                    f"Expected kv token count {kv.shape[1]} to match spatial area {h * w}"
                )
            kv = einops.rearrange(kv, "b (h w) c -> b c h w", h=h, w=w)
            kv = self.sr(kv)
            kv = einops.rearrange(kv, "b c h w -> b (h w) c")
            kv = self.sr_norm(kv)
        q = self.q_proj(q)
        k = self.k_proj(kv)
        v = self.v_proj(kv)

        q, k, v = (
            einops.rearrange(t, "b l (nh dh) -> b l nh dh", dh=self.head_dim)
            for t in (q, k, v)
        )
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        use_flash_attn = (
            FLASH_ATTN_AVAILABLE
            and attn_bias is None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
        )
        # use_flash_attn=False
        if use_flash_attn:
            x = flash_attn_func(q, k, v, causal=False)
            if isinstance(x, tuple):
                x = x[0]
        else:
            q_attn, k_attn, v_attn = (
                einops.rearrange(t, "b l nh dh -> b nh l dh")
                for t in (q, k, v)
            )
            attn_bias = einops.repeat(
                attn_bias,
                "b1 nh1 sq skv -> (b1 b) (nh1 nh) sq skv",
                b=q_attn.shape[0],
                nh=self.num_heads,
            ) if attn_bias is not None else None
            x = F.scaled_dot_product_attention(
                q_attn,
                k_attn,
                v_attn,
                attn_mask=attn_bias,
                dropout_p=self.attn_dropout if self.training else 0.0,
                is_causal=False,
            )
            x = einops.rearrange(x, "b nh l dh -> b l nh dh")

        ######## xsa
        # if is_self_attn:
        #     v_norm = F.normalize(v, dim=-1)
        #     x = x - (x * v_norm).sum(dim=-1, keepdim=True) * v_norm

        x = einops.rearrange(x, "b n h d -> b n (h d)")

        x = self.attn_fc_dropout(self.proj(x))
        return x
