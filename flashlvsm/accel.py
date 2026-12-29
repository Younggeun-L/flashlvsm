"""Token pruning + FP8 renderer with fixed default settings.

    with flash(rend, tokens_per_view=P, n_views=6):            # native FP8 (torch._scaled_mm)
        img = rend(Z, rays)
    with flash(rend, P, 6, fp8_mode="fake"):                   # fake-quant FP8
        ...

Settings:
  pruning  before renderer block 2, keep 50% of the source tokens, score = head-summed
           attention mass from block 2's cross-attention projections (headsum_mass,
           score_from="next"), no redundancy / geometry terms
  FP8      every renderer Linear except block 0's 16 (75 of 91): e4m3 weights and
           activations, row-wise (per output channel / per token) fp32 scales.
           Attention itself stays BF16.

Order is pruning outside, FP8 inside.
"""

import contextlib

from flashlvsm.quant_renderer import (classify, quantize_renderer, scaled_renderer,
                                      unquantize_renderer, unscale_renderer)
from flashlvsm.source_prune import source_pruning

GROUP_VIEWS = 6                 # source views per group (K)
PRUNE_RATIO = 0.5               # token keep ratio
PRUNE_LAYER = 2                 # prune right before block 2 (blocks 0, 1 see every token)
FP8_SKIP = ("renderer_blocks.0.",)
N_FP8 = 75                      # Linear layers in FP8 with the skip above


@contextlib.contextmanager
def pruning(rend, tokens_per_view, keep_ratio=PRUNE_RATIO, layer=PRUNE_LAYER, report=None):
    if keep_ratio >= 1.0:
        yield
        return
    # every argument spelled out, the default setting
    with source_pruning(
            rend, layer=layer, center=False, n_summary=0, summary_mode="rank",
            summary_weight="score", summary_renorm=True, prope_alpha=0.0, prope_temp=0.05,
            prope_mix="rank", region_beta=0.0, regions=(2, 2), redundancy_geo=0.0,
            redundancy_first=False, score_mode="headsum_mass", attn_temp=1.0,
            keep_ratio=keep_ratio, redundancy_lambda=0.0, tokens_per_view=tokens_per_view,
            score_from="next", report=report):
        yield


def fp8_skip(rend, n_src, hw=(256, 256), device="cuda"):
    return tuple(n for n in classify(rend, n_src, hw=hw, device=device)
                 if any(p in n for p in FP8_SKIP))


@contextlib.contextmanager
def fp8(rend, n_src, mode="native", hw=(256, 256), device="cuda", verbose=False):
    """mode: native = torch._scaled_mm (deployed), fake = fake quantization (runs on any
    GPU and on CPU), none = BF16. n_src is the source-token count the
    renderer sees at block 0 (views x tokens per view); it only labels layers."""
    if mode == "none":
        yield
        return
    skip = fp8_skip(rend, n_src, hw, device)
    if mode == "native":
        n, _ = scaled_renderer(rend, scope="all", n_src=n_src, a_gran="row", device=device,
                               hw=hw, skip=skip)
        undo = unscale_renderer
    elif mode == "fake":
        n, _ = quantize_renderer(rend, scope="all", n_src=n_src, w_fmt="e4m3", a_fmt="e4m3",
                                 w_gran="row", a_gran="row", w_scale="fp32", a_scale="fp32",
                                 device=device, skip=skip)
        undo = unquantize_renderer
    else:
        raise ValueError(mode)
    if verbose:
        print(f"FP8 ({mode}): {n} Linear quantized, {len(skip)} kept BF16", flush=True)
    try:
        yield n
    finally:
        undo(rend)


@contextlib.contextmanager
def flash(rend, tokens_per_view, n_views=GROUP_VIEWS, fp8_mode="native",
          keep_ratio=PRUNE_RATIO, hw=(256, 256), device="cuda", report=None, verbose=False):
    """Pruning + FP8 for a renderer that reads n_views x tokens_per_view source tokens.
    keep_ratio=1.0 turns pruning off, fp8_mode="none" turns FP8 off."""
    with pruning(rend, tokens_per_view, keep_ratio, report=report), \
            fp8(rend, n_views * tokens_per_view, fp8_mode, hw, device, verbose):
        yield
