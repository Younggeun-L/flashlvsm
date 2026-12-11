"""Fake-quantize the renderer's Linear GEMMs, so the quality cost of an FP8/FP4 renderer
can be measured before any kernel work.

Two rules shape this, both from the hardware rather than from taste:

* **Blocks run along the reduction dimension.** In y_mn = sum_k x_nk w_mk a scale only
  factors out of the dot product if it is constant over k, or piecewise constant over
  contiguous blocks of k (which is exactly what an MX tensor core consumes). A scale that
  varies *per* k sits inside the sum and cannot be implemented as a scaled GEMM. So every
  granularity here reduces over the last axis: features for activations, in_features for
  weights. `torch.nn.functional.ScalingType` on this build offers TensorWise, RowWise and
  BlockWise1x{16,32,128} -- note there is no per-channel option, for this reason.
* **Weights are quantized because the GEMM needs both operands in the format**, not to
  save space. The renderer is 92.5M params, trivial next to the tokens. W stays frozen
  and W_q is computed once (Quantization-Aware_TTO.md section 9).

Scope splits, measured on this checkpoint (6 blocks, 91 Linear layers, 8 kept views):

    source path   32 layers   758.30 GFLOPs/target   87%
    target path   59 layers   114.29 GFLOPs/target   13%

The split is not what the module names suggest -- `cross_attn_rec.q_proj` and `.proj`
process the 10368 source tokens while `k_proj`/`v_proj` in the same module process the
1028 target ones, and `cross_attn_x` is the mirror image. Scope is therefore assigned by a
dry run that records each layer's actual input length, never by name.
"""

import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F

FMT_MAX = {"e4m3": 448.0, "e5m2": 57344.0, "fp4": 6.0}
_FP4 = {}


def _fp4_grid(device):
    if device not in _FP4:
        g = torch.tensor([0.0, .5, 1., 1.5, 2., 3., 4., 6.], device=device)
        _FP4[device] = (g, (g[1:] + g[:-1]) / 2)
    return _FP4[device]


def _round(zs, fmt):
    # e4m3fn has no inf -- out-of-range casts to NaN instead of saturating; e5m2 goes to
    # inf. An amax scale never exceeds the limit but e8m0 rounding and clipping can.
    if fmt == "e4m3":
        return zs.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    if fmt == "e5m2":
        return zs.clamp(-57344.0, 57344.0).to(torch.float8_e5m2).float()
    if fmt == "fp4":
        g, mid = _fp4_grid(zs.device)
        return torch.sign(zs) * g[torch.bucketize(zs.abs().clamp_max(g[-1]), mid)]
    raise ValueError(fmt)


def _scale_from_amax(amax, fmt, scale_fmt):
    """amax -> the scale actually stored, in the precision the format stores it in."""
    s = (amax / FMT_MAX[fmt]).clamp_min(1e-30)
    if scale_fmt == "fp32":
        return s
    if scale_fmt == "e8m0":
        # MXFP8/MXFP4 store a power-of-two exponent only. Rounding the exponent *up*
        # keeps x/s inside the format's range, at the cost of up to 2x coarser steps --
        # which is precisely why an fp32-scale block32 number is an optimistic stand-in
        # for MXFP4 rather than a measurement of it.
        return torch.pow(2.0, torch.ceil(torch.log2(s)))
    if scale_fmt == "e4m3":
        # NVFP4-style two level: one fp32 tensor scale, then an e4m3 scale per block.
        g = (s.max() / 448.0).clamp_min(1e-30)
        return (s / g).to(torch.float8_e4m3fn).float() * g
    raise ValueError(scale_fmt)


def fq(x, fmt, gran, scale_fmt="fp32", ste=False):
    """Fake-quantize over the LAST axis (the reduction axis). x: (..., K).

    `ste` matters whenever this sits on a path that is differentiated. Without it the
    rounding contributes no gradient, but the scale still does -- it is an amax of x --
    so the backward pass returns a signal that flows through one element per group and
    has nothing to do with the quantization. That is worse than no gradient: measured on
    the attention path it drove TTO to -107% and -565% recovery. With `ste` the op is an
    identity in the backward pass, which is what a quantization-aware setup wants.
    """
    if fmt is None:
        return x
    xf = x.float()
    if gran == "tensor":
        a = xf.abs().amax()
    elif gran == "row":
        a = xf.abs().amax(-1, keepdim=True)
    elif gran.startswith("block"):
        b = int(gran[5:])
        K = xf.shape[-1]
        if K % b:
            return fq(x, fmt, "row", scale_fmt)          # ragged: fall back per row
        xb = xf.unflatten(-1, (K // b, b))
        s = _scale_from_amax(xb.abs().amax(-1, keepdim=True), fmt, scale_fmt)
        q = (_round(xb / s, fmt) * s).flatten(-2).to(x.dtype)
        return x + (q - x).detach() if ste else q
    else:
        raise ValueError(gran)
    s = _scale_from_amax(a, fmt, scale_fmt)
    q = (_round(xf / s, fmt) * s).to(x.dtype)
    return x + (q - x).detach() if ste else q


class QuantLinear(nn.Module):
    """Drop-in for nn.Linear that simulates a low-precision GEMM.

    The weight is quantized once at construction (it is frozen); the activation is
    quantized on every forward, which is what a dynamic-scaling kernel does.
    """

    def __init__(self, lin, w_fmt="e4m3", a_fmt="e4m3", w_gran="block32", a_gran="row",
                 w_scale="fp32", a_scale="fp32", smooth=None):
        super().__init__()
        self.lin = lin
        # `smooth` is a per-input-channel scale s with x W^T == (x/s)(W s)^T. Folding it
        # in before quantization moves the hard part of the activation into the weight,
        # which is the trade this renderer wants (see calibrate_smooth).
        self.register_buffer("smooth", None if smooth is None
                             else smooth.to(lin.weight.dtype).reshape(1, -1))
        # Weights and activations get independent formats. They behave nothing alike:
        # measured on this renderer at fp4/block32, weight-only costs 1.50 dB over the
        # source path while activation-only costs 3.81 dB. Weights are well conditioned
        # and quantized once; activations come straight off a LayerNorm with their
        # outliers intact and their error compounds through six blocks. So a mixed
        # setting (fp4 weights, fp8 activations) is a real operating point, not a
        # curiosity.
        self.a_fmt, self.a_gran, self.a_scale = a_fmt, a_gran, a_scale
        with torch.no_grad():
            w0 = lin.weight.data
            if self.smooth is not None:
                w0 = w0 * self.smooth                      # (out, in) * (1, in)
            self.register_buffer("w_eff", w0.clone() if w_fmt is None else None)
            self.register_buffer(
                "wq", None if w_fmt is None
                else fq(w0, w_fmt, w_gran, w_scale).to(lin.weight.dtype))

    def forward(self, x):
        if self.smooth is not None:
            x = x / self.smooth
        xq = fq(x, self.a_fmt, self.a_gran, self.a_scale, ste=True) if self.a_fmt else x
        w = self.w_eff if self.wq is None else self.wq
        return F.linear(xq, w, self.lin.bias)


@torch.no_grad()
def classify(rend, n_src, hw=(256, 256), device="cuda", with_len=False):
    """Dry run once; return {name: 'source'|'target'} by actual input length.

    With `with_len`, also return {name: token count} -- the recipe picker needs the
    actual M, not just which path the layer sits on, because the same layer wants a
    different format at a different render resolution.
    """
    rec = {}
    hs = []

    def mk(n):
        def f(m, i, o):
            rec.setdefault(n, i[0].shape[-2])
        return f

    for n, m in rend.named_modules():
        if isinstance(m, nn.Linear):
            hs.append(m.register_forward_hook(mk(n)))
    tok = torch.zeros(1, n_src, 768, device=device, dtype=torch.bfloat16)
    rays = torch.zeros(1, 1, 6, *hw, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rend(tok, rays)
    for h in hs:
        h.remove()
    lab = {n: ("source" if L == n_src else "target") for n, L in rec.items()}
    return (lab, dict(rec)) if with_len else lab


def in_scope(name, path, scope):
    """scope: all | source | target | attn | mlp | source_attn | source_mlp | ..."""
    is_mlp = ".mlp" in name
    parts = set(scope.split("_"))
    if "all" in parts:
        return True
    if ("source" in parts or "target" in parts) and path not in parts:
        return False
    if "attn" in parts and is_mlp:
        return False
    if "mlp" in parts and not is_mlp:
        return False
    return True


@torch.no_grad()
def calibrate_smooth(rend, feed, alpha=0.5, device="cuda"):
    """Per-input-channel scales that migrate activation outliers into the weights.

    For any positive s along the reduction axis, x W^T = (x/s)(W s)^T exactly, so s
    changes nothing mathematically -- but it changes what each operand has to represent.
    SmoothQuant picks s_j = amax_x(j)^alpha / amax_W(j)^(1-alpha), flattening the
    activation and roughening the weight.

    Everyone else keeps alpha near 0.5 because both operands cost the same to damage.
    Here they do not: measured on this renderer, TTO recovers 88% of weight-quantization
    damage and 47% of activation damage, so alpha above 0.5 trades a loss we can repair
    for one we cannot. That asymmetry is the reason to run this at all.

    `feed` is a callable taking the renderer and running one or more real renders; the
    activation statistics have to come from real inputs, not noise.
    """
    amax = {}
    hs = []

    def mk(n):
        def pre(m, inp):
            x = inp[0].detach()
            a = x.abs().reshape(-1, x.shape[-1]).amax(0).float()
            amax[n] = a if n not in amax else torch.maximum(amax[n], a)
        return pre

    for n, m in rend.named_modules():
        if isinstance(m, nn.Linear):
            hs.append(m.register_forward_pre_hook(mk(n)))
    feed(rend)
    for h in hs:
        h.remove()

    out = {}
    for n, m in rend.named_modules():
        if not isinstance(m, nn.Linear) or n not in amax:
            continue
        wmax = m.weight.data.abs().amax(0).float().clamp_min(1e-5)   # per input channel
        xmax = amax[n].clamp_min(1e-5)
        sc = (xmax ** alpha) / (wmax ** (1.0 - alpha))
        # A scale below 1 sharpens the activation instead of flattening it, which is the
        # opposite of the point; and an unbounded one pushes the weight out of range.
        out[n] = sc.clamp(1e-2, 1e2).to(m.weight.dtype)
    return out


def quantize_renderer(rend, scope="all", n_src=10368, w_fmt="e4m3", a_fmt="e4m3",
                      w_gran="block32", a_gran="row", w_scale="fp32", a_scale="fp32",
                      device="cuda", skip=(), smooth=None):
    """Replace the in-scope nn.Linear layers with QuantLinear. Returns (n_wrapped, info).

    `w_fmt`/`a_fmt` of None leaves that operand in BF16, which is how weight-only and
    activation-only are expressed.

    `skip` holds layer names to leave alone. Per-layer sensitivity is wildly uneven --
    the six worst layers are all in block 0 and carry 1.8 dB of the whole renderer's
    1.92, for under 3% of its FLOPs -- so excluding a handful is the difference between
    a usable operating point and an unusable one.
    """
    cls = classify(rend, n_src, device=device)
    skip = set(skip)
    picked = [n for n in cls if in_scope(n, cls[n], scope) and n not in skip]
    for n in picked:
        parent = rend.get_submodule(n.rsplit(".", 1)[0]) if "." in n else rend
        attr = n.rsplit(".", 1)[-1]
        lin = getattr(parent, attr)
        setattr(parent, attr, QuantLinear(
            lin, w_fmt, a_fmt, w_gran, a_gran, w_scale, a_scale,
            smooth=None if smooth is None else smooth.get(n)).to(device))
    return len(picked), dict(scope=scope, n_wrapped=len(picked), n_total=len(cls),
                             n_skipped=len(skip),
                             n_source=sum(v == "source" for v in cls.values()))


def unquantize_renderer(rend):
    """Put the original nn.Linear layers back."""
    todo = [(n, m) for n, m in rend.named_modules() if isinstance(m, QuantLinear)]
    for n, m in todo:
        parent = rend.get_submodule(n.rsplit(".", 1)[0]) if "." in n else rend
        setattr(parent, n.rsplit(".", 1)[-1], m.lin)
    return len(todo)


# ---------------------------------------------------------------------------------------
# native FP8 path: this is where an actual speed-up can come from
# ---------------------------------------------------------------------------------------

# ScalingType / SwizzleType exist only in torch 2.9+. They are used only by the NVFP4 /
# MXFP8 native kernel paths below, not by the row-wise FP8, view selection, LoRA TTO or
# fake-quant paths. So a failed import does not fail the module; using that path raises.
try:
    from torch.nn.functional import ScalingType, SwizzleType      # noqa: E402
    _ST = {k: int(v) for k, v in ScalingType.__members__.items()}
    _SW = {k: int(v) for k, v in SwizzleType.__members__.items()}
except ImportError:                                               # torch < 2.9
    class _NeedsNewerTorch(dict):
        def __missing__(self, k):
            raise RuntimeError(
                f"native FP8/NVFP4 kernel path needs torch>=2.9 "
                f"(ScalingType.{k}); this env has " + __import__("torch").__version__
                + ". The fake-quant / BF16 paths are not affected.")
    _ST, _SW = _NeedsNewerTorch(), _NeedsNewerTorch()


def _round_up(x, m):
    return (x + m - 1) // m * m


# Each quantization preamble is compiled per (shape, dtype). The renderer presents
# several: K in {768, 3072}, M in {target tokens, 10368}, weights at construction, and
# both operand dtypes. The default limit of 8 is reached partway through a render, after
# which dynamo stops compiling and silently falls back to eager for the rest -- which is
# how MXFP8 and NVFP4 came to measure *slower* than BF16 end to end while their GEMMs
# were 2-6x faster. Specialised kernels for every shape cost a few seconds of compile.
for _attr in ("recompile_limit", "cache_size_limit"):
    if hasattr(torch._dynamo.config, _attr):
        setattr(torch._dynamo.config, _attr, 256)
torch._dynamo.config.accumulated_recompile_limit = max(
    getattr(torch._dynamo.config, "accumulated_recompile_limit", 0), 1024)


def _maybe_compile(fn):
    """Compile for eager callers; stay plain inside an outer torch.compile.

    A nested @torch.compile inside a compiled renderer is a graph break, and the
    recompiles cost far more than the fusion saves: 36.6 ms/render against 6.9 ms for
    the same FP8 config without the nesting. When the caller is already compiling,
    inductor fuses this preamble into the surrounding graph by itself.
    """
    compiled = torch.compile(fn, dynamic=False)

    def dispatch(*a, **kw):
        return (fn if torch.compiler.is_compiling() else compiled)(*a, **kw)

    dispatch.__name__ = fn.__name__
    return dispatch


@_maybe_compile
def _quant_rowwise(x, maxv):
    """amax -> divide -> cast, fused. Unfused this preamble costs more than the GEMM
    saves (K=3072: bf16 0.285 ms, naive fp8 0.712, fused 0.157)."""
    s = (x.abs().amax(-1, keepdim=True).float() / maxv).clamp_min(1e-30)
    return (x / s.to(x.dtype)).to(torch.float8_e4m3fn), s


@_maybe_compile
def _quant_mx(x, maxv):
    """MXFP8: e4m3 values, one e8m0 (power-of-two) scale per 32 along the reduction axis,
    laid out for SWIZZLE_32_4_4 -- tiles of 128 rows x 4 scale columns ordered [32][4][4],
    padded to those multiples. Getting this layout wrong is why a naive (M, K/32) scale
    tensor is rejected even though its element count is right."""
    R, K = x.shape
    xb = x.float().view(R, K // 32, 32)
    # ceil, not round: rounding lets half the blocks pick a scale that is too small, and
    # the resulting clipping costs far more than the wasted mantissa bit (measured end to
    # end: ceil -1.83 dB, round -6.76 dB over the whole renderer).
    e = torch.ceil(torch.log2(xb.abs().amax(-1, keepdim=True).clamp_min(1e-30) / maxv))
    e = e.clamp(-127, 127)
    q = (xb / torch.pow(2.0, e)).clamp(-maxv, maxv).to(torch.float8_e4m3fn).view(R, K)
    return q, _swizzle_scales((e.squeeze(-1) + 127).to(torch.uint8), R, K // 32)


# E2M1 is 1 sign + 2 exponent + 1 mantissa bit, so the 8 magnitudes it can hold are
# 0, .5, 1, 1.5, 2, 3, 4, 6 -- and the index into that list *is* the 3-bit code. Bucketing
# on the midpoints therefore yields the encoded nibble directly, with no lookup table and
# no (R, K, 8) distance tensor: at M=10368, K=3072 that intermediate alone is 254M
# elements, which costs more than the GEMM it is preparing.
_E2M1_EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FP4_MAX = 6.0
_EDGE_CACHE = {}


def _e2m1_edges(device):
    """The bucket boundaries, built once per device.

    Building them inside forward() copies CPU->CUDA, which CUDA graph capture rejects
    outright ("Cannot copy between CPU and CUDA tensors during CUDA graph capture").
    The renderer is launch-bound and only reaches its real speed under a graph, so a
    quantizer that cannot be captured is a quantizer that cannot be deployed.
    """
    t = _EDGE_CACHE.get(device)
    if t is None:
        t = torch.tensor(_E2M1_EDGES, device=device, dtype=torch.float32)
        _EDGE_CACHE[device] = t
    return t


@_maybe_compile
def _quant_nvfp4(x, gs=None):
    """NVFP4: E2M1 values, one E4M3 scale per 16 along K, one FP32 global scale.

    The block scale is itself stored in E4M3, which tops out at 448, so the global scale
    exists to bring the per-block amax inside that range before the cast. Weights pass
    their own `gs` back in at inference so the scale is fixed, not recomputed per call.
    """
    R, K = x.shape
    xb = x.float().view(R, K // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    if gs is None:
        gs = (amax.max() / (ScaledLinear.MAX * FP4_MAX)).clamp_min(1e-30)
    bs = (amax / FP4_MAX / gs).clamp(1e-30, ScaledLinear.MAX).to(torch.float8_e4m3fn)
    v = (xb / (bs.float() * gs)).clamp(-FP4_MAX, FP4_MAX)
    # The E2M1 code is just how many grid boundaries the magnitude passes, so seven
    # comparisons give it directly. torch.bucketize runs a binary search per element
    # instead, which at M=10368, K=3072 costs 0.86 ms against 0.25 ms for the compares
    # once inductor fuses them into one pass. `>` (not `>=`) reproduces bucketize's tie
    # handling exactly, so the accuracy already measured for this quantizer carries over.
    a = v.abs()
    nib = torch.zeros_like(a, dtype=torch.uint8)
    for _e in _E2M1_EDGES:
        nib += (a > _e).to(torch.uint8)
    nib = (nib | ((v < 0).to(torch.uint8) << 3)).view(R, K)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
    sw = _swizzle_scales(bs.squeeze(-1).view(torch.uint8), R, K // 16)
    return packed.view(torch.float4_e2m1fn_x2), sw.view(torch.float8_e4m3fn), gs


def _swizzle_scales(sc, R, nblk):
    """Pad to 128-row x 4-column tiles and reorder for SWIZZLE_32_4_4.

    Getting this wrong is why a naive (R, nblk) scale tensor is rejected even though its
    element count is right."""
    Mp, Kp = _round_up(R, 128), _round_up(nblk, 4)
    pad = torch.zeros(Mp, Kp, dtype=torch.uint8, device=sc.device)
    pad[:R, :nblk] = sc
    return pad.view(Mp // 128, 4, 32, Kp // 4, 4).permute(0, 3, 2, 1, 4).reshape(-1)


class ScaledLinear(nn.Module):
    """nn.Linear backed by a real low-precision tensor-core GEMM.

    Two recipes, chosen per layer because neither wins everywhere (measured, preamble
    included, at the renderer's own shapes):

                            bf16     fp8 row      mxfp8
        attn proj K768 N768  0.079  0.060 1.30x  0.084 0.94x
        mlp fc1  K768 N3072  0.234  0.136 1.72x  0.094 2.49x
        mlp fc2  K3072 N768  0.285  0.157 1.81x  0.121 2.37x

    MXFP8's GEMM is 3.4x BF16 but its preamble carries a block reduction and the swizzle,
    which a 768x768 layer cannot amortise.

    **Row-wise is the default anyway, because on this hardware MX is the worse recipe.**
    MX has the finer granularity (32 values per scale vs a whole row) but its scale is
    E8M0 -- powers of two only -- so the scale overshoots by up to 2x and eats roughly
    half of e4m3's three mantissa bits. Row-wise carries an exact fp32 scale. Measured end
    to end on 3 scenes with BF16 tokens:

        renderer        row-wise    MX where it fits
        source (32)      -0.124        -0.629
        all (91)         -0.645        -1.832
        speed            1.35/1.47x    1.35/1.47x   (identical)

    So MX buys nothing here: same wall clock, three times the damage. `a_gran="mx"`
    forces it for the ablation; "auto" and "row" both give the row-wise path.
    """

    MAX = 448.0

    RECIPES = ("row", "mx", "nvfp4")

    @staticmethod
    def pick(K, N, M):
        """Cheapest recipe for a GEMM of this shape and token count (measured, RTX 5090).

        NVFP4 halves the operand bytes against MXFP8 but carries twice as many block
        scales (one per 16 values, not 32), so it only pays once the GEMM is large enough
        to amortise them. Times in ms:

            K=768 N=768     M=1028  row .015  mx .018  nv .029
                            M=4493  row .027  mx .018  nv .030
                            M=8164  row .037  mx .021  nv .030
            K=768 N=3072    M=1028  row .027  mx .018  nv .030
                            M=4493  row .066  mx .039  nv .030
                            M=8164  row .107  mx .066  nv .041
            K=3072 N=768    M=1028  row .025  mx .023  nv .030
                            M=4493  row .078  mx .046  nv .031
                            M=8164  row .116  mx .069  nv .041

        So the 3072-wide MLP GEMMs cross to NVFP4 near M=2048, while the 768x768
        attention projections stay on MXFP8 until M is very large. M is the runtime token
        count, which means the same layer takes a different recipe at a different render
        resolution -- source layers see a fixed 10368, target layers see (H/8)x(W/8).
        """
        # NVFP4 is deliberately absent. Its GEMM is the fastest of the three (2.5-6.6x
        # BF16 at M=10368) but its preamble -- nibble packing plus the SWIZZLE_32_4_4
        # permute, both on every forward -- costs more than the GEMM saves: measured end
        # to end under a CUDA graph it renders at 0.98x BF16 at 960x544 -- and that is
        # *after* compiling the preamble, which lifted it from 0.57x. The nibble packing
        # and the SWIZZLE_32_4_4 permute still cost more than the 2.5-6.6x GEMM saves.
        # Ask for it by name to study it; do not let `auto` pick it until the preamble
        # is fused into the op that produces the activation.
        if K % 32 == 0 and max(K, N) >= 3072 and M >= 2048:
            return "mx"
        return "row"

    def __init__(self, lin, a_gran="row", M=None, mx_min_work=768 * 1536):
        super().__init__()
        self._orig = lin
        w = lin.weight.data.float()                            # (out, in)
        N, K = w.shape
        if a_gran == "auto":
            a_gran = self.pick(K, N, M if M is not None else 0)
        self.recipe = a_gran
        self.use_mx = a_gran == "mx" and K % 32 == 0
        self.use_nv = a_gran == "nvfp4" and K % 16 == 0
        if self.use_nv:
            wq, wsw, wg = _quant_nvfp4(w.to(torch.bfloat16))
            self.register_buffer("wq", wq)
            self.register_buffer("ws", wsw)
            self.register_buffer("wg", wg.reshape(1).float())
        elif self.use_mx:
            wq, wsw = _quant_mx(w.to(torch.bfloat16), self.MAX)
            self.register_buffer("wq", wq)
            self.register_buffer("ws", wsw.view(torch.float8_e8m0fnu))
        else:
            ws = (w.abs().amax(-1, keepdim=True) / self.MAX).clamp_min(1e-30)
            self.register_buffer("wq", (w / ws).to(torch.float8_e4m3fn))
            self.register_buffer("ws", ws.t().contiguous().float())
        self.register_buffer("bias", None if lin.bias is None
                             else lin.bias.data.to(torch.bfloat16))

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1])
        if self.use_nv:
            xq, xsw, xg = _quant_nvfp4(xf)
            # Both operands must carry the same scale-list shape: a global scale on one
            # side only is rejected as an invalid scaling configuration.
            st = [_ST["BlockWise1x16"], _ST["TensorWise"]]
            sw = [_SW["SWIZZLE_32_4_4"], _SW["NO_SWIZZLE"]]
            out = torch._scaled_mm_v2(
                xq, self.wq.t(), [xsw, xg.reshape(1).float()], st, sw,
                [self.ws, self.wg], st, sw, self.bias, torch.bfloat16)
        elif self.use_mx:
            xq, xsw = _quant_mx(xf, self.MAX)
            out = torch._scaled_mm_v2(
                xq, self.wq.t(), [xsw.view(torch.float8_e8m0fnu)],
                [_ST["BlockWise1x32"]], [_SW["SWIZZLE_32_4_4"]],
                [self.ws], [_ST["BlockWise1x32"]], [_SW["SWIZZLE_32_4_4"]],
                self.bias, torch.bfloat16)
        else:
            xq, xs = _quant_rowwise(xf, self.MAX)
            out = torch._scaled_mm(xq, self.wq.t(), scale_a=xs, scale_b=self.ws,
                                   bias=self.bias, out_dtype=torch.bfloat16)
        return out.reshape(*shp[:-1], out.shape[-1])


def scaled_renderer(rend, scope="all", n_src=10368, a_gran="auto", device="cuda",
                    hw=(256, 256), skip=()):
    """Swap in real low-precision GEMMs over `scope`. Returns (n_wrapped, info).

    `hw` matters: it sets the target token count the dry run observes, and with
    a_gran="auto" that count decides each layer's recipe.
    """
    cls, lens = classify(rend, n_src, hw=hw, device=device, with_len=True)
    skip = set(skip)
    picked = [n for n in cls if in_scope(n, cls[n], scope) and n not in skip]
    done, recipes = [], {}
    for n in picked:
        parent = rend.get_submodule(n.rsplit(".", 1)[0]) if "." in n else rend
        attr = n.rsplit(".", 1)[-1]
        lin = getattr(parent, attr)
        try:
            sl = ScaledLinear(lin, a_gran, M=lens[n]).to(device)
            setattr(parent, attr, sl)
            done.append(n)
            recipes[sl.recipe] = recipes.get(sl.recipe, 0) + 1
        except Exception as e:                       # shape not supported by the kernel
            print(f"  [scaled_mm skip] {n}: {str(e)[:70]}")
    return len(done), dict(scope=scope, n_wrapped=len(done), n_total=len(cls),
                           recipes=recipes)


def unscale_renderer(rend):
    todo = [(n, m) for n, m in rend.named_modules() if isinstance(m, ScaledLinear)]
    for n, m in todo:
        parent = rend.get_submodule(n.rsplit(".", 1)[0]) if "." in n else rend
        setattr(parent, n.rsplit(".", 1)[-1], m._orig)
    return len(todo)
