"""LoRA adapters on the frozen renderer, as a second thing TTO can optimize.

The feature arm (`dZ`) and this one repair different damage. Section 8 of the
quantization study measured that TTO recovers 88% of *weight* quantization damage and
0% of *activation* damage, and the reason is structural: `dZ` is one fixed vector per
scene, so it can cancel a fixed bias but not an error that is redrawn on every forward.
A renderer adapter moves the weights themselves, which is the axis `dZ` cannot reach.

Two things matter for this project that do not matter in ordinary LoRA:

* **The adapter sits on top of the quantized base**, not the original one -- exactly
  QLoRA's arrangement. `apply` wraps whatever module currently occupies the slot, so
  entering it inside `rend_ctx()` gives `y = QuantLinear(x) + BAx`, and inside
  `kernel_ctx()` gives the same with the real `_scaled_mm` underneath.
* **`dZ` is free at inference and this is not.** Folded back into the weights it costs
  nothing but is requantized, which is error the training never saw; kept separate it is
  exact but adds 68 skinny GEMMs. `merged` measures the first, `apply` the second, and
  the difference between them is the price of deployment.

A and B live outside the wrappers, in a per-scene state dict, because the measurement
contexts swap the renderer's modules in and out several times per scene and the adapter
has to survive that. B starts at zero, so step 0 is the unmodified (quantized) renderer
and every gain is attributable.
"""

import contextlib
import math

import torch
import torch.nn.functional as F

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "proj")


def _targets(rend, names):
    """(parent, child_name, full_name, module) for every slot we adapt.

    Matched by slot NAME, not by type. By the time `apply` runs, the slot holds a
    QuantLinear or a ScaledLinear rather than an nn.Linear -- and neither exposes a
    `.weight` of its own (QuantLinear keeps the original as `.lin`), so a type or
    attribute filter here would silently adapt nothing.
    """
    out = []
    for mod_name, mod in rend.named_modules():
        for child_name, child in mod.named_children():
            if child_name in names:
                full = f"{mod_name}.{child_name}" if mod_name else child_name
                out.append((mod, child_name, full, child))
    return out


def init_state(rend, r=16, alpha=16.0, names=DEFAULT_TARGETS, device="cuda",
               skip=()):
    """Fresh A/B for every adapted layer. Called once per scene.

    Per-scene re-initialization is not optional: TTO fits one scene at a time, and an
    adapter that inherits the previous scene's fit inflates both that scene's baseline
    and its delta.
    """
    state = {"r": r, "alpha": alpha, "names": tuple(names), "ab": {}}
    for _parent, _child, full, child in _targets(rend, names):
        # nn.Linear only. `tgt_embedder.proj` is a Conv2d with a (768, 6, 8, 8) kernel
        # that happens to sit in a slot called `proj`; a name-only match adapts it with
        # a rank-16 factor of the wrong rank and the wrong shape.
        if not isinstance(child, torch.nn.Linear):
            continue
        if any(s in full for s in skip):
            continue
        w = child.weight
        in_f, out_f = w.shape[1], w.shape[0]
        A = torch.zeros(r, in_f, device=device, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        B = torch.zeros(out_f, r, device=device, dtype=torch.float32)
        A.requires_grad_(True)
        B.requires_grad_(True)
        state["ab"][full] = (A, B)
    return state


def params(state):
    out = []
    for A, B in state["ab"].values():
        out += [A, B]
    return out


def n_params(state):
    return sum(p.numel() for p in params(state))


def snapshot(state):
    return {k: (A.detach().clone(), B.detach().clone())
            for k, (A, B) in state["ab"].items()}


class _LoRAWrap(torch.nn.Module):
    def __init__(self, base, A, B, scale):
        super().__init__()
        self.base, self.A, self.B, self.scale = base, A, B, scale

    def forward(self, x):
        out = self.base(x)
        d = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale
        return out + d.to(out.dtype)


@contextlib.contextmanager
def apply(rend, state, ab=None):
    """Wrap the adapted slots for the duration of the block, then restore them.

    `ab` defaults to the live (trainable) tensors; pass a snapshot to evaluate an
    earlier step. Whatever module is in the slot on entry becomes `base`, so the
    adapter composes with the fake-quant surrogate and the real FP8 kernel alike.
    """
    if state is None:
        yield
        return
    ab = state["ab"] if ab is None else ab
    scale = state["alpha"] / state["r"]
    undo = []
    for parent, child_name, full, child in _targets(rend, state["names"]):
        if full not in ab:
            continue
        A, B = ab[full]
        setattr(parent, child_name, _LoRAWrap(child, A, B, scale))
        undo.append((parent, child_name, child))
    try:
        yield
    finally:
        for parent, child_name, child in undo:
            setattr(parent, child_name, child)


@contextlib.contextmanager
def merged(rend, state, ab=None):
    """Fold BA into the base weights for the duration of the block.

    This is the deployable form: the renderer has the same shape and the same layer
    count as before, so inference costs exactly what it cost without LoRA. The catch is
    that quantization now sees W + BA rather than W, and the adapter was trained against
    the quantized W. Enter this OUTSIDE the quantization context so the fold happens in
    BF16 and the quantizer sees the merged weight, which is what shipping it would do.
    """
    if state is None:
        yield
        return
    ab = state["ab"] if ab is None else ab
    scale = state["alpha"] / state["r"]
    undo = []
    with torch.no_grad():
        for _parent, _child, full, child in _targets(rend, state["names"]):
            if full not in ab:
                continue
            if not hasattr(child, "weight") or child.weight.dim() != 2:
                raise RuntimeError(
                    f"merged() needs the plain Linear in slot {full}; enter it outside "
                    "the quantization context so the quantizer sees the merged weight")
            A, B = ab[full]
            dW = (B.float() @ A.float()) * scale
            undo.append((child, child.weight.detach().clone()))
            child.weight.add_(dW.to(child.weight.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for child, w in undo:
                child.weight.copy_(w)
