"""Cut source tokens once, mid-renderer, by a cross-attention score.

Ported from the layer-2 pruner in `NOTE/layer2_qk_source_pruning.md`, which was written
for a 12-block renderer. This one has 6 blocks, so "block 2 of 12" does not transfer and
the cut layer has to be re-chosen by measurement -- hence `layer` is a parameter here and
not a constant.

Why this belongs with the quantization work: cross-attention is linear in the source
token count, and at 960x544 attention is 57% of the FP8 render. Halving the source stream
takes a bite out of the one term that FP8 GEMMs cannot touch.

The score is the pre-softmax cross-attention logit averaged over queries. It is cheap for
a structural reason: the logit is linear in q, so the mean over queries of the logit
equals the logit of the mean query, and the attention matrix is never formed. It is
computed from the projections of the block *before* the cut, which has already seen the
full source stream; scoring with the block that has not run yet measures something else.
"""

import contextlib

import einops
import torch
import torch.nn.functional as F


@torch.no_grad()
def mean_query_logit(block, x, rec_tokens, n_registers, head_agg="sum"):
    """One score per source token: the query-averaged pre-softmax logit, aggregated over heads.

    `head_agg` decides how the per-head logits are combined, and the choice is not free.
    A head's attention is softmax over sources, which is shift-invariant: adding a constant
    to one head changes nothing about what that head attends to. Summing is invariant to
    such offsets (they shift every source alike); a max or a ReLU-then-sum is not, and the
    measured per-head offsets here span 13 logits, so those variants let a quantity with no
    effect on attention move the ranking. "softmax" removes the cancellation the sum can
    suffer *without* giving up that invariance, by applying the non-linearity attention
    actually uses before combining heads.
    """
    attn = block.cross_attn_x
    q = attn.q_proj(block.norm2_x(x[:, n_registers:]))      # target queries, registers out
    k = attn.k_proj(block.norm1_rec(rec_tokens))            # source keys
    q = einops.rearrange(q, "b n (h d) -> b h n d", d=attn.head_dim)
    k = einops.rearrange(k, "b s (h d) -> b h s d", d=attn.head_dim)
    if attn.use_qk_norm:                    # RMSNorm on head-shaped tensors, matching the
        q, k = attn.q_norm(q), attn.k_norm(k)   # real attention path
    if head_agg == "head_mean":                             # E: heads merged first
        # Average over the head axis BEFORE the product, so the twelve heads' query and
        # key vectors collapse into one pair. This is not a re-weighting of the per-head
        # logits -- those are never formed -- so a source token that one head attends to
        # strongly and the rest ignore no longer registers at all. It is the cheapest
        # possible score and the one that discards the most.
        qh, kh = q.mean(dim=1), k.mean(dim=1)               # (B, N, D), (B, S, D)
        return torch.einsum("bd,bsd->bs",
                            qh.mean(dim=1) * attn.head_dim ** -0.5, kh)
    q_mean = q.mean(dim=2)                                  # (B, H, D)
    if head_agg == "sum":                                   # A: the original
        return torch.einsum("bhd,bhsd->bs", q_mean * attn.head_dim ** -0.5, k)
    per_head = torch.einsum("bhd,bhsd->bhs", q_mean * attn.head_dim ** -0.5, k)
    if head_agg == "softmax":                               # D
        return torch.softmax(per_head.float(), dim=-1).sum(dim=1)
    if head_agg == "max":                                   # B
        return per_head.amax(dim=1)
    if head_agg == "positive_sum":                          # C
        return per_head.clamp_min(0).sum(dim=1)
    raise ValueError(f"unknown head_agg {head_agg!r}")


@torch.no_grad()
@torch.no_grad()
def headsum_attention_mass(block, x, rec_tokens, n_registers):
    """Every target query kept, heads summed exactly, one (T, S) matrix.

    Concatenating the heads and taking one dot product *is* the sum of the per-head
    logits -- sum_h q_h.k_h = q_full.k_full -- so the head axis costs nothing to get
    right. Averaging q and k over heads instead adds the H(H-1) cross terms q_h.k_h'
    between unrelated head subspaces, which is why that variant measures about 2 dB
    below the plain query-mean score once the redundancy penalty is off (22.11 against
    24.23 here, 32 scenes).

    What is still approximate is the softmax: attention normalises per head, and this
    normalises the head-summed logit once. That is an approximation of the right
    quantity rather than a different one, and it keeps the matrix at (B, T, S) instead
    of (B, H, T, S) -- 42 MB instead of 500 MB at T=1024, S=10368.
    """
    attn = block.cross_attn_x
    q = attn.q_proj(block.norm2_x(x[:, n_registers:]))
    k = attn.k_proj(block.norm1_rec(rec_tokens))
    if attn.use_qk_norm:                    # per head, matching the real attention path
        q = einops.rearrange(attn.q_norm(
            einops.rearrange(q, "b n (h d) -> b h n d", d=attn.head_dim)),
            "b h n d -> b n (h d)")
        k = einops.rearrange(attn.k_norm(
            einops.rearrange(k, "b s (h d) -> b h s d", d=attn.head_dim)),
            "b h s d -> b s (h d)")
    logits = torch.einsum("btc,bsc->bts", q * (attn.head_dim ** -0.5), k)
    return torch.softmax(logits.float(), dim=-1).sum(dim=1)


@torch.no_grad()
def attn_mass_logit(block, x, rec_tokens, n_registers, temp=1.0):
    """One score per source token: the attention mass it actually receives.

    mean_query_logit averages the raw logits over queries, which is exact and free --
    the logit is linear in q, so the mean of the logits equals the logit of the mean
    query and the T_q x T_s matrix is never formed. But that linearity is also what the
    approximation costs: a source token that dominates fifty queries and is ignored by
    the rest has the same mean as one that is mildly useful everywhere, while attention
    -- a softmax over sources, per query -- would give the first far more mass.

    Here the softmax runs before the average, so the matrix has to be materialised:
    (B, H, T_q, T_s), which at 1024 queries and 10368 sources is 254 MB in bf16 and
    about 2% of the renderer's linear FLOPs.
    """
    attn = block.cross_attn_x
    q = attn.q_proj(block.norm2_x(x[:, n_registers:]))
    k = attn.k_proj(block.norm1_rec(rec_tokens))
    q = einops.rearrange(q, "b n (h d) -> b h n d", d=attn.head_dim)
    k = einops.rearrange(k, "b s (h d) -> b h s d", d=attn.head_dim)
    if attn.use_qk_norm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    logits = torch.einsum("bhnd,bhsd->bhns", q * attn.head_dim ** -0.5, k)
    p = torch.softmax(logits.float() / temp, dim=-1)          # per query, over sources
    return p.mean(dim=(1, 2))                                  # (B, S)


def redundancy_score(src, imp, tokens_per_view, lam, center=False,
                     sim_geo=None, w_geo=0.0):
    """Penalise a view for being already covered by a *more important* view.

    Importance measures "does the decoder look here", not "is this the only place to
    look", and the two come apart exactly when views overlap. Three asymmetries carry the
    idea and each one matters:

    * strictly higher only -- self and exact ties excluded, so two identical views do not
      both die; the more important keeps penalty 0 and only the lesser yields, and a
      similarity cluster is never emptied;
    * amax, not a sum -- only the single most-similar higher view counts, because the
      claim is "someone already covers me", not "my neighbourhood is crowded";
    * clamp at 0 -- cosine can be negative, and an anti-similar view earns no bonus; the
      term only ever removes budget.

    The penalty is one scalar per view broadcast to its tokens, so ranking *within* a view
    is untouched: this reallocates budget *between* views, ahead of the same global top-k.
    """
    b, n_src = imp.shape
    n_views = n_src // tokens_per_view
    if n_views * tokens_per_view != n_src:
        raise RuntimeError(
            f"redundancy needs view-major source: {n_src} is not a multiple of "
            f"{tokens_per_view}")

    feat = src.reshape(b, n_views, tokens_per_view, -1).mean(dim=2).float()
    if center:
        # 97.8% of a view's mean feature is shared by every view, so the raw cosines sit
        # in 0.87-0.99 and the penalty is nearly constant -- it separates the single most
        # important view from the rest rather than measuring who covers whom. Subtracting
        # the across-view mean first spreads the cosines over -0.87..+0.86.
        feat = feat - feat.mean(dim=1, keepdim=True)
    feat = F.normalize(feat, dim=-1)
    sim = torch.bmm(feat, feat.transpose(1, 2))                  # (B, V, V) cosine
    if w_geo > 0.0 and sim_geo is not None:
        # Camera overlap in place of (or blended with) feature overlap. Both are
        # cosine-like with 1 on the diagonal, so the blend and lambda stay on one scale.
        if sim_geo.shape[-1] != sim.shape[-1]:
            raise RuntimeError(f"geo sim has {sim_geo.shape[-1]} views, stream has "
                               f"{sim.shape[-1]}")
        sim = (1.0 - w_geo) * sim + w_geo * sim_geo.to(sim.dtype)

    view_imp = imp.reshape(b, n_views, tokens_per_view).mean(dim=-1)
    higher = view_imp.unsqueeze(1) > view_imp.unsqueeze(2)       # strictly higher
    penalty = sim.masked_fill(~higher, float("-inf")).amax(dim=-1)
    penalty = penalty.clamp_min(0.0)                             # -inf rows -> 0

    lo, hi = imp.amin(dim=1, keepdim=True), imp.amax(dim=1, keepdim=True)
    imp_norm = (imp - lo) / (hi - lo + 1e-8)     # so lambda reads on the cosine's scale
    return imp_norm - lam * penalty.repeat_interleave(tokens_per_view, dim=1)


def summarize_dropped(dropped, drop_score, drop_idx, n_summary, tokens_per_view,
                     mode="rank", weight="score", renorm=True):
    """Compress the tokens the topk threw away into `n_summary` tokens.

    Pruning is the one damage in this pipeline that TTO structurally cannot undo: a
    dropped token's content is gone, and a low-rank adapter can only reweight what
    survives. Replacing the last `n_summary` survivors with pooled summaries keeps the
    token budget identical -- (keep - M) selected + M summary = keep -- so the renderer's
    FLOPs do not move, but the discarded mass re-enters as a coarse average instead of a
    zero.

    `mode` decides the partition:
      "rank" -- M contiguous chunks of the dropped tokens in descending score order, so
        the near-miss tokens get a summary of their own rather than being averaged with
        the tokens the scorer rejected outright.
      "view" -- one summary per source view. Preserves which camera the mass came from,
        which is the axis the renderer's cross-attention is actually organised around.

    `weight` is "mean" (uniform) or "score" (softmax of the pruning score within the
    group), the latter letting a near-miss token dominate its summary.
    """
    B, D, C = dropped.shape
    dev = dropped.device
    if mode == "view":
        gid = (drop_idx // tokens_per_view).clamp_(max=n_summary - 1)     # (B, D)
    elif mode == "rank":
        # drop_idx arrives in descending-score order, so a positional split is a split
        # by score rank.
        gid = (torch.arange(D, device=dev) * n_summary // D).clamp_(max=n_summary - 1)
        gid = gid.unsqueeze(0).expand(B, -1)
    else:
        raise ValueError(f"unknown summary mode {mode!r}")

    if weight == "score":
        # softmax within each group: subtract the per-group max first, or a group whose
        # logits sit at +30 overflows the exponential and returns NaN.
        gmax = torch.full((B, n_summary), -float("inf"), device=dev, dtype=drop_score.dtype)
        gmax.scatter_reduce_(1, gid, drop_score, reduce="amax", include_self=True)
        w = torch.exp(drop_score - gmax.gather(1, gid))
    elif weight == "mean":
        w = torch.ones_like(drop_score)
    else:
        raise ValueError(f"unknown summary weight {weight!r}")

    wsum = torch.zeros(B, n_summary, device=dev, dtype=w.dtype).scatter_add_(1, gid, w)
    acc = torch.zeros(B, n_summary, C, device=dev, dtype=dropped.dtype)
    acc.scatter_add_(1, gid.unsqueeze(-1).expand(-1, -1, C),
                     dropped * w.unsqueeze(-1).to(dropped.dtype))
    # an empty group (possible in "view" mode if a whole view survives) yields 0/0
    out = acc / wsum.clamp_min(1e-6).unsqueeze(-1).to(acc.dtype)
    if renorm:
        # Averaging n near-decorrelated feature vectors shrinks the norm by roughly
        # sqrt(n), and a source token with a third of the usual norm produces a third of
        # the usual attention logit -- the summary would be present in the budget but
        # invisible to the renderer. Rescale each summary to the (same-weighted) mean
        # norm of the tokens it stands for, so it enters attention at a token's scale.
        nrm = dropped.float().norm(dim=-1)                       # (B, D)
        tgt = torch.zeros_like(wsum).scatter_add_(1, gid, nrm.to(w.dtype) * w)
        tgt = tgt / wsum.clamp_min(1e-6)
        cur = out.float().norm(dim=-1).clamp_min(1e-6)
        out = out * (tgt.to(out.dtype) / cur.to(out.dtype)).unsqueeze(-1)
    return out


# The geometric score depends on the target being rendered and on which views the
# selector kept, neither of which reaches core.forward -- rays are consumed by the
# renderer's embedder before the patched loop runs. The caller therefore parks the
# score here for the duration of one render, the same way quant_attn parks the name of
# the module currently executing.
@torch.no_grad()
def region_query_logits(block, x, rec_tokens, n_registers, regions, head_agg="sum"):
    """Source importance per spatial region of the target, (B, R, S).

    `mean_query_logit` averages every target query into one before scoring, which is what
    makes it cheap -- the logit is linear in q, so the attention matrix is never formed.
    The cost is that a source token which matters intensely to a small part of the target
    is averaged against tokens that matter slightly to all of it, and loses. Splitting the
    queries into regions first keeps that property (still no attention matrix, still one
    einsum) while letting a region speak for its own sources.
    """
    attn = block.cross_attn_x
    q = attn.q_proj(block.norm2_x(x[:, n_registers:]))
    k = attn.k_proj(block.norm1_rec(rec_tokens))
    q = einops.rearrange(q, "b n (h d) -> b h n d", d=attn.head_dim)
    k = einops.rearrange(k, "b s (h d) -> b h s d", d=attn.head_dim)
    if attn.use_qk_norm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    B, H, T, D = q.shape
    g = int(round(T ** 0.5))
    if g * g != T:
        raise RuntimeError(f"target has {T} tokens, not a square grid; regions need one")
    rh, rw = regions
    if g % rh or g % rw:
        raise RuntimeError(f"target grid {g}x{g} is not divisible by regions {rh}x{rw}")
    q = einops.reduce(q.reshape(B, H, g, g, D),
                      "b h (rh ph) (rw pw) d -> b h (rh rw) d", "mean", rh=rh, rw=rw)
    per_head = torch.einsum("bhrd,bhsd->bhrs", q * attn.head_dim ** -0.5, k)
    if head_agg == "softmax":
        reg = torch.softmax(per_head.float(), dim=-1).sum(dim=1)
    else:
        reg = per_head.sum(dim=1)                                    # (B, R, S)
    # The global mean-query logit is recovered exactly by averaging the region logits:
    # the logit is linear in q and the regions partition the queries into equal blocks,
    # so mean_r mean_{t in r} = mean_t. That identity is what lets one k_proj serve both
    # scores -- calling mean_query_logit as well would project the whole source stream a
    # second time, which at V=8 is 12.2 GFLOP, 1.4% of the renderer.
    # (Exact for head_agg="sum"; for "softmax" the per-head non-linearity makes it an
    # approximation, so that path still scores the global term separately.)
    return reg, (reg.mean(dim=1) if head_agg != "softmax" else None)


@torch.no_grad()
def region_coverage_select(score, region_logits, keep, beta):
    """Reserve `beta` of the budget for per-region winners, fill the rest globally.

    Each region takes its own top tokens; the union is deduplicated (a token that wins in
    several regions costs one slot, not several), and whatever the union leaves unspent
    goes to the global ranking. The budget is exactly `keep` either way, so this changes
    which tokens survive and not how many.
    """
    B, R, _ = region_logits.shape
    per = max(1, int(round(beta * keep)) // R)
    loc = region_logits.topk(per, dim=-1).indices.reshape(B, -1)      # (B, R*per)
    # A boolean mask deduplicates (a token winning several regions sets one bit) and
    # offsetting the global score by more than its own range puts every winner above
    # every non-winner, so ONE top-k reproduces "winners first, then fill globally"
    # exactly -- R*per <= keep, so the winners never overflow the budget. The earlier
    # torch.unique form needed its output size on the host, which stalled the pipeline
    # once per render; this stays on the device at a fixed shape.
    win = torch.zeros_like(score, dtype=torch.bool).scatter_(1, loc, True)
    g = score.float()
    span = (g.amax(dim=-1, keepdim=True) - g.amin(dim=-1, keepdim=True)).clamp_min(1e-6)
    return (g + (span + 1.0) * win).topk(keep, dim=-1).indices.sort(dim=-1).values


def mix_scores(base, geo, alpha, mode="rank", temp=0.05):
    """Blend a learned attention score with a geometric one for a top-k.

    Only the ordering survives the top-k, so the two have to be put on a common scale
    before they are added; they share no units otherwise (an attention logit spanning
    tens against a product of a cosine and an exponential in [0, 1]).

    "prob" was the first attempt and it fails, instructively: softmax(geo / 0.05) puts
    almost all of its mass on a handful of tokens, so even alpha=0.1 lets that spike
    outvote a p_base spread over ten thousand, and the measured damage went the wrong way
    with alpha (-0.172 at 0.10 against -0.092 at 1.00). "rank" and "z" fix the scale
    instead of the weight, and alpha then does what it reads like.
    """
    b, g = base.float(), geo.float()
    if mode == "prob":
        return ((1.0 - alpha) * torch.softmax(b, dim=-1)
                + alpha * torch.softmax(g / temp, dim=-1))
    if mode == "z":
        z = lambda t: (t - t.mean(-1, keepdim=True)) / t.std(-1, keepdim=True).clamp_min(1e-6)
        return (1.0 - alpha) * z(b) + alpha * z(g)
    if mode == "rank":
        # normalised rank in [0, 1]; immune to any monotone rescaling of either score,
        # which is the whole difficulty here.
        def r(t):
            n = t.shape[-1]
            out = torch.empty_like(t)
            out.scatter_(-1, t.argsort(-1), torch.linspace(0, 1, n, device=t.device,
                                                           dtype=t.dtype).expand_as(t))
            return out
        return (1.0 - alpha) * r(b) + alpha * r(g)
    raise ValueError(f"unknown prope mix mode {mode!r}")


_PROPE = [None]


@contextlib.contextmanager
def prope(score, view_sim=None):
    """score: (B, n_src) per source token in gather_views order; view_sim: (B, k, k)."""
    prev = _PROPE[0]
    _PROPE[0] = (score, view_sim)
    try:
        yield
    finally:
        _PROPE[0] = prev


@contextlib.contextmanager
def source_pruning(rend, layer=2, keep_ratio=0.5, redundancy_lambda=0.0,
                   tokens_per_view=1296, n_registers=4, report=None,
                   score_from="prev", score_kind="qk", seed=0,
                   head_agg="sum", center=False,
                   n_summary=0, summary_mode="rank", summary_weight="score",
                   summary_renorm=True, prope_alpha=0.0, prope_temp=1.0, prope_mix="rank",
                   region_beta=0.0, regions=(2, 2), redundancy_geo=0.0,
                   redundancy_first=False, score_mode="mean_query",
                   attn_temp=1.0):
    """Cut the source stream to `keep_ratio` just before renderer block `layer`.

    Blocks before `layer` see every source token; blocks from `layer` on see only the
    survivors. `layer` must be at least 1: block 0 has not updated the source tokens yet,
    so a score taken there reads the encoder's output rather than anything the renderer
    has decided.

    `score_from` decides which block's projections produce the score, and the choice is
    not free:

    * "prev" -- `blocks[layer - 1]`, the block that has just run. This is what the note
      this was ported from prescribes, and it ties the score's quality to the cut's
      lateness: block `layer - 1` must itself see the full stream to produce the score,
      so `layer` blocks run unpruned.
    * "next" -- `blocks[layer]`, the block about to run. Its projections were trained on
      exactly the tokens being scored (block `layer - 1`'s output), but it has not run,
      so the note warns this measures something different. It buys one more pruned block,
      which on a 6-block renderer is 25% more of the cross-attention saving than "prev"
      at the same cut layer -- worth measuring rather than assuming.
    """
    if layer < 1:
        raise ValueError("layer must be >= 1; block 0 has not updated the source stream")
    if score_from not in ("prev", "next"):
        raise ValueError(f"score_from must be 'prev' or 'next', got {score_from!r}")
    core = rend.renderer_core
    orig = core.forward
    blocks = core.renderer_blocks
    depth = core.depth

    def patched(x, rec_tokens):
        for i in range(depth - 1):
            if i == layer and keep_ratio < 1.0:
                n_src = rec_tokens.shape[1]
                keep = max(tokens_per_view, int(round(n_src * keep_ratio)))
                if keep < n_src:
                    if score_kind == "random":
                        # ablation: keep the same number of tokens, choose them without
                        # looking at the attention. Separates "fewer tokens" from
                        # "the right tokens".
                        g = torch.Generator(device=rec_tokens.device).manual_seed(seed)
                        score = torch.rand(rec_tokens.shape[:2], device=rec_tokens.device,
                                           generator=g)
                        rl = None
                    else:
                        scorer = blocks[i - 1] if score_from == "prev" else blocks[i]
                        if region_beta > 0.0:
                            rl, gl = region_query_logits(
                                scorer, x, rec_tokens, n_registers, regions,
                                head_agg=head_agg)
                            score = (gl if gl is not None else
                                     mean_query_logit(scorer, x, rec_tokens,
                                                      n_registers, head_agg=head_agg))
                        elif score_mode == "headsum_mass":
                            rl = None
                            score = headsum_attention_mass(scorer, x, rec_tokens,
                                                           n_registers)
                        elif score_mode == "attn_mass":
                            rl = None
                            score = attn_mass_logit(scorer, x, rec_tokens, n_registers,
                                                    temp=attn_temp)
                        else:
                            rl = None
                            score = mean_query_logit(scorer, x, rec_tokens, n_registers,
                                                     head_agg=head_agg)
                    def _redundancy(sc_):
                        if redundancy_lambda <= 0.0 or score_kind == "random":
                            return sc_
                        return redundancy_score(
                            rec_tokens, sc_, tokens_per_view, redundancy_lambda,
                            center=center, w_geo=redundancy_geo,
                            sim_geo=None if _PROPE[0] is None else _PROPE[0][1])
                    # Order matters. redundancy_score min-max normalises whatever it is
                    # given, and a rank is uniform on [0,1] while a logit is not, so lambda
                    # means a different thing on each. Applying it first keeps lambda on the
                    # scale it was tuned on.
                    if redundancy_first:
                        score = _redundancy(score)
                    if prope_alpha > 0.0 and _PROPE[0] is not None and _PROPE[0][0] is not None:
                        # Mix in probability space, not logit space: the two scores have
                        # unrelated units (an attention logit spanning tens, a product of
                        # a cosine and an exponential in [0, 1]), so a weighted sum of the
                        # raw values would just be whichever one happens to be larger.
                        g = _PROPE[0][0]
                        if g is not None and g.shape[-1] == score.shape[-1]:
                            score = mix_scores(score, g, prope_alpha, prope_mix,
                                               prope_temp)
                        else:
                            raise RuntimeError(
                                f"prope score has {g.shape[-1]} tokens, stream has "
                                f"{score.shape[-1]}")
                    if not redundancy_first:
                        score = _redundancy(score)
                    C = rec_tokens.shape[-1]
                    if region_beta > 0.0 and rl is not None:
                        idx = region_coverage_select(score, rl, keep, region_beta)
                        rec_tokens = torch.gather(
                            rec_tokens, 1, idx.unsqueeze(-1).expand(-1, -1, C))
                        if report is not None:
                            report.append((n_src, keep))
                        x, rec_tokens = blocks[i](x, rec_tokens)
                        continue
                    M = min(n_summary, keep - 1) if n_summary > 0 else 0
                    if M > 0:
                        order = score.argsort(dim=-1, descending=True)
                        idx = order[:, :keep - M].sort(dim=-1).values
                        drop_idx = order[:, keep - M:]
                        kept = torch.gather(rec_tokens, 1,
                                            idx.unsqueeze(-1).expand(-1, -1, C))
                        dropped = torch.gather(rec_tokens, 1,
                                               drop_idx.unsqueeze(-1).expand(-1, -1, C))
                        summ = summarize_dropped(
                            dropped, torch.gather(score, 1, drop_idx), drop_idx,
                            M, tokens_per_view, summary_mode, summary_weight,
                            summary_renorm)
                        # summaries go last: the survivors keep their original order, so
                        # anything downstream that reads position still sees the stream
                        # it would have seen without them.
                        rec_tokens = torch.cat([kept, summ.to(kept.dtype)], dim=1)
                    else:
                        idx = score.topk(keep, dim=-1).indices.sort(dim=-1).values
                        rec_tokens = torch.gather(
                            rec_tokens, 1,
                            idx.unsqueeze(-1).expand(-1, -1, C))
                    if report is not None:
                        report.append((n_src, keep))
            x, rec_tokens = blocks[i](x, rec_tokens)
        return blocks[-1](x, rec_tokens)

    core.forward = patched
    try:
        yield
    finally:
        core.forward = orig
