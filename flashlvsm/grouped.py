"""Grouped source encoding (paper Sec. 4.5 / App. "Grouped Source Encoding").

Source views are split into spatially local groups of K (6 in the paper), each group is
normalized with the training-time camera convention and encoded on its own, and every
target renders from the one group nearest to it, followed by the usual token pruning and
FP8 renderer. No retraining and no TTO.

partition_groups / partition_groups_overlap / make_groups / normalize_set are copied
verbatim from the grouped-encoding code used for the paper. The bank and the group
choice follow its evaluation:

  * grouping   balanced spatial clustering of the camera centers: farthest-point seeds,
               then Lloyd iterations whose assignment step is a Hungarian matching with
               exactly K slots per group, so every group has K views. When V % K != 0
               there are ceil(V/K) groups; every view is placed once, and each short
               group is topped up with the views nearest its centroid (duplicates).
  * normalize  per group: first view (lowest frame index) = identity, translations / (1.35
               x the largest distance from it), as in training. FP64 fallback for very
               short baselines.
  * selection  per target: the group whose K camera centers have the smallest mean
               distance to the target camera center (in the common frame).
  * render     target pose moved into that group's frame, Plücker rays there, renderer
               reads the group's K x 1296 tokens (pruning keeps 50% before block 2).
"""

import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from data import camera_utils


# --------------------------------------------------------------------------------------
# verbatim from bank_builder.py
# --------------------------------------------------------------------------------------

def partition_groups(centers, set_views=8):
    """Balanced spatial clustering with exactly set_views cameras per set."""
    points = centers.detach().double().cpu().numpy()
    count = len(points)
    if set_views <= 0 or count == 0 or count % set_views:
        raise ValueError("Partitioning requires N to be divisible by set_views")
    n_sets = count // set_views
    seeds = [int(np.linalg.norm(points - points.mean(0), axis=1).argmax())]
    while len(seeds) < n_sets:
        distance = ((points[:, None] - points[seeds][None]) ** 2).sum(-1).min(1)
        distance[seeds] = -1
        seeds.append(int(distance.argmax()))
    means = points[seeds].copy()
    previous = None
    for _ in range(50):
        costs = ((points[:, None] - means[None]) ** 2).sum(-1)
        rows, slots = linear_sum_assignment(np.repeat(costs, set_views, axis=1))
        assignment = np.empty(count, dtype=np.int64)
        assignment[rows] = slots // set_views
        if previous is not None and np.array_equal(assignment, previous):
            break
        means = np.stack([points[assignment == i].mean(0) for i in range(n_sets)])
        previous = assignment.copy()
    groups = [np.flatnonzero(assignment == i).tolist() for i in range(n_sets)]
    groups.sort(key=lambda group: group[0])
    assert all(len(group) == set_views for group in groups)
    assert sorted(i for group in groups for i in group) == list(range(count))
    return groups


def partition_groups_overlap(centers, set_views):
    """N not divisible by set_views: ceil(N / K) sets of exactly K views.
    Every view is placed once by the same balanced clustering as partition_groups (Hungarian over
    K slots per set; N < sets * K leaves some slots empty), then each short set is topped up with the
    views nearest to its centroid that it does not hold yet. Those top-ups are the duplicated views."""
    points = centers.detach().double().cpu().numpy()
    count = len(points)
    n_sets = -(-count // set_views)
    seeds = [int(np.linalg.norm(points - points.mean(0), axis=1).argmax())]
    while len(seeds) < n_sets:
        distance = ((points[:, None] - points[seeds][None]) ** 2).sum(-1).min(1)
        distance[seeds] = -1
        seeds.append(int(distance.argmax()))
    means = points[seeds].copy()
    previous = None
    for _ in range(50):
        costs = ((points[:, None] - means[None]) ** 2).sum(-1)
        rows, slots = linear_sum_assignment(np.repeat(costs, set_views, axis=1))
        assignment = np.empty(count, dtype=np.int64)
        assignment[rows] = slots // set_views
        if previous is not None and np.array_equal(assignment, previous):
            break
        means = np.stack([points[assignment == i].mean(0) if (assignment == i).any() else means[i]
                          for i in range(n_sets)])
        previous = assignment.copy()
    groups = []
    for i in range(n_sets):
        group = np.flatnonzero(assignment == i).tolist()
        if len(group) < set_views:
            order = np.argsort(((points - means[i]) ** 2).sum(-1), kind="stable")
            group += [int(j) for j in order if int(j) not in group][:set_views - len(group)]
        groups.append(sorted(int(j) for j in group))
    groups.sort(key=lambda group: group[0])
    assert all(len(group) == set_views for group in groups)
    assert sorted({i for group in groups for i in group}) == list(range(count))
    return groups


def make_groups(c2w, set_views=6):
    centers = c2w[:, :3, 3]
    if len(centers) % set_views:
        return partition_groups_overlap(centers, set_views)
    return partition_groups(centers, set_views)


def normalize_set(c2w):
    """Return local c2w, original anchor, and source-only translation scale."""
    poses = c2w.detach().float().cpu().clone()
    anchor = poses[0].clone()
    local = torch.linalg.inv(anchor)[None] @ poses
    scale = 1.35 * local[:, :3, 3].norm(dim=-1).max()
    if len(poses) == 1 or float(scale) == 0.0:
        scale = torch.tensor(1.0)
    local[:, :3, 3] /= scale
    # A short-baseline set can amplify FP32 anchor cancellation after scaling.
    if float((local[0] - torch.eye(4)).abs().max()) >= 2e-5:
        anchor = anchor.double()
        local = torch.linalg.inv(anchor)[None] @ poses.double()
        scale = 1.35 * local[:, :3, 3].norm(dim=-1).max()
        if len(poses) == 1 or float(scale) == 0.0:
            scale = torch.tensor(1.0, dtype=torch.float64)
        local[:, :3, 3] /= scale
    residual = float((local[0] - torch.eye(4, dtype=local.dtype)).abs().max())
    if residual >= 2e-5 or not bool(torch.isfinite(local).all()):
        raise ValueError(f"Camera normalization failed, anchor residual={residual}, scale={float(scale)}")
    return local.float(), anchor, scale


# --------------------------------------------------------------------------------------
# bank: encode once per group, then pick a group per target
# --------------------------------------------------------------------------------------

class GroupedBank:
    """features (NS, K, P, C); groups (NS, K) source-view ids; per-group anchor / scale."""

    def __init__(self, src_c2w, src_K, set_views=6):
        self.src_c2w = src_c2w.detach().float().cpu()
        self.src_K = src_K.detach().float().cpu()
        self.K_views = set_views
        t0 = time.perf_counter()
        self.groups = torch.tensor(make_groups(self.src_c2w, set_views), dtype=torch.long)
        norm = [normalize_set(self.src_c2w[g]) for g in self.groups]
        self.local_c2w = torch.stack([n[0] for n in norm])           # (NS, K, 4, 4)
        self.anchors = [n[1] for n in norm]
        self.scales = [n[2] for n in norm]
        self.grouping_seconds = time.perf_counter() - t0
        self.features = None
        self.P = None

    @property
    def n_groups(self):
        return len(self.groups)

    @torch.no_grad()
    def encode(self, model, images, store_device="cuda", dtype=torch.bfloat16):
        """images: (V, 3, H, W) source images in source-view order. One encoder call per
        group (batch 1), as in the paper runs."""
        from flashlvsm.model import encode
        feats = []
        for gi, g in enumerate(self.groups):
            w2c = torch.linalg.inv(self.local_c2w[gi].double()).float()
            z, P = encode(model, images[g], w2c, self.src_K[g], dtype=dtype)
            feats.append(z.view(self.K_views, P, -1).to(store_device))
        self.features = torch.stack(feats)                            # (NS, K, P, C)
        self.P = P
        return self

    def select(self, tgt_c2w):
        """(T,) group id per target: smallest mean distance to the group's camera centers."""
        d = torch.cdist(tgt_c2w.detach().float().cpu()[:, :3, 3], self.src_c2w[:, :3, 3])
        return d[:, self.groups].mean(-1).argmin(-1)

    def target_rays(self, gid, tgt_c2w, tgt_K, hw):
        """Plücker rays of targets (T,4,4) in group gid's frame -> (T, 1, 6, H, W)."""
        anchor, scale = self.anchors[gid], self.scales[gid]
        local = torch.linalg.inv(anchor)[None] @ tgt_c2w.detach().cpu().to(anchor.dtype)
        local[:, :3, 3] /= scale
        return camera_utils.compute_plucker_rays(local.float(), tgt_K.detach().float().cpu(),
                                                 hw)[:, None]

    def tokens(self, gid):
        """(1, K*P, C) source tokens of group gid."""
        return self.features[gid].flatten(0, 1)[None]

    def nbytes(self):
        return self.features.numel() * self.features.element_size()
