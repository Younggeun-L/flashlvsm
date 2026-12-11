"""Geometry-guided view selection from the input cameras (paper Eq. 2).

    w_{t,s} = max(0, d_t . d_s) * exp(-||C_t - C_s|| / (tau * sigma))

C is the camera origin (c2w translation) and d the viewing direction (c2w optical axis,
+z in the OpenCV convention the loaders use). sigma is the mean pairwise distance of the
source camera centers (V x V mean, diagonal included), as in the evaluation code.

This replaces the paper code's FastViewSelect, which recovered C and d from the Plücker ray map
(least squares over every 8th ray for C, mean ray direction for d). C is the same
quantity either way; d was the mean ray direction, which equals the optical axis when the
principal point is at the image center and is within a fraction of a degree of it after
the center crop used here.
"""

import torch
import torch.nn.functional as F


def camera_geometry(c2w):
    """c2w: (V, 4, 4) OpenCV camera-to-world -> centers (V, 3), unit directions (V, 3)."""
    c2w = c2w.float()
    return c2w[:, :3, 3], F.normalize(c2w[:, :3, 2], dim=-1)


class CameraViewSelect:
    """Source statistics are computed once per scene; pick() is called per target."""

    def __init__(self, src_c2w, tau=0.5):
        self.Cs, self.ds = camera_geometry(src_c2w)
        self.scale = torch.cdist(self.Cs[None], self.Cs[None]).mean().clamp_min(1e-6)
        self.tau = tau

    @torch.no_grad()
    def score(self, tgt_c2w):
        """tgt_c2w: (T, 4, 4) -> (T, V)"""
        Ct, dt = camera_geometry(tgt_c2w.to(self.Cs.device))
        cos = (dt @ self.ds.T).relu()
        dist = torch.cdist(Ct[None], self.Cs[None])[0]
        return cos * torch.exp(-dist / (self.tau * self.scale))

    @torch.no_grad()
    def pick(self, tgt_c2w, k, allowed=None, n_allowed=None):
        """(T, k) source-view ids, sorted. `allowed` is a (V,) bool mask of candidates
        (TTO masks out the held-out views); `n_allowed` avoids a host sync."""
        s = self.score(tgt_c2w)
        if allowed is not None:
            s = s.masked_fill(~allowed[None], -1.0)
            if n_allowed is None:
                n_allowed = int(allowed.sum())
        else:
            n_allowed = s.shape[1]
        return s.topk(min(k, n_allowed), dim=-1).indices.sort(dim=-1).values


def gather_views(z, vid, V, P, C):
    """z: (V*P, C), vid: (k,) -> (1, k*P, C)"""
    return z.view(V, P, C)[vid].reshape(1, -1, C)
