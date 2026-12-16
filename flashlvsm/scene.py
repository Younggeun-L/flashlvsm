"""Fixed-index scene loading with the evaluation preprocessing used in the paper.

Loader from the paper's evaluation code (checked to reproduce the training-code
dataset's target GT, source c2w and intrinsics exactly): center crop + bilinear antialias
resize to size x size, Blender -> OpenCV cameras, intrinsics adjusted for crop/resize,
then the dataset's global normalization over the context views (first context camera =
identity, translations divided by 1.35 x the largest context camera distance).

An index file maps scene -> {"context": [...], "target": [...]} (DL3DV layout; the
Mip-NeRF 360 / T&T files in assets/indices/crossdata use the same layout).
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from data import camera_utils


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


def load_index(path, start=0, count=0):
    items = list(json.loads(Path(path).read_text()).items())[start:]
    return items[:count] if count else items


def load_scene(root, scene, context, targets, size=256, image_dir="images_4"):
    """Returns images (N,3,S,S), c2w (N,4,4), K (N,3,3); context views first."""
    folder = Path(root) / scene
    metadata = json.loads((folder / "transforms.json").read_text())
    frames = [metadata["frames"][index] for index in list(context) + list(targets)]
    images, original_hw = [], None
    for frame in frames:
        path = folder / image_dir / Path(frame["file_path"]).name
        with Image.open(path) as image:
            tensor = T.functional.to_tensor(image)[:3]
        if original_hw is None:
            original_hw = tuple(tensor.shape[-2:])
        if tuple(tensor.shape[-2:]) != original_hw:
            raise ValueError(f"Image dimensions changed within {scene}")
        crop = camera_utils.get_full_res_crop_dims_constant_ar(original_hw, (size, size))
        tensor = T.functional.center_crop(tensor, crop)
        images.append(T.functional.resize(tensor, [size, size],
                      interpolation=T.InterpolationMode.BILINEAR, antialias=True).clamp(0, 1))
    metadata_hw = (metadata["h"], metadata["w"])
    crop = camera_utils.get_full_res_crop_dims_constant_ar(metadata_hw, (size, size))
    f4 = camera_utils.adjust_intrinsics_for_crop_and_resize(
        tuple(metadata[key] for key in ("fl_x", "fl_y", "cx", "cy")),
        metadata_hw, crop, (size, size))
    intrinsics = camera_utils.get_K_matrices(torch.tensor(np.asarray([f4] * len(frames))))
    conversion = torch.diag(torch.tensor([1., -1., -1., 1.]))
    poses = torch.from_numpy(np.asarray([frame["transform_matrix"] for frame in frames],
                                        dtype=np.float32)) @ conversion
    _, anchor, scale = normalize_set(poses[:len(context)])
    poses = torch.linalg.inv(anchor)[None] @ poses.to(anchor.dtype)
    poses[:, :3, 3] /= scale
    extrinsics = torch.linalg.inv(poses)
    poses = torch.linalg.inv(extrinsics.double()).float()
    return torch.stack(images), poses, intrinsics.float()


class Scene:
    """One scene on a device. Views [0, num_cond) are context, the rest are targets."""

    def __init__(self, name, images, c2w, K, num_cond, device="cuda"):
        self.name = name
        self.images = images.to(device)
        self.c2w = c2w.to(device)
        self.K = K.to(device)
        self.num_cond = num_cond
        self.hw = tuple(images.shape[-2:])
        # all Plücker ray maps up front, as the training-code dataset did (computed on the CPU)
        self.all_rays = camera_utils.compute_plucker_rays(
            c2w.float().cpu(), K.float().cpu(), self.hw).to(device)     # (N, 6, H, W)

    @property
    def n_target(self):
        return self.images.shape[0] - self.num_cond

    @property
    def src_c2w(self):
        return self.c2w[:self.num_cond]

    @property
    def tgt_c2w(self):
        return self.c2w[self.num_cond:]

    def rays(self, i):
        """Plücker rays of view i (global index) -> (1, 1, 6, H, W)."""
        return self.all_rays[i:i + 1][None]

    def gt(self, i):
        return self.images[i:i + 1][None]                   # (1, 1, 3, H, W)
