"""Procedural CS stimulus images (no model dependency).

Each conditioned stimulus is a distinct, deterministic colored grating. The
schedule's `x_mean` field carries a CS *code* (see CS_CODES); the feature
generator maps that code to one of these images. Only CS+ and CS-minus are
generated. The retained paper cache includes a historical context entry in
its fixed normalization statistics; it is not an active stimulus.
"""
from pathlib import Path

import torch

# CS code (carried by the schedule's x_mean) -> CS identity.
CS_CODES = {1.0: "cs_plus", -1.0: "cs_minus"}

# Canonical, deterministic CS ordering (used by the cache build and the plots).
CS_IDS = ("cs_plus", "cs_minus")

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def procedural_cs_image(cs_id: str, size: int = 224) -> torch.Tensor:
    """Deterministic [3,size,size] image in [0,1]. Each CS = a distinct colored
    sinusoidal grating (Gabor-like): different orientation, frequency, color."""
    params = {
        "cs_plus":  dict(theta=0.0,          freq=8.0, color=(1.0, 0.2, 0.2)),
        "cs_minus": dict(theta=torch.pi / 2, freq=8.0, color=(0.2, 0.4, 1.0)),
    }[cs_id]
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij"
    )
    theta = torch.tensor(float(params["theta"]))
    rot = xs * torch.cos(theta) + ys * torch.sin(theta)
    grating = 0.5 * (1 + torch.sin(2 * torch.pi * params["freq"] * rot))  # [size,size] in [0,1]
    color = torch.tensor(params["color"]).view(3, 1, 1)
    img = grating.unsqueeze(0) * color  # [3,size,size]
    return img.clamp(0, 1)


def generate_cs_images(out_dir="data/cs_images", force=False, size=224):
    """Render the procedural recipe to ``<out_dir>/<cs_id>.png``, one per CS.

    Existing files are never clobbered (so a swapped-in real image survives)
    unless ``force=True``. Skipping respects any supported extension, so a
    ``cs_plus.jpg`` swap-in is left alone. Returns (written, skipped) name lists.
    """
    from .image_io import find_cs_image_path, save_image_tensor  # avoid import cycle

    out_dir = Path(out_dir)
    written, skipped = [], []
    for cs_id in CS_IDS:
        existing = find_cs_image_path(cs_id, out_dir)
        if existing is not None and not force:
            skipped.append(existing.name)
            continue
        target = save_image_tensor(procedural_cs_image(cs_id, size=size),
                                   out_dir / f"{cs_id}.png")
        written.append(target.name)
    return written, skipped
