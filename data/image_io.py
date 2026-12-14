"""Disk I/O for CS stimulus images: discover, load, resize, save.

Isolates all format/size handling so the rest of the data pipeline only ever
sees a [3, CANONICAL_SIZE, CANONICAL_SIZE] float tensor in [0, 1]. Swapping a
stimulus = drop a same-named file of any supported extension into the image dir
(e.g. replace ``cs_plus.png`` with ``cs_plus.jpg``); the build picks it up.

Non-square / non-canonical images are made canonical by a shorter-side resize
followed by a centre crop, so arbitrary real photos can be dropped in directly.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import center_crop, pil_to_tensor, resize
from torchvision.utils import save_image as _tv_save_image

CANONICAL_SIZE = 224                       # ResNet18 input edge
IMG_EXTENSIONS = (".png", ".jpg", ".jpeg")  # accepted swap-in formats


@dataclass
class LoadedImage:
    """A CS image resolved to canonical form, with provenance for plotting."""
    cs_id: str
    image: torch.Tensor          # [3, CANONICAL_SIZE, CANONICAL_SIZE] in [0, 1]
    path: "Path | None"          # source file, or None if procedurally generated
    orig_size: "tuple[int, int]"  # (H, W) before resize/crop
    source: str                  # "disk" or "procedural"


def find_cs_image_path(cs_id: str, img_dir) -> "Path | None":
    """Return the single ``<cs_id>.<ext>`` file in ``img_dir``, or None.

    Raises if more than one supported extension is present for the same CS id,
    so an ambiguous swap (e.g. both cs_plus.png and cs_plus.jpg) fails loudly
    instead of silently using a stale image.
    """
    img_dir = Path(img_dir)
    matches = [
        img_dir / f"{cs_id}{ext}"
        for ext in IMG_EXTENSIONS
        if (img_dir / f"{cs_id}{ext}").exists()
    ]
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches)
        raise ValueError(
            f"ambiguous stimulus '{cs_id}': multiple files ({names}) in {img_dir}. "
            f"Keep exactly one."
        )
    return matches[0] if matches else None


def _to_canonical(img: torch.Tensor) -> torch.Tensor:
    """[3, H, W] in [0, 1] -> [3, S, S] via shorter-side resize + centre crop."""
    img = resize(
        img, CANONICAL_SIZE, interpolation=InterpolationMode.BILINEAR, antialias=True
    )
    return center_crop(img, [CANONICAL_SIZE, CANONICAL_SIZE])


def load_image_file(cs_id: str, path) -> LoadedImage:
    """Load a png/jpg/jpeg as a canonical [3, S, S] tensor in [0, 1]."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size                     # PIL reports (W, H)
        img = pil_to_tensor(im).float() / 255.0      # [3, H, W] in [0, 1]
    return LoadedImage(
        cs_id=cs_id,
        image=_to_canonical(img),
        path=Path(path),
        orig_size=(orig_h, orig_w),
        source="disk",
    )


def from_procedural(cs_id: str, tensor: torch.Tensor) -> LoadedImage:
    """Wrap an already-canonical procedurally generated tensor as a LoadedImage."""
    return LoadedImage(
        cs_id=cs_id,
        image=tensor,
        path=None,
        orig_size=(int(tensor.shape[1]), int(tensor.shape[2])),
        source="procedural",
    )


def save_image_tensor(tensor: torch.Tensor, path) -> "Path":
    """Save a [3, H, W] tensor in [0, 1] as an image file (creating parents)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _tv_save_image(tensor, str(path))
    return path
