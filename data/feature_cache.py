"""Build alternative/example ResNet18 features.

Paper reproduction uses the retained data/cs_features.pt. Original CS+ pixels
are not distributed; these procedural examples are a different input profile.
This builder refuses to overwrite the retained paper cache.
"""
import argparse
import hashlib
from pathlib import Path

from .paper_cache import PAPER_CACHE

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from . import stats as stats_mod
from .cs_stimuli import (
    CS_CODES,
    CS_IDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    generate_cs_images,
    procedural_cs_image,
)
from .image_io import find_cs_image_path, from_procedural, load_image_file, save_image_tensor


def load_resnet18_encoder() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()  # 512-d penultimate features
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def _extract(encoder: nn.Module, image: torch.Tensor) -> torch.Tensor:
    """[3,224,224] in [0,1] -> [512] raw feature (after ImageNet normalize)."""
    img = (image - IMAGENET_MEAN) / IMAGENET_STD
    return encoder(img.unsqueeze(0)).squeeze(0)


def load_cs_images(img_dir="examples/procedural_inputs", generate_missing=True) -> dict:
    """Resolve every CS to a ``LoadedImage`` from ``img_dir``.

    A CS with no image on disk is rendered procedurally and saved (keeping disk
    the source of truth) when ``generate_missing``; otherwise raises.
    """
    img_dir = Path(img_dir)
    loaded = {}
    for cs_id in CS_IDS:
        path = find_cs_image_path(cs_id, img_dir)
        if path is not None:
            loaded[cs_id] = load_image_file(cs_id, path)
        elif generate_missing:
            tensor = procedural_cs_image(cs_id)
            save_image_tensor(tensor, img_dir / f"{cs_id}.png")
            loaded[cs_id] = from_procedural(cs_id, tensor)
        else:
            raise FileNotFoundError(
                f"no image for '{cs_id}' in {img_dir} (run --generate first)"
            )
    return loaded


def build_feature_cache(out_path="examples/procedural_features.pt", img_dir="examples/procedural_inputs",
                        generate_missing=True, normalization_cache=PAPER_CACHE):
    """Encode the two CS images using an existing, fixed normalizer.

    Returns ``(cache, images)`` where ``images`` is the ``{cs_id: LoadedImage}``
    used (for the stats plots).
    """
    if Path(out_path).resolve() == PAPER_CACHE.resolve():
        raise ValueError("The retained paper cache is immutable; build alternative features under examples/ instead.")
    encoder = load_resnet18_encoder()
    images = load_cs_images(img_dir, generate_missing=generate_missing)
    feats = {cs: _extract(encoder, images[cs].image) for cs in CS_IDS}  # each [512]
    normalization_cache = Path(normalization_cache).resolve()
    reference = torch.load(normalization_cache, weights_only=False)
    global_mean = reference["global_mean"].detach().clone()
    global_scale = reference["global_scale"].detach().clone()
    assert global_mean.shape == feats[CS_IDS[0]].shape
    assert global_scale.ndim == 0 and torch.isfinite(global_scale) and global_scale > 0
    cache = {
        "mean": feats,                  # cs_id -> [512] raw feature
        "global_mean": global_mean,     # [512]
        "global_scale": global_scale,   # scalar
        "x_dim": int(global_mean.numel()),
        "cs_codes": CS_CODES,
        "normalization_source": str(normalization_cache),
        "normalization_source_sha256": hashlib.sha256(normalization_cache.read_bytes()).hexdigest(),
        "normalization_recomputed": False,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out_path)
    return cache, images


def _print_pairwise(cache: dict) -> None:
    gmean, gscale = cache["global_mean"], cache["global_scale"]
    std = {k: (cache["mean"][k] - gmean) / gscale for k in cache["mean"]}
    keys = [c for c in CS_IDS if c in std]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = (std[a] - std[b]).norm().item()
            print(f"  ||{a} - {b}||_std = {d:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the CS feature cache / stats plots.")
    ap.add_argument("--generate", action="store_true",
                    help="render the procedural recipe to PNGs in --img-dir")
    ap.add_argument("--force", action="store_true",
                    help="with --generate, overwrite existing image files")
    ap.add_argument("--build", action="store_true",
                    help="build feature cache + stats plots from on-disk images (default)")
    ap.add_argument("--plots-only", action="store_true",
                    help="regenerate stats plots from existing images + cache")
    ap.add_argument("--out", default="examples/procedural_features.pt")
    ap.add_argument("--img-dir", default="examples/procedural_inputs")
    ap.add_argument("--normalization-cache", default=str(PAPER_CACHE),
                    help="reuse this cache's stored mean/scale; never fit a new normalizer")
    ap.add_argument("--stats-dir", default="outputs/example_stats")
    args = ap.parse_args()

    if args.generate:
        written, skipped = generate_cs_images(args.img_dir, force=args.force)
        print(f"generated {len(written)} image(s) in {args.img_dir}: {written}")
        if skipped:
            print(f"  kept existing (use --force to overwrite): {skipped}")
        return

    if args.plots_only:
        cache = torch.load(args.out, weights_only=False)
        images = load_cs_images(args.img_dir, generate_missing=False)
        paths = stats_mod.plot_input_stats(images, cache, args.stats_dir)
        print(f"wrote stats plots: {paths}")
        return

    # default action: build
    try:
        cache, images = build_feature_cache(args.out, args.img_dir,
                                            normalization_cache=args.normalization_cache)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    print(f"built {args.out}  x_dim={cache['x_dim']}")
    _print_pairwise(cache)
    paths = stats_mod.plot_input_stats(images, cache, args.stats_dir)
    print(f"wrote stats plots: {paths}")


if __name__ == "__main__":
    main()
