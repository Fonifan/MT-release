"""Diagnostic plots for the CS inputs the Patient model consumes.

Two figures, written to a stats dir:

  image_stats.png   — raw-pixel diagnostics per CS (what ResNet18 sees): the
                      canonical thumbnail, original on-disk size, per-channel
                      mean/std, pixel-value histogram, and an Immerkaer noise
                      sigma estimate.
  feature_stats.png — model-relevant feature-space diagnostics: per-CS
                      standardized-feature L2 norm, the distribution of the 512
                      standardized values, and the pairwise
                      ``||cs_i - cs_j||_std`` separability matrix.

Pure plotting plus cheap statistics; no model dependency. The sample-time
``feature_noise_std`` jitter is injected later by the model's data generator, so
it is deliberately NOT shown here — these are properties of the data artifact.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .cs_stimuli import CS_IDS  # noqa: E402

_CHANNELS = ("R", "G", "B")
_CHANNEL_COLORS = ("tab:red", "tab:green", "tab:blue")
_LAPLACIAN = torch.tensor([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])


def estimate_noise_sigma(image: torch.Tensor) -> float:
    """Immerkaer (1996) noise-std estimate on luminance, in [0, 1] pixel units.

    Convolves luminance with a Laplacian and rescales; robust to smooth image
    content, so it reflects fine-grained noise rather than structure.
    """
    lum = 0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]  # [H, W]
    h, w = lum.shape
    conv = F.conv2d(lum[None, None], _LAPLACIAN[None, None])
    total = conv.abs().sum().item()
    return total * (torch.pi / 2) ** 0.5 / (6.0 * (w - 2) * (h - 2))


def plot_image_stats(images: dict, out_path) -> str:
    """Per-CS raw-pixel diagnostics figure."""
    cs_ids = [c for c in CS_IDS if c in images]
    n = len(cs_ids)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n), squeeze=False)

    for r, cs in enumerate(cs_ids):
        li = images[cs]
        img = li.image                                   # [3, S, S] in [0, 1]
        flat = img.reshape(3, -1)

        ax = axes[r][0]
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(f"{cs}  ({li.source})\norig {li.orig_size[0]}x{li.orig_size[1]}")
        ax.axis("off")

        ax = axes[r][1]
        ax.bar(
            range(3), flat.mean(1), yerr=flat.std(1),
            color=_CHANNEL_COLORS, alpha=0.75, capsize=4,
        )
        ax.set_xticks(range(3))
        ax.set_xticklabels(_CHANNELS)
        ax.set_ylim(0, 1)
        ax.set_title("channel mean ± std")

        ax = axes[r][2]
        for ci, col in enumerate(_CHANNEL_COLORS):
            ax.hist(img[ci].reshape(-1).numpy(), bins=40, range=(0, 1),
                    color=col, alpha=0.45)
        ax.set_title("pixel-value histogram")
        ax.set_xlabel("value [0, 1]")

        ax = axes[r][3]
        ax.axis("off")
        sigma = estimate_noise_sigma(img)
        txt = (
            f"noise sigma (Immerkaer)\n"
            f"  {sigma:.4f}  [0,1]\n"
            f"  {sigma * 255:.2f}  [0,255]\n\n"
            f"global mean {img.mean():.3f}\n"
            f"global std  {img.std():.3f}\n"
            f"min {img.min():.3f}  max {img.max():.3f}"
        )
        ax.text(0.0, 0.5, txt, va="center", family="monospace", fontsize=10)

    fig.suptitle("CS input image stats (224x224, as fed to ResNet18)", y=1.0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_feature_stats(cache: dict, out_path) -> str:
    """Feature-space separability figure from a built feature cache."""
    cs_ids = [c for c in CS_IDS if c in cache["mean"]]
    gmean, gscale = cache["global_mean"], cache["global_scale"]
    std = {c: (cache["mean"][c] - gmean) / gscale for c in cs_ids}
    n = len(cs_ids)

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2)

    ax = fig.add_subplot(gs[0, 0])
    ax.bar(range(n), [std[c].norm().item() for c in cs_ids],
           color="slateblue", alpha=0.85)
    ax.set_xticks(range(n))
    ax.set_xticklabels(cs_ids, rotation=20)
    ax.set_title("standardized feature L2 norm")

    ax = fig.add_subplot(gs[0, 1])
    dist = torch.zeros(n, n)
    for i, a in enumerate(cs_ids):
        for j, b in enumerate(cs_ids):
            dist[i, j] = (std[a] - std[b]).norm()
    im = ax.imshow(dist.numpy(), cmap="viridis")
    ax.set_xticks(range(n))
    ax.set_xticklabels(cs_ids, rotation=20)
    ax.set_yticks(range(n))
    ax.set_yticklabels(cs_ids)
    thresh = dist.max().item() * 0.6
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{dist[i, j]:.2f}", ha="center", va="center",
                    color="w" if dist[i, j] < thresh else "k", fontsize=9)
    ax.set_title("pairwise ||cs_i - cs_j||_std (separability)")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[1, :])
    for c in cs_ids:
        ax.hist(std[c].numpy(), bins=60, alpha=0.5, label=c)
    ax.legend()
    ax.set_xlabel("standardized feature value")
    ax.set_title(f"standardized feature value distribution (x_dim={cache['x_dim']})")

    fig.suptitle("CS feature-space stats (what the Patient model consumes)", y=1.0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_input_stats(images: dict, cache: dict, out_dir) -> "list[str]":
    """Write both stats figures into ``out_dir``; return their paths."""
    out_dir = Path(out_dir)
    return [
        plot_image_stats(images, out_dir / "image_stats.png"),
        plot_feature_stats(cache, out_dir / "feature_stats.png"),
    ]
