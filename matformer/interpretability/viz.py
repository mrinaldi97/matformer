"""Compact matplotlib visualization presets for interactive interpretability sessions."""
from typing import Dict, List, Optional, Sequence, Union

import torch


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _finish(fig, save_path):
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig


def plot_logit_lens(result, metric: str = "prob", positions: Optional[Sequence[int]] = None,
                    annotate: bool = True, ax=None, save_path=None):
    """Heatmap of layers x token positions colored by top-1 probability or entropy, with predicted tokens."""
    plt = _plt()
    L, S = result.top_probs.shape[:2]
    pos = list(range(S)) if positions is None else [p + S if p < 0 else p for p in positions]
    mat = (result.entropy if metric == "entropy" else result.top_probs[:, :, 0])[:, pos].detach().cpu().numpy()

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(pos) + 1.5), max(3.5, 0.45 * L + 1.2)))
    else:
        fig = ax.figure
    im = ax.imshow(mat, aspect="auto", cmap="magma_r" if metric == "entropy" else "viridis")
    ax.set_yticks(range(L))
    ax.set_yticklabels(result.layer_names)
    ax.set_xticks(range(len(pos)))
    ax.set_xticklabels([repr(result.tokens[p])[1:-1] for p in pos], rotation=35, ha="right")
    ax.set_xlabel("Input token")
    ax.set_ylabel("Layer")
    ax.set_title(f"Logit Lens ({metric})")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    if annotate:
        mid = float(mat.min() + mat.max()) / 2.0 if mat.size else 0.5
        for li in range(L):
            for ci, p in enumerate(pos):
                label = repr(result.top_tokens[li][p][0])[1:-1][:10]
                color = "white" if mat[li, ci] < mid else "black"
                ax.text(ci, li, label, ha="center", va="center", fontsize=8, color=color)
    fig.tight_layout()
    return _finish(fig, save_path)


def plot_attention_head(patterns: Dict[int, torch.Tensor], tokens: List[str],
                        layer: int = 0, head: Union[int, str] = 0,
                        mode: str = "heatmap", threshold: float = 0.05,
                        ax=None, save_path=None):
    """Visualize attention weights as a heatmap or Belinkov (2019) bipartite token-to-token diagram."""
    if head == "all":
        return plot_head_grid(patterns, tokens, layer=layer, save_path=save_path)
    plt = _plt()
    mat = patterns[layer][int(head)].detach().float().cpu().numpy()
    labels = [repr(t)[1:-1] for t in tokens]
    Q, K = mat.shape

    if mode == "bipartite":
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, max(3.5, 0.35 * max(Q, K) + 1)))
        else:
            fig = ax.figure
        for qi in range(Q):
            ax.text(0.0, -qi, labels[qi], ha="right", va="center", fontsize=9)
        for ki in range(K):
            ax.text(1.0, -ki, labels[ki], ha="left", va="center", fontsize=9)
        for qi in range(Q):
            for ki in range(K):
                w = float(mat[qi, ki])
                if w >= threshold:
                    ax.plot([0.03, 0.97], [-qi, -ki], color="#1f77b4", alpha=min(1.0, w), linewidth=0.5 + 3.0 * w)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(-max(Q, K) + 0.3, 0.7)
        ax.axis("off")
        ax.set_title(f"Attention L{layer} H{head} (bipartite)")
        fig.tight_layout()
        return _finish(fig, save_path)

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4.5, 0.55 * K + 1.5), max(4.0, 0.5 * Q + 1.2)))
    else:
        fig = ax.figure
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=max(1e-6, float(mat.max())))
    ax.set_xticks(range(K))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(Q))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Key")
    ax.set_ylabel("Query")
    ax.set_title(f"Attention L{layer} H{head}")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    return _finish(fig, save_path)


def plot_head_grid(patterns: Dict[int, torch.Tensor], tokens: List[str],
                   layer: int = 0, heads: Optional[Sequence[int]] = None,
                   cols: int = 4, save_path=None):
    """Plot a grid of attention heatmaps for all (or selected) heads in `layer`."""
    plt = _plt()
    pat = patterns[layer].detach().float().cpu()
    hs = list(range(pat.shape[0])) if heads is None else list(heads)
    cols = max(1, min(cols, len(hs)))
    rows = (len(hs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.9 * rows), squeeze=False)
    labels = [repr(t)[1:-1] for t in tokens]
    for i, h in enumerate(hs):
        ax = axes[i // cols][i % cols]
        ax.imshow(pat[h].numpy(), cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"L{layer} H{h}", fontsize=9)
        if len(labels) <= 12:
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=6)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
    for i in range(len(hs), rows * cols):
        axes[i // cols][i % cols].axis("off")
    fig.tight_layout()
    return _finish(fig, save_path)


def plot_layer_metric(values: Union[torch.Tensor, Sequence[float]], labels: Optional[Sequence[str]] = None,
                      title: str = "", ylabel: str = "", kind: str = "bar", ax=None, save_path=None):
    """Plot a 1D per-layer curve/bar chart or 2D `[layers, heads]` heatmap."""
    plt = _plt()
    arr = values.detach().float().cpu().numpy() if isinstance(values, torch.Tensor) else list(values)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.5))
    else:
        fig = ax.figure
    if hasattr(arr, "ndim") and arr.ndim == 2:
        im = ax.imshow(arr, aspect="auto", cmap="coolwarm")
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    else:
        xs = list(range(len(arr)))
        if kind == "line":
            ax.plot(xs, arr, marker="o")
        else:
            ax.bar(xs, arr)
        if labels is not None:
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    return _finish(fig, save_path)


def plot_activation_distribution(tensor: torch.Tensor, title: str = "Activation distribution",
                                 bins: int = 50, ax=None, save_path=None):
    """Histogram of activation values with mean/std/sparsity summary."""
    plt = _plt()
    flat = tensor.detach().float().cpu().reshape(-1)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3.2))
    else:
        fig = ax.figure
    ax.hist(flat.numpy(), bins=bins, color="#2b6cb0", alpha=0.85)
    frac_zero = float((flat == 0).float().mean().item()) if flat.numel() else 0.0
    ax.set_title(f"{title} (mean={flat.mean():.3g}, std={flat.std():.3g}, zero={frac_zero:.1%})")
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return _finish(fig, save_path)
