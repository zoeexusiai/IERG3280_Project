import os
import numpy as np
import matplotlib.pyplot as plt


def grid_from_node_dict(n, m, dct, default=0.0):
    grid = np.full((n, m), default, dtype=float)
    for (i, j), v in dct.items():
        grid[i, j] = v
    return grid


def _safe_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in s).strip("_")


def plot_heatmap(grid, title, cmap="viridis", save_path: str | None = None, close: bool = True):
    plt.figure(figsize=(6, 5))
    plt.imshow(grid, cmap=cmap, origin="upper")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if close:
        plt.close()


def plot_snapshots(
    n,
    m,
    snapshots,
    title_prefix,
    cmap="viridis",
    out_dir: str | None = None,
    file_prefix: str | None = None,
    save: bool = False,
):
    """
    snapshots: list[(t, dict[node->value])]
    If save=True, images will be saved under out_dir.
    """
    if save:
        if out_dir is None:
            out_dir = "result"
        os.makedirs(out_dir, exist_ok=True)

    if file_prefix is None:
        file_prefix = _safe_filename(title_prefix)

    for t, dct in snapshots:
        grid = grid_from_node_dict(n, m, dct, default=0.0)
        title = f"{title_prefix} t={t}"

        save_path = None
        if save:
            save_path = os.path.join(out_dir, f"{file_prefix}_t{t:04d}.png")

        plot_heatmap(grid, title, cmap=cmap, save_path=save_path, close=True)