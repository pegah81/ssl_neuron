import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import matplotlib as mpl
from openTSNE import TSNE
from matplotlib.lines import Line2D


import ipywidgets as widgets

from IPython.display import display
import os


def plot_normalized_confusion_matrices(
    train_cm,
    val_cm,
    train_cell_types,
    val_cell_types,
    save_path=None,
    figsize=(12, 14),
):
    """Plot train and validation confusion matrices as row percentages.

    Axis tick labels are hidden to keep large cell type sets readable. The
    train and validation matrices may have different class sets/sizes.
    """
    matrices = []
    for cm in (train_cm, val_cm):
        cm = np.asarray(cm, dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        matrices.append(np.divide(cm * 100, row_sums, out=np.zeros_like(cm), where=row_sums != 0))

    # Keep both panels comparable and reserve one shared color bar.
    width = max(figsize[0], figsize[1] * 2 / 3)
    fig, axes = plt.subplots(1, 2, figsize=(width, figsize[1] / 2), constrained_layout=True)
    cmap = "magma"
    titles = ("Train KNN", "Validation KNN")

    for ax, matrix, labels, title in zip(
        axes,
        matrices,
        (train_cell_types, val_cell_types),
        titles,
    ):
        image = ax.imshow(matrix, interpolation="nearest", cmap=cmap, vmin=0, vmax=100, aspect="equal")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted cell type", labelpad=8)
        ax.set_ylabel("True cell type", labelpad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, max(matrix.shape[1] - 0.5, 0.5))
        ax.set_ylim(max(matrix.shape[0] - 0.5, 0.5), -0.5)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.colorbar(image, ax=axes, fraction=0.035, pad=0.03, label="Samples in true class (%)")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


def plot_skeletons(skeletons, titles=None, figsize=(12, 5), node_size=2):
    """
    Plot a list of Skeleton objects in XY and XZ views.
    """

    if not isinstance(skeletons, (list, tuple)):
        skeletons = [skeletons]

    n = len(skeletons)

    if n == 0:
        print("No skeletons to plot.")
        return

    fig, axes = plt.subplots(
        n, 2,
        figsize=(figsize[0], figsize[1] * n),
        squeeze=False
    )

    for i, skeleton in enumerate(skeletons):

        features = np.asarray(skeleton.features)
        neighbors = skeleton.neighbors

        # Assuming features columns are X, Y, Z
        x = features[:, 0]
        y = features[:, 1]
        z = features[:, 2]

        # Convert neighbor dictionary into unique edges
        edges = set()

        for node, adjacent_nodes in neighbors.items():
            for neighbor in adjacent_nodes:
                edge = tuple(sorted((int(node), int(neighbor))))
                edges.add(edge)

        # Plot XY and XZ
        for ax, coord1, coord2, xlabel, ylabel, view in [
            (axes[i, 0], x, y, "X", "Y", "XY view"),
            (axes[i, 1], x, z, "X", "Z", "XZ view")
        ]:

            for node1, node2 in edges:
                ax.plot(
                    [coord1[node1], coord1[node2]],
                    [coord2[node1], coord2[node2]],
                    color="black",
                    linewidth=0.5,
                    alpha=0.7
                )

            ax.scatter(coord1, coord2, s=node_size)

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(view)
            ax.set_aspect("equal", adjustable="datalim")

            ax.invert_yaxis() if view == "XY view" else None

        title = titles[i] if titles is not None else f"Skeleton {i}"

        axes[i, 0].set_title(f"{title} — XY view")
        axes[i, 1].set_title(f"{title} — XZ view")

    plt.tight_layout()
    plt.show()




def plot_random_skeletons_by_type(
    cell_meta,
    skeletons,
    cell_types,
    n_samples=5,
    random_state=42,
    node_size=2
):
    """
    Randomly sample skeletons from each cell type and plot XY and XZ views.

    Each cell type gets its own figure:
        Row 1: XY views
        Row 2: XZ views
        Columns: number of sampled cells
    """

    rng = np.random.default_rng(random_state)

    for cell_type in cell_types:

        subset = cell_meta[
            cell_meta["celltype_final"] == cell_type
        ]

        available_ids = [
            str(cell_id)
            for cell_id in subset["cell_id"]
            if str(cell_id) in skeletons
        ]

        if len(available_ids) == 0:
            print(f"No skeletons available for {cell_type}")
            continue

        sampled_ids = rng.choice(
            available_ids,
            size=min(n_samples, len(available_ids)),
            replace=False
        )

        n = len(sampled_ids)

        fig, axes = plt.subplots(
            2, n,
            figsize=(4 * n, 8),
            squeeze=False
        )

        for j, cell_id in enumerate(sampled_ids):

            skeleton = skeletons[cell_id]
            features = np.asarray(skeleton.features)
            neighbors = skeleton.neighbors

            x = features[:, 0]
            y = features[:, 1]
            z = features[:, 2]

            edges = set()

            for node, adjacent_nodes in neighbors.items():
                for neighbor in adjacent_nodes:
                    edges.add(tuple(sorted((int(node), int(neighbor)))))

            ax = axes[0, j]

            for node1, node2 in edges:
                ax.plot(
                    [x[node1], x[node2]],
                    [y[node1], y[node2]],
                    color="black",
                    linewidth=0.5
                )

            ax.scatter(x, y, s=node_size)
            ax.set_title(f"{cell_id}\nXY view", fontsize=9)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_aspect("equal", adjustable="datalim")
            ax.invert_yaxis()

            ax = axes[1, j]

            for node1, node2 in edges:
                ax.plot(
                    [x[node1], x[node2]],
                    [z[node1], z[node2]],
                    color="black",
                    linewidth=0.5
                )

            ax.scatter(x, z, s=node_size)
            ax.set_title(f"{cell_id}\nXZ view", fontsize=9)
            ax.set_xlabel("X")
            ax.set_ylabel("Z")
            ax.set_aspect("equal", adjustable="datalim")

        fig.suptitle(
            f"{cell_type} — {n} randomly selected cells",
            fontsize=14
        )

        plt.tight_layout()
        plt.show()

def get_full_skeleton_by_cell_id(cell_id, config):
    """Load one raw skeleton from ``data/skeletons/<cell_id>``.

    ``config`` may be the raw config dictionary or an object with a
    ``.config`` attribute, such as a GraphDataset. Returns the unaugmented
    XYZ coordinates and the graph neighbors, with integer node IDs.
    """
    config_dict = config if isinstance(config, dict) else config.config
    cell_dir = Path(config_dict['data']['path']) / 'skeletons' / str(cell_id)
    features_path = cell_dir / 'features.npy'
    neighbors_path = cell_dir / 'neighbors.pkl'
    if not features_path.exists() or not neighbors_path.exists():
        raise FileNotFoundError(f'Full skeleton files not found for cell {cell_id}: {cell_dir}')

    features = np.asarray(np.load(features_path), dtype=float)
    if features.ndim != 2 or features.shape[1] < 3:
        raise ValueError(f'Cell {cell_id} features must contain XYZ coordinates')
    features = features[:, :3]

    with open(neighbors_path, 'rb') as f:
        neighbors = pickle.load(f)
    neighbors = {
        int(node): set(map(int, adjacent))
        for node, adjacent in neighbors.items()
    }
    if len(features) != len(neighbors):
        raise ValueError(
            f'Cell {cell_id} has {len(features)} feature rows but '
            f'{len(neighbors)} graph nodes'
        )

    return {'features': features, 'neighbors': neighbors, 'soma_id': 0}


def plot_cells_xz(cell_ids, config, merged_df, color_dict, figsize=None,
                  x_spacing=50):
    """Show full skeletons side by side in X-Z view, colored by subtype.

    Skeleton coordinates are soma-centered, so ``soma_z`` is added to
    each node's Z coordinate to place it at its absolute depth. Each
    successive cell is shifted right by ``x_spacing`` for display.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    if isinstance(cell_ids, (str, bytes)) or np.isscalar(cell_ids):
        cell_ids = [cell_ids]
    else:
        cell_ids = list(cell_ids)
    if not cell_ids:
        raise ValueError('cell_ids must contain at least one cell ID')

    id_column = 'cell_id' if 'cell_id' in merged_df.columns else 'cell'
    required_columns = {id_column, 'celltype_final', 'soma_z'}
    missing = required_columns.difference(merged_df.columns)
    if missing:
        raise ValueError(f'merged_df is missing columns: {sorted(missing)}')
    celltype_by_id = dict(zip(
        merged_df[id_column].astype(str), merged_df['celltype_final']
    ))
    soma_z_by_id = dict(zip(
        merged_df[id_column].astype(str),
        pd.to_numeric(merged_df['soma_z'], errors='coerce')
    ))

    if figsize is None:
        figsize = (max(12, 3.0 * len(cell_ids)), 4.5)
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#fbfbfb')
    legend_handles = {}

    for cell_index, cell_id in enumerate(cell_ids):
        cell_id = str(cell_id)
        cell = get_full_skeleton_by_cell_id(cell_id, config)
        features = cell['features']
        neighbors = cell['neighbors']
        celltype = celltype_by_id.get(cell_id)
        if celltype is None or pd.isna(celltype):
            celltype = 'Unknown subtype'
        soma_z = soma_z_by_id.get(cell_id)
        if soma_z is None or pd.isna(soma_z):
            raise ValueError(
                f'Cell {cell_id} has no valid soma_z in merged_df'
            )
        color = color_dict.get(celltype, '#777777')
        if celltype not in legend_handles:
            legend_handles[celltype] = Line2D(
                [], [], color=color, linewidth=2, label=str(celltype)
            )

        valid = np.isfinite(features[:, [0, 2]]).all(axis=1)
        valid_indices = np.flatnonzero(valid)
        xz = features[valid][:, [0, 2]]
        xz[:, 0] += cell_index * x_spacing
        xz[:, 1] += soma_z
        index_map = {int(old): new for new, old in enumerate(valid_indices)}
        segments = []
        for node, adjacent in neighbors.items():
            if node not in index_map:
                continue
            for neighbor in adjacent:
                if neighbor > node and neighbor in index_map:
                    segments.append([
                        xz[index_map[node]], xz[index_map[neighbor]]
                    ])

        ax.add_collection(LineCollection(
            segments, colors=[color], linewidths=0.7, alpha=0.85
        ))
        ax.scatter(xz[:, 0], xz[:, 1], color=color, s=1.5, alpha=0.55)

    ax.set_xlabel(f'Display X coordinate (offset by {x_spacing} per cell)')
    ax.set_ylabel('Absolute Z coordinate')
    ax.set_title('Selected cell skeletons in X–Z view', fontsize=12)
    ax.set_aspect(1.6, adjustable='box')
    ax.grid(color='#d9d9d9', linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(
        handles=list(legend_handles.values()),
        title='Subtype',
        fontsize=7,
        title_fontsize=8,
        markerscale=0.8,
        frameon=False,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.16),
        ncol=min(max(1, len(legend_handles)), 6),
        borderaxespad=0,
        labelspacing=0.3,
        handlelength=1.3,
        columnspacing=0.8,
    )
    return fig, ax



def plot_grouped_skeletons(groups, config, cell_meta, color_dict, figsize=None,
                           linewidth=0.65, scale=True):
    """Plot each group's XY and XZ morphologies in a compact block."""
    from matplotlib.collections import LineCollection

    id_col = 'cell_id' if 'cell_id' in cell_meta else 'cell'
    meta = cell_meta.drop_duplicates(id_col).copy()
    meta[id_col] = meta[id_col].astype(str)
    types = dict(zip(meta[id_col], meta['celltype_final']))
    soma_z = dict(zip(meta[id_col], pd.to_numeric(meta['soma_z'], errors='coerce')))
    grouped_cells = {}

    for group, ids in groups.items():
        group_cells = []
        for cell_id in ids:
            cell_id = str(cell_id)
            cell_type = types[cell_id]
            color = color_dict[cell_type]
            if pd.isna(soma_z[cell_id]):
                raise ValueError(f'Cell {cell_id} has no valid soma_z in cell_meta')
            skeleton = get_full_skeleton_by_cell_id(cell_id, config)
            xyz = skeleton['features']
            valid = np.isfinite(xyz[:, :3]).all(axis=1)
            nodes = np.flatnonzero(valid)
            xyz = xyz[valid].copy()
            xyz[:, :2] -= xyz[:, :2].mean(axis=0)
            xyz[:, 2] += soma_z[cell_id]
            edges = [(node, neighbor) for node, adjacent in skeleton['neighbors'].items()
                     if node in nodes for neighbor in adjacent
                     if neighbor > node and neighbor in nodes]
            remap = {node: i for i, node in enumerate(nodes)}
            edges = [(remap[a], remap[b]) for a, b in edges]
            group_cells.append((xyz, edges, color, soma_z[cell_id]))
        if group_cells:
            grouped_cells[str(group)] = group_cells

    if not grouped_cells:
        raise ValueError('groups must contain at least one cell ID')
    if figsize is None:
        ncols = max(map(len, grouped_cells.values()))
        figsize = (min(10, max(3, 2.5 * ncols)),
                   min(10, max(2.5, 2.5 * len(grouped_cells))))
    else:
        figsize = (min(figsize[0], 10), min(figsize[1], 10))
    ncols = max(map(len, grouped_cells.values()))
    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(len(grouped_cells), 1, left=0.12, right=0.99,
                             top=0.97, bottom=0.03, hspace=0.18)
    axes_by_group = {}
    cells = [cell for group_cells in grouped_cells.values() for cell in group_cells]
    for row, (group, group_cells) in enumerate(grouped_cells.items()):
        grid = outer[row].subgridspec(2, ncols, hspace=-0.45,
                                      wspace=0.08)
        axes = np.empty((2, ncols), dtype=object)
        for col in range(ncols):
            for view_row, axis in enumerate((1, 2)):
                ax = fig.add_subplot(grid[view_row, col])
                ax.axis('off')
                axes[view_row, col] = ax
            if col >= len(group_cells):
                continue
            xyz, edges, color, soma_depth = group_cells[col]
            for view_row, axis in enumerate((1, 2)):
                points = xyz[:, [0, axis]]
                segments = [[points[a], points[b]] for a, b in edges]
                axes[view_row, col].add_collection(LineCollection(
                    segments, colors=[color], linewidths=linewidth,
                    capstyle='round', joinstyle='round'))
                axes[view_row, col].autoscale_view()
                axes[view_row, col].set_aspect('equal', adjustable='box')
            axes[1, col].axhline(soma_depth, color='black', linewidth=0.5)
        axes_by_group[group] = axes
        fig.text(0.07, 0.97 - (row + 0.5) * 0.94 / len(grouped_cells),
                 group, ha='center', va='center', fontsize=14,
                 fontweight='bold')

    if not scale:
        x = np.concatenate([cell[0][:, 0] for cell in cells])
        y = np.concatenate([cell[0][:, 1] for cell in cells])
        z = np.concatenate([cell[0][:, 2] for cell in cells])
        def limits(values):
            pad = max(np.ptp(values) * 0.03, 1)
            return values.min() - pad, values.max() + pad
        xlim, ylim, zlim = limits(x), limits(y), limits(z)
        for axes in axes_by_group.values():
            for ax in axes[0]:
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
            for ax in axes[1]:
                ax.set_xlim(xlim)
                ax.set_ylim(zlim)
    return fig, axes_by_group




def plot_tsne_interactive(
    cell_meta,
    unknown_labels=True,
    color_by="celltype",
    perplexity=30,
    random=True,
    color_dict=None,
    random_state=42,
):
    required = {"latent", "cell_id", "split"}
    plot_df = cell_meta.copy()
    if not unknown_labels and "celltype_final" in plot_df:
        plot_df = plot_df[plot_df["celltype_final"].notna()].copy()
    plot_df = plot_df[
        plot_df["latent"].apply(lambda x: x is not None and len(x) > 0)
    ].copy()
    embeddings = plot_df["latent"].apply(
        lambda x: np.asarray(x, dtype=np.float32).reshape(-1)
    )
    lengths = embeddings.str.len()
    valid = lengths == lengths.mode().iloc[0]
    plot_df = plot_df.loc[valid].reset_index(drop=True)
    X = np.stack(embeddings.loc[valid].values)
    coordinates = TSNE(
        n_components=2,
        perplexity=perplexity,
        initialization="pca",
        learning_rate="auto",
        n_jobs=-1,
        random_state=random_state,
        verbose=False,
    ).fit(X)

    plot_df[["TSNE1", "TSNE2"]] = np.asarray(coordinates)
    if random:
        order = np.random.default_rng(random_state).permutation(len(plot_df))
        plot_df = plot_df.iloc[order]

    plotted = plot_df.reset_index(drop=True)
    is_val = plotted["split"].eq("val")

    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    ax.set_box_aspect(1)
    ax.set_facecolor("white")
    ax.grid(linestyle="--", linewidth=0.5, alpha=0.2)
    ax.set_axisbelow(True)

    points = []
    handles = []

    if color_by == "celltype":
        colors = plotted["celltype_final"].map(color_dict).fillna("lightgrey")

        for val, marker in [(False, "o"), (True, "^")]:
            mask = is_val == val
            if mask.any():
                points.append(ax.scatter(
                    plotted.loc[mask, "TSNE1"],
                    plotted.loc[mask, "TSNE2"],
                    c=colors.loc[mask],
                    marker=marker,
                    s=24,
                    alpha=0.85,
                    picker=5,
                ))
        present = plotted["celltype_final"].dropna().unique()
        handles = [
            Line2D([], [], marker="o", linestyle="",
                   color=color_dict[label], label=str(label))
            for label in present if label in color_dict
        ]

        if unknown_labels and plotted["celltype_final"].isna().any():
            handles.append(Line2D(
                [], [], marker="o", linestyle="",
                color="lightgrey", label="Unknown"
            ))
    elif color_by == "none":
        for val, marker in [(False, "o"), (True, "^")]:
            mask = is_val == val
            if mask.any():
                points.append(ax.scatter(
                    plotted.loc[mask, "TSNE1"],
                    plotted.loc[mask, "TSNE2"],
                    color="steelblue",
                    marker=marker,
                    s=24,
                    alpha=0.85,
                    picker=5,
                ))

    elif color_by in plotted.columns:
        values = pd.to_numeric(plotted[color_by], errors="coerce").to_numpy()
        finite = np.isfinite(values)

        vmin, vmax = np.nanpercentile(values[finite], [2, 98])
        vcenter = np.nanmedian(values[finite])

        norm = (
            TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
            if vmin < vcenter < vmax
            else mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        )

        for val, marker in [(False, "o"), (True, "^")]:
            mask = (is_val == val).to_numpy() & finite
            if mask.any():
                points.append(ax.scatter(
                    plotted.loc[mask, "TSNE1"],
                    plotted.loc[mask, "TSNE2"],
                    c=values[mask],
                    cmap="RdBu_r",
                    norm=norm,
                    marker=marker,
                    s=24,
                    alpha=0.85,
                    picker=5,
                ))

        fig.colorbar(points[0], ax=ax, label=color_by)
    else:
        raise ValueError(f"Unknown color_by={color_by!r}.")
    if color_by == "celltype":
        celltype_legend = ax.legend(
            handles=handles,
            title="Cell type",
            frameon=False,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=6.5,
            labelspacing=0.3    
        )
        ax.add_artist(celltype_legend)
    split_handles = [
        Line2D([], [], marker="o", linestyle="", color="grey",
               label="Train / other"),
        Line2D([], [], marker="^", linestyle="", color="grey",
               label="Validation"),
    ]

    ax.legend(
        handles=split_handles,
        title="Split",
        frameon=False,
        bbox_to_anchor=(1.02, 0),
        loc="lower left",
        fontsize=7,
        labelspacing=0.3
    )

    cell_id_box = widgets.Text(
        description="Selected cell ID:",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="320px"),
    )

    annotation = ax.annotate(
        "", xy=(0, 0), xytext=(12, 12),
        textcoords="offset points",
        bbox={"boxstyle": "round", "fc": "white", "alpha": 0.95},
        arrowprops={"arrowstyle": "->"},
    )
    annotation.set_visible(False)

    def on_pick(event):
        if event.artist not in points or not len(event.ind):
            return

        collection_idx = points.index(event.artist)
        split_value = [False, True][collection_idx]
        subset = plotted.loc[is_val == split_value].reset_index(drop=True)
        row = subset.iloc[event.ind[0]]

        cell_id_box.value = str(row["cell_id"])
        annotation.xy = (row["TSNE1"], row["TSNE2"])
        annotation.set_text(
            f"Cell ID: {row['cell_id']}\n"
            f"Cell type: {row.get('celltype_final', 'Unknown')}\n"
            f"Split: {row['split']}"
        )
        annotation.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)

    ax.set(
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
        title=f"t-SNE colored by {color_by}",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCCCCC")

    fig.subplots_adjust(left=0.08, right=0.68, top=0.92, bottom=0.10)
    display(cell_id_box)
    plt.show()

    return plot_df



def plot_tsne_interactive_final(
    cell_meta,
    unknown_labels=True,
    color_by="celltype",
    perplexity=30,
    random=True,
    color_dict=None,
    random_state=42,
):
    required = {"latent", "cell_id", "split"}
    plot_df = cell_meta.copy()
    if not unknown_labels and "celltype_final" in plot_df:
        plot_df = plot_df[plot_df["celltype_final"].notna()].copy()
    plot_df = plot_df[
        plot_df["latent"].apply(lambda x: x is not None and len(x) > 0)
    ].copy()
    embeddings = plot_df["latent"].apply(
        lambda x: np.asarray(x, dtype=np.float32).reshape(-1)
    )
    lengths = embeddings.str.len()
    valid = lengths == lengths.mode().iloc[0]
    plot_df = plot_df.loc[valid].reset_index(drop=True)
    X = np.stack(embeddings.loc[valid].values)
    coordinates = TSNE(
        n_components=2,
        perplexity=perplexity,
        initialization="pca",
        learning_rate="auto",
        n_jobs=-1,
        random_state=random_state,
        verbose=False,
    ).fit(X)

    plot_df[["TSNE1", "TSNE2"]] = np.asarray(coordinates)
    if random:
        rng = np.random.default_rng(random_state)
        split_order = []
        for split_name in ("train", "val", "test"):
            split_indices = plot_df.index[plot_df["split"].eq(split_name)].to_numpy()
            split_order.extend(rng.permutation(split_indices))
        other_indices = plot_df.index[~plot_df["split"].isin(["train", "val", "test"])].to_numpy()
        split_order.extend(rng.permutation(other_indices))
        plot_df = plot_df.loc[split_order]

    plotted = plot_df.reset_index(drop=True)
    split_masks = {
        "train": plotted["split"].eq("train"),
        "val": plotted["split"].eq("val"),
        "test": plotted["split"].eq("test"),
    }
    split_masks["other"] = ~plotted["split"].isin(["train", "val", "test"])
    split_styles = [
        ("train", "o", "none"),
        ("other", "o", "none"),
        ("val", "^", "#383A3F"),
        ("test", "s", "#383A3F"),
    ]

    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    ax.set_box_aspect(1)
    ax.set_facecolor("white")
    ax.grid(linestyle="--", linewidth=0.5, alpha=0.2)
    ax.set_axisbelow(True)

    points = []
    point_splits = []
    handles = []

    if color_by == "celltype":
        colors = plotted["celltype_final"].map(color_dict).fillna("lightgrey")

        for split_name, marker, outline in split_styles:
            mask = split_masks[split_name]
            if mask.any():
                points.append(ax.scatter(
                    plotted.loc[mask, "TSNE1"],
                    plotted.loc[mask, "TSNE2"],
                    c=colors.loc[mask],
                    marker=marker,
                    s=24,
                    alpha=0.85,
                    edgecolors=outline if outline != "none" else "none",
                    linewidths=0.55 if outline != "none" else 0,
                    picker=5,
                ))
                point_splits.append(split_name)
        present = plotted["celltype_final"].dropna().unique()
        handles = [
            Line2D([], [], marker="o", linestyle="",
                   color=color_dict[label], label=str(label))
            for label in present if label in color_dict
        ]

        if unknown_labels and plotted["celltype_final"].isna().any():
            handles.append(Line2D(
                [], [], marker="o", linestyle="",
                color="lightgrey", label="Unknown"
            ))
    elif color_by == "none":
        for split_name, marker, outline in split_styles:
            mask = split_masks[split_name]
            if mask.any():
                points.append(ax.scatter(
                    plotted.loc[mask, "TSNE1"],
                    plotted.loc[mask, "TSNE2"],
                    color="steelblue",
                    marker=marker,
                    s=24,
                    alpha=0.85,
                    edgecolors=outline if outline != "none" else "none",
                    linewidths=0.55 if outline != "none" else 0,
                    picker=5,
                ))
                point_splits.append(split_name)

    elif color_by in plotted.columns:
        values = pd.to_numeric(plotted[color_by], errors="coerce").to_numpy()
        finite = np.isfinite(values)

        vmin, vmax = np.nanpercentile(values[finite], [2, 98])
        vcenter = np.nanmedian(values[finite])

        norm = (
            TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
            if vmin < vcenter < vmax
            else mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        )

        for split_name, marker, outline in split_styles:
            mask = split_masks[split_name].to_numpy() & finite
            if mask.any():
                points.append(ax.scatter(
                    plotted.loc[mask, "TSNE1"],
                    plotted.loc[mask, "TSNE2"],
                    c=values[mask],
                    cmap="RdBu_r",
                    norm=norm,
                    marker=marker,
                    s=24,
                    alpha=0.85,
                    edgecolors=outline if outline != "none" else "none",
                    linewidths=0.55 if outline != "none" else 0,
                    picker=5,
                ))
                point_splits.append(split_name)

        fig.colorbar(points[0], ax=ax, label=color_by)
    else:
        raise ValueError(f"Unknown color_by={color_by!r}.")
    if color_by == "celltype":
        celltype_legend = ax.legend(
            handles=handles,
            title="Cell type",
            frameon=False,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=6.5,
            labelspacing=0.3    
        )
        ax.add_artist(celltype_legend)
    split_handles = [
        Line2D([], [], marker="o", linestyle="", color="grey",
               label="Train / other"),
        Line2D([], [], marker="^", linestyle="", color="white",
               markeredgecolor="#B7791F", markeredgewidth=0.8,
               label="Validation"),
        Line2D([], [], marker="s", linestyle="", color="white",
               markeredgecolor="#6B4C7A", markeredgewidth=0.8,
               label="Test"),
    ]

    ax.legend(
        handles=split_handles,
        title="Split",
        frameon=False,
        bbox_to_anchor=(1.02, 0),
        loc="lower left",
        fontsize=7,
        labelspacing=0.3
    )

    cell_id_box = widgets.Text(
        description="Selected cell ID:",
        style={"description_width": "initial"},
        layout=widgets.Layout(width="320px"),
    )

    annotation = ax.annotate(
        "", xy=(0, 0), xytext=(12, 12),
        textcoords="offset points",
        bbox={"boxstyle": "round", "fc": "white", "alpha": 0.95},
        arrowprops={"arrowstyle": "->"},
    )
    annotation.set_visible(False)

    def on_pick(event):
        if event.artist not in points or not len(event.ind):
            return

        collection_idx = points.index(event.artist)
        split_name = point_splits[collection_idx]
        subset = plotted.loc[split_masks[split_name]].reset_index(drop=True)
        row = subset.iloc[event.ind[0]]

        cell_id_box.value = str(row["cell_id"])
        annotation.xy = (row["TSNE1"], row["TSNE2"])
        annotation.set_text(
            f"Cell ID: {row['cell_id']}\n"
            f"Cell type: {row.get('celltype_final', 'Unknown')}\n"
            f"Split: {row['split']}"
        )
        annotation.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)

    ax.set(
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
        title=f"t-SNE colored by {color_by}",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCCCCC")

    fig.subplots_adjust(left=0.08, right=0.68, top=0.92, bottom=0.10)
    display(cell_id_box)
    plt.show()

    return plot_df


def plot_tsne_no_interact(
    cell_meta,
    unknown_labels=True,
    color_by='celltype',
    perplexity=30,
    random=True,
    color_dict=None
):

    if unknown_labels:
        plot_df = cell_meta.copy()
    else:
        plot_df = cell_meta[cell_meta['celltype_final'].notna()].copy()

    X = np.stack(plot_df['latent'].values).astype(np.float32)

    print("Embedding shape:", X.shape)
    print("Embedding dtype:", X.dtype)

    # Run t-SNE
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        initialization='pca',
        learning_rate=200.0,
        n_jobs=-1
    )

    X_tsne = np.array(tsne.fit(X))

    plot_df['TSNE1'] = X_tsne[:, 0]
    plot_df['TSNE2'] = X_tsne[:, 1]

    if random:
        plot_df = plot_df.sample(frac=1).reset_index(drop=True)

    fig, ax = plt.subplots(
        figsize=(8, 5) if color_by != 'celltype' else (12, 5)
    )

    # 1. Color by cell type
    if color_by == 'celltype':

        point_colors = plot_df['celltype_final'].map(color_dict)

        if unknown_labels:
            point_colors = point_colors.fillna('lightgrey')

        ax.scatter(
            plot_df['TSNE1'],
            plot_df['TSNE2'],
            c=point_colors,
            s=15,
            alpha=0.8,
            zorder=2
        )

        from matplotlib.lines import Line2D

        legend_elements = [
            Line2D(
                [0], [0],
                marker='o',
                color='w',
                label=str(celltype),
                markerfacecolor=color,
                markersize=6
            )
            for celltype, color in color_dict.items()
        ]

        if unknown_labels:
            legend_elements.append(
                Line2D(
                    [0], [0],
                    marker='o',
                    color='w',
                    label='Unknown',
                    markerfacecolor='lightgrey',
                    markersize=6
                )
            )

        ax.legend(
            handles=legend_elements,
            title='Cell Type',
            bbox_to_anchor=(1.02, 1),
            loc='upper left',
            ncol=2,
            fontsize=8,
            markerscale=1.5
        )

    # 2. Color by a continuous variable
    elif color_by in plot_df.columns and color_by != 'none':

        values = plot_df[color_by].to_numpy(dtype=float)

        vmin, vmax = np.nanpercentile(values, [2, 98])
        vcenter = np.nanmean(values)

        norm = TwoSlopeNorm(
            vmin=vmin,
            vcenter=vcenter,
            vmax=vmax
        )

        cmap = mpl.colormaps['RdBu_r']

        if random:
            order = np.random.permutation(len(plot_df))
        else:
            order = np.arange(len(plot_df))

        sc = ax.scatter(
            plot_df['TSNE1'].to_numpy()[order],
            plot_df['TSNE2'].to_numpy()[order],
            c=values[order],
            cmap=cmap,
            norm=norm,
            s=15,
            alpha=0.8
        )

        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(color_by)

    # 3. Single color
    elif color_by == 'none':

        ax.scatter(
            plot_df['TSNE1'],
            plot_df['TSNE2'],
            color='steelblue',
            s=15,
            alpha=0.7
        )

    else:
        raise ValueError(
            f"Unknown color_by='{color_by}'. "
            "Use 'celltype', 'none', or a numerical column name."
        )

    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_title(f't-SNE of Neuron Embeddings (colored by {color_by})')

    plt.tight_layout()
    plt.show()

    return plot_df


def plot_cells_xz_scaled(
    cell_ids,
    config,
    merged_df,
    color_dict,
    figsize=None,
    x_spacing=50,
    equal_xz=False,
):
    """Show full skeletons side by side in X-Z view, colored by subtype."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    if isinstance(cell_ids, (str, bytes)) or np.isscalar(cell_ids):
        cell_ids = [cell_ids]
    else:
        cell_ids = list(cell_ids)

    if not cell_ids:
        raise ValueError("cell_ids must contain at least one cell ID")

    id_column = "cell_id" if "cell_id" in merged_df.columns else "cell"
    required_columns = {id_column, "celltype_final", "soma_z"}
    missing = required_columns.difference(merged_df.columns)
    if missing:
        raise ValueError(f"merged_df is missing columns: {sorted(missing)}")

    celltype_by_id = dict(zip(
        merged_df[id_column].astype(str),
        merged_df["celltype_final"],
    ))
    soma_z_by_id = dict(zip(
        merged_df[id_column].astype(str),
        pd.to_numeric(merged_df["soma_z"], errors="coerce"),
    ))

    if figsize is None:
        figsize = (max(12, 3.0 * len(cell_ids)), 4.5)

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfbfb")
    legend_handles = {}

    for cell_index, cell_id in enumerate(cell_ids):
        cell_id = str(cell_id)
        cell = get_full_skeleton_by_cell_id(cell_id, config)
        features = cell["features"]
        neighbors = cell["neighbors"]

        celltype = celltype_by_id.get(cell_id)
        if celltype is None or pd.isna(celltype):
            celltype = "Unknown subtype"

        soma_z = soma_z_by_id.get(cell_id)
        if soma_z is None or pd.isna(soma_z):
            raise ValueError(f"Cell {cell_id} has no valid soma_z in merged_df")

        color = color_dict.get(celltype, "#777777")
        if celltype not in legend_handles:
            legend_handles[celltype] = Line2D(
                [], [], color=color, linewidth=2, label=str(celltype)
            )

        valid = np.isfinite(features[:, [0, 2]]).all(axis=1)
        valid_indices = np.flatnonzero(valid)
        xz = features[valid][:, [0, 2]]
        xz[:, 0] += cell_index * x_spacing
        xz[:, 1] += soma_z

        index_map = {
            int(old): new for new, old in enumerate(valid_indices)
        }
        segments = []
        for node, adjacent in neighbors.items():
            if node not in index_map:
                continue
            for neighbor in adjacent:
                if neighbor > node and neighbor in index_map:
                    segments.append([
                        xz[index_map[node]],
                        xz[index_map[neighbor]],
                    ])

        ax.add_collection(LineCollection(
            segments, colors=[color], linewidths=0.7, alpha=0.85
        ))
        ax.scatter(xz[:, 0], xz[:, 1], color=color, s=1.5, alpha=0.55)

    ax.set_xlabel(f"Display X coordinate (offset by {x_spacing} per cell)", fontsize=12)
    ax.set_ylabel("Absolute Z coordinate", fontsize=12)
    ax.set_title("Selected cell skeletons in X-Z view", fontsize=14)

    # ax.grid(color="#d9d9d9", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=list(legend_handles.values()),
        title="Subtype",
        fontsize=12,
        title_fontsize=13,
        markerscale=0.8,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=min(max(1, len(legend_handles)), 6),
        borderaxespad=0,
        labelspacing=0.3,
        handlelength=1.3,
        columnspacing=0.8,
    )

    # Apply the aspect after all artists and the legend have been added so
    # the final axes layout uses the requested X/Z data-unit scale.
    if equal_xz:
        ax.set_aspect(1.0, adjustable="box")
        fig.canvas.draw()
    else:
        ax.set_aspect(1.6, adjustable="box")

    return fig, ax


def plot_single_cell_xz_scaled(
    cell_ids,
    config,
    merged_df,
    color_dict,
    figsize=None,
    x_spacing=50,
    equal_xz=False,
):
    """Show full skeletons side by side in X-Z view, colored by subtype."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    if isinstance(cell_ids, (str, bytes)) or np.isscalar(cell_ids):
        cell_ids = [cell_ids]
    else:
        cell_ids = list(cell_ids)

    if not cell_ids:
        raise ValueError("cell_ids must contain at least one cell ID")

    id_column = "cell_id" if "cell_id" in merged_df.columns else "cell"
    required_columns = {id_column, "celltype_final", "soma_z"}
    missing = required_columns.difference(merged_df.columns)
    if missing:
        raise ValueError(f"merged_df is missing columns: {sorted(missing)}")

    celltype_by_id = dict(zip(
        merged_df[id_column].astype(str),
        merged_df["celltype_final"],
    ))
    soma_z_by_id = dict(zip(
        merged_df[id_column].astype(str),
        pd.to_numeric(merged_df["soma_z"], errors="coerce"),
    ))

    if figsize is None:
        figsize = (max(12, 3.0 * len(cell_ids)), 4.5)

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfbfb")
    legend_handles = {}

    for cell_index, cell_id in enumerate(cell_ids):
        cell_id = str(cell_id)
        cell = get_full_skeleton_by_cell_id(cell_id, config)
        features = cell["features"]
        neighbors = cell["neighbors"]

        celltype = celltype_by_id.get(cell_id)
        if celltype is None or pd.isna(celltype):
            celltype = "Unknown subtype"

        soma_z = soma_z_by_id.get(cell_id)
        if soma_z is None or pd.isna(soma_z):
            raise ValueError(f"Cell {cell_id} has no valid soma_z in merged_df")

        color = color_dict.get(celltype, "#777777")
        if celltype not in legend_handles:
            legend_handles[celltype] = Line2D(
                [], [], color=color, linewidth=2, label=str(celltype)
            )

        valid = np.isfinite(features[:, [0, 2]]).all(axis=1)
        valid_indices = np.flatnonzero(valid)
        xz = features[valid][:, [0, 2]]
        xz[:, 0] += cell_index * x_spacing
        xz[:, 1] += soma_z

        index_map = {
            int(old): new for new, old in enumerate(valid_indices)
        }
        segments = []
        for node, adjacent in neighbors.items():
            if node not in index_map:
                continue
            for neighbor in adjacent:
                if neighbor > node and neighbor in index_map:
                    segments.append([
                        xz[index_map[node]],
                        xz[index_map[neighbor]],
                    ])

        ax.add_collection(LineCollection(
            segments, colors=[color], linewidths=0.7, alpha=0.85
        ))
        ax.scatter(xz[:, 0], xz[:, 1], color=color, s=1.5, alpha=0.55)

    ax.set_xlabel(f"X coordinate", fontsize=12)
    ax.set_ylabel("Absolute Z coordinate", fontsize=12)
    ax.set_title("Cell skeleton in X-Z view", fontsize=14)

    # ax.grid(color="#d9d9d9", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=list(legend_handles.values()),
        title="Subtype",
        fontsize=12,
        title_fontsize=13,
        markerscale=0.8,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=min(max(1, len(legend_handles)), 6),
        borderaxespad=0,
        labelspacing=0.3,
        handlelength=1.3,
        columnspacing=0.8,
    )

    # Apply the aspect after all artists and the legend have been added so
    # the final axes layout uses the requested X/Z data-unit scale.
    if equal_xz:
        ax.set_aspect(1.0, adjustable="box")
        fig.canvas.draw()
    else:
        ax.set_aspect(1.6, adjustable="box")

    return fig, ax