import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

import os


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
