import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_reconstruction_comparison(
    target_voxels,
    mesh_coordinates,
    save_path=None,
    method_label='PSO',
    voxel_class_ids=None, 
    elev=20,
    azim=-60,
):
    """Reconstructed target voxels next to the ground-truth mesh."""
    if (target_voxels is None
            or not isinstance(target_voxels, np.ndarray)
            or target_voxels.ndim < 2
            or len(target_voxels) == 0):
        print("Reconstruction plot skipped: no target voxels detected.")
        return None, None

    mesh_arr  = np.asarray(mesh_coordinates)
    voxel_arr = np.asarray(target_voxels)
    n_raw     = len(voxel_arr)

    # keep target class 0
    if voxel_class_ids is not None:
        cls = np.asarray(voxel_class_ids)
        if len(cls) == len(voxel_arr):
            keep = (np.round(cls).astype(int) == 0)
            voxel_arr = voxel_arr[keep]

    # clip to the mesh bounding box
    margin = 0.03
    lo = mesh_arr.min(axis=0) - margin
    hi = mesh_arr.max(axis=0) + margin
    in_bounds = np.all((voxel_arr >= lo) & (voxel_arr <= hi), axis=1)
    voxel_filtered = voxel_arr[in_bounds]

    n_removed = n_raw - len(voxel_filtered)
    if n_removed > 0:
        print(f"[ReconPlot] Removed {n_removed} non-target/out-of-bounds voxels "
              f"({len(voxel_filtered):,} target voxels remain)")

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(f"{method_label} Reconstruction vs. Ground Truth",
                 fontsize=13, fontweight='bold', y=1.01)

    ax1 = fig.add_subplot(121, projection='3d')
    ax1.view_init(elev=elev, azim=azim)
    if len(voxel_filtered) > 0:
        ax1.scatter(
            voxel_filtered[:, 0], voxel_filtered[:, 1], voxel_filtered[:, 2],
            c='blue', s=1, alpha=0.6, rasterized=True,
        )
    ax1.set_title(
        f"Target Voxels Point Cloud\n"
        f"({method_label}: {len(voxel_filtered):,} target voxels)",
        fontsize=11, fontweight='bold',
    )
    ax1.set_xlabel('X (m)', fontsize=9)
    ax1.set_ylabel('Y (m)', fontsize=9)
    ax1.set_zlabel('Z (m)', fontsize=9)

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.view_init(elev=elev, azim=azim)
    ax2.scatter(
        mesh_arr[:, 0], mesh_arr[:, 1], mesh_arr[:, 2],
        c='red', s=1, alpha=0.6, rasterized=True,
    )
    ax2.set_title(
        f"Mesh Coordinates Point Cloud\n(Ground truth: {len(mesh_arr):,} points)",
        fontsize=11, fontweight='bold',
    )
    ax2.set_xlabel('X (m)', fontsize=9)
    ax2.set_ylabel('Y (m)', fontsize=9)
    ax2.set_zlabel('Z (m)', fontsize=9)

    # equal aspect
    mid  = mesh_arr.mean(axis=0)
    span = max((mesh_arr.max(axis=0) - mesh_arr.min(axis=0)).max() / 2, 0.10)
    for ax in [ax1, ax2]:
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close(fig)

    return fig, (ax1, ax2)


def _filter_target_voxels(target_voxels, mesh_arr, voxel_class_ids=None,
                          margin=0.03):
    if (target_voxels is None
            or not isinstance(target_voxels, np.ndarray)
            or target_voxels.ndim < 2
            or len(target_voxels) == 0):
        return np.zeros((0, 3))
    voxel_arr = np.asarray(target_voxels)
    if voxel_class_ids is not None:
        cls = np.asarray(voxel_class_ids)
        if len(cls) == len(voxel_arr):
            voxel_arr = voxel_arr[np.round(cls).astype(int) == 0]
    if len(voxel_arr) == 0:
        return np.zeros((0, 3))
    lo = mesh_arr.min(axis=0) - margin
    hi = mesh_arr.max(axis=0) + margin
    in_bounds = np.all((voxel_arr >= lo) & (voxel_arr <= hi), axis=1)
    return voxel_arr[in_bounds]


def plot_reconstruction_evolution_grid(
    voxel_snapshots,
    mesh_coordinates,
    save_path=None,
    method_label='PSO',
    elev=20,
    azim=-60,
    show_gt_panel=True,
):
    """Reconstructed target points after each iteration."""
    mesh_arr = np.asarray(mesh_coordinates)
    n_iters  = len(voxel_snapshots)
    if n_iters == 0:
        print("Evolution plot skipped: no snapshots.")
        return None

    n_panels = n_iters + (1 if show_gt_panel else 0)
    ncols    = min(3, n_panels)
    nrows    = int(np.ceil(n_panels / ncols))

    fig = plt.figure(figsize=(5 * ncols, 4.5 * nrows))
    fig.suptitle(f"{method_label} Reconstruction Evolution per Viewpoint",
                 fontsize=14, fontweight='bold', y=1.005)

    # same bounds for all panels
    mid  = mesh_arr.mean(axis=0)
    span = max((mesh_arr.max(axis=0) - mesh_arr.min(axis=0)).max() / 2, 0.10)

    def _style(ax):
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)

    prev_count = 0
    for i, snap in enumerate(voxel_snapshots):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection='3d')
        filt = _filter_target_voxels(snap, mesh_arr)
        count = len(filt)
        if count > 0:
            ax.scatter(filt[:, 0], filt[:, 1], filt[:, 2],
                       c='blue', s=1, alpha=0.6, rasterized=True)
        delta = count - prev_count
        sign  = f"+{delta}" if delta >= 0 else f"{delta}"
        ax.set_title(f"View {i + 1}\n{count:,} voxels ({sign})",
                     fontsize=10, fontweight='bold')
        _style(ax)
        prev_count = count

    if show_gt_panel:
        ax = fig.add_subplot(nrows, ncols, n_panels, projection='3d')
        ax.scatter(mesh_arr[:, 0], mesh_arr[:, 1], mesh_arr[:, 2],
                   c='red', s=1, alpha=0.6, rasterized=True)
        ax.set_title(f"Ground Truth\n({len(mesh_arr):,} points)",
                     fontsize=10, fontweight='bold')
        _style(ax)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close(fig)
    return fig


def plot_reconstruction_single_iter(
    target_voxels,
    mesh_coordinates,
    iteration,
    save_path=None,
    method_label='PSO',
    **kwargs,
):
    """Reconstruction vs ground truth for one iteration."""
    label = f"{method_label} (View {iteration})"
    return plot_reconstruction_comparison(
        target_voxels=target_voxels,
        mesh_coordinates=mesh_coordinates,
        save_path=save_path,
        method_label=label,
        **kwargs,
    )
