#!/usr/bin/env python3
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
WORLDS_SRC = os.path.join(REPO, "ros2_ws", "ur5e_d455_description", "worlds")
WORLDS_INSTALL = os.path.join(
    REPO, "ros2_ws", "install", "ur5e_d455_description", "share", "ur5e_d455_description", "worlds")

# Bunny pose/scale must match fair_comparison_config.TARGET_GEOMETRY["bunny"].
BUNNY_POSE = np.array([0.50, -0.30, 0.85])
BUNNY_SCALE = 1.2
CAMERA_START = np.array([0.50, 0.30, 0.92])   # target (0.5,-0.3,0.92) + 0.60 m standoff in +y
TARGET = np.array([0.50, -0.30, 0.92])

# name -> list of (box name, center xyz, full size xyz). Camera looks along -y.
SCENARIOS = {
    # one wall partly in front of the target: ~49% of the start view hidden
    "simple": [
        ("wall", (0.580, -0.200, 0.920), (0.100, 0.020, 0.260)),
    ],
    # a centre box hides the start view (~86%); two staggered wing boxes leave gaps that are
    # visible only from two opposite diagonals -> two separated local optima in the utility
    "complex": [
        ("box_center", (0.520, -0.185, 0.925), (0.140, 0.030, 0.130)),
        ("box_wing_a", (0.430, -0.130, 1.000), (0.110, 0.030, 0.100)),
        ("box_wing_b", (0.610, -0.130, 0.850), (0.110, 0.030, 0.100)),
    ],
}
COLOR = "0.55 0.55 0.55 1"


def bunny_points():
    ns = {"ns": "http://www.collada.org/2005/11/COLLADASchema"}
    root = ET.parse(os.path.join(HERE, "meshes", "bunny.dae")).getroot()
    arr = root.find(".//ns:float_array[@id='bun_zipper-mesh-positions-array']", ns)
    v = np.array(list(map(float, arr.text.split()))).reshape(-1, 3)
    # same transform as test_baseline_node.get_mesh_coordinates()
    return np.column_stack([-v[:, 0], v[:, 2], v[:, 1] - 0.05]) * BUNNY_SCALE + BUNNY_POSE


def _segments_hit_box(origin, pts, center, size):
    """Slab test: does the segment origin->pts[i] pass through the AABB?"""
    lo = np.asarray(center) - np.asarray(size) / 2
    hi = np.asarray(center) + np.asarray(size) / 2
    d = pts - origin
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - origin) / d
        t2 = (hi - origin) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmin <= 1.0)


def _look_at_project(cam, pts, f=685.0, w=600, h=450):
    fwd = TARGET - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = pts - cam
    z = rel @ fwd
    u = f * (rel @ right) / z + w / 2
    v = -f * (rel @ up) / z + h / 2
    return u, v, z


def visible_fraction(cam, pts, boxes, px=3):
    """Fraction of the surface points that are self-visible from cam AND not behind an occluder.

    Self-visibility via a coarse z-buffer (px pixel bins); returns (visible, self_visible) counts.
    """
    u, v, z = _look_at_project(cam, pts)
    key = (np.floor(u / px).astype(int) * 100000 + np.floor(v / px).astype(int))
    order = np.lexsort((z, key))
    k_sorted, z_sorted = key[order], z[order]
    first = np.r_[True, k_sorted[1:] != k_sorted[:-1]]
    zmin = np.repeat(z_sorted[first], np.diff(np.r_[np.flatnonzero(first), len(z_sorted)]))
    self_vis = np.zeros(len(pts), bool)
    self_vis[order] = z_sorted <= zmin + 0.004
    blocked = np.zeros(len(pts), bool)
    for _, c, s in boxes:
        blocked |= _segments_hit_box(cam, pts, c, s)
    return int((self_vis & ~blocked).sum()), int(self_vis.sum())


def visibility_map(pts, boxes, n=29):
    """Visible fraction (rel. to the unoccluded start view) over the camera's x-z start plane."""
    xs = np.linspace(CAMERA_START[0] - 0.35, CAMERA_START[0] + 0.35, n)
    zs = np.linspace(CAMERA_START[2] - 0.22, CAMERA_START[2] + 0.22, n)
    ref = visible_fraction(CAMERA_START, pts, [])[0]
    M = np.zeros((n, n))
    for i, zc in enumerate(zs):
        for j, xc in enumerate(xs):
            M[i, j] = visible_fraction(np.array([xc, CAMERA_START[1], zc]), pts, boxes)[0] / ref
    return xs, zs, M


def manifest(name):
    return {"scenario": f"pso_{name}",
            "panels": [{"name": n, "center": list(c), "half": [s / 2 for s in sz]}
                       for n, c, sz in SCENARIOS[name]]}


def write_world(name):
    base = open(os.path.join(WORLDS_SRC, "ur5e_world.sdf")).read()
    models = []
    for n, c, s in SCENARIOS[name]:
        size = " ".join(f"{v:.3f}" for v in s)
        models.append(f"""    <model name="{n}">
      <static>true</static>
      <pose>{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><box><size>{size}</size></box></geometry></collision>
        <visual name="visual">
          <geometry><box><size>{size}</size></box></geometry>
          <material><ambient>{COLOR}</ambient><diffuse>{COLOR}</diffuse></material>
        </visual>
      </link>
    </model>
""")
    marker = "  </world>"
    assert base.count(marker) == 1
    world = base.replace(marker, f"    <!-- generated by make_pso_scenarios.py (OCC=pso_{name}) -->\n"
                         + "".join(models) + marker)
    fname = f"ur5e_world_pso_{name}.sdf"
    with open(os.path.join(WORLDS_SRC, fname), "w") as f:
        f.write(world)
    link = os.path.join(WORLDS_INSTALL, fname)
    if os.path.isdir(WORLDS_INSTALL) and not os.path.lexists(link):
        os.symlink(os.path.join(WORLDS_SRC, fname), link)
    with open(os.path.join(HERE, f"pso_occluders_{name}.json"), "w") as f:
        json.dump(manifest(name), f, indent=2)
    return fname


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", help="write a visibility-map PNG")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()

    pts = bunny_points()
    ref, _ = visible_fraction(CAMERA_START, pts, [])
    print(f"unoccluded start view: {ref} of {len(pts)} surface points self-visible")
    maps = {}
    for name, boxes in SCENARIOS.items():
        vis, _ = visible_fraction(CAMERA_START, pts, boxes)
        xs, zs, M = visibility_map(pts, boxes)
        maps[name] = (xs, zs, M)
        print(f"pso_{name:8s} hidden at start: {100 * (1 - vis / ref):5.1f}%   "
              f"best start-plane view: {100 * M.max():5.1f}% visible")
        if not a.no_write:
            print("   wrote", write_world(name), "+", f"pso_occluders_{name}.json")

    if a.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(2, 2, figsize=(9, 8))
        for c, name in enumerate(SCENARIOS):
            boxes = SCENARIOS[name]
            a0 = ax[0, c]
            u, v, _ = _look_at_project(CAMERA_START, pts)
            a0.scatter(u, v, s=0.3, c="#c0392b")
            for n, cc, s in boxes:
                corners = np.array([[cc[0] + dx * s[0] / 2, cc[1] + s[1] / 2, cc[2] + dz * s[2] / 2]
                                    for dx in (-1, 1) for dz in (-1, 1)])
                cu, cv, _ = _look_at_project(CAMERA_START, corners)
                a0.add_patch(Rectangle((cu.min(), cv.min()), np.ptp(cu), np.ptp(cv),
                                       color="gray", alpha=0.75))
            a0.set_xlim(0, 600); a0.set_ylim(450, 0); a0.set_aspect("equal")
            a0.set_title(f"pso_{name}: start camera image")
            xs, zs, M = maps[name]
            a1 = ax[1, c]
            im = a1.imshow(M * 100, origin="lower", extent=(xs[0], xs[-1], zs[0], zs[-1]),
                           vmin=0, vmax=100, cmap="viridis", aspect="auto")
            a1.plot(*CAMERA_START[[0, 2]], "w+", ms=10)
            a1.set_xlabel("camera x"); a1.set_ylabel("camera z")
            a1.set_title("visible fraction over camera plane (%)")
            fig.colorbar(im, ax=a1)
        fig.tight_layout()
        fig.savefig(a.preview, dpi=110)
        print("preview:", a.preview)


if __name__ == "__main__":
    main()
