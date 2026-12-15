#!/usr/bin/env python3
import argparse

import numpy as np

import make_pso_scenarios as mps


def random_layout(rng, pts, ref):
    while True:
        boxes = []
        for i in range(rng.integers(1, 4)):
            c = mps.TARGET + [rng.uniform(-0.10, 0.10), 0.0, rng.uniform(-0.09, 0.09)]
            c[1] = rng.uniform(-0.20, -0.12)
            s = np.array([rng.uniform(0.06, 0.14), rng.uniform(0.02, 0.03), rng.uniform(0.06, 0.16)])
            h = s / 2
            corners = c + h * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            if np.linalg.norm(corners - mps.TARGET, axis=1).max() > 0.40:  # inside the 0.45 m standoff
                continue
            if np.linalg.norm(np.maximum(np.abs(pts - c) - h, 0), axis=1).min() < 0.01:  # bunny
                continue
            if any(np.all(np.abs(c - b[1]) < h + np.array(b[2]) / 2 + 0.01) for b in boxes):
                continue
            boxes.append((f"box_{i}", tuple(c.round(3)), tuple(s.round(3))))
        if boxes:
            hidden = 1 - mps.visible_fraction(mps.CAMERA_START, pts, boxes)[0] / ref
            if 0.40 <= hidden <= 0.90:
                return boxes, hidden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pts = mps.bunny_points()
    ref = mps.visible_fraction(mps.CAMERA_START, pts, [])[0]
    for k in range(1, a.n + 1):
        boxes, hidden = random_layout(rng, pts, ref)
        mps.SCENARIOS[f"rand{k}"] = boxes
        mps.write_world(f"rand{k}")
        print(f"pso_rand{k}: {len(boxes)} box(es), {100 * hidden:.1f}% of the start view hidden")


if __name__ == "__main__":
    main()
