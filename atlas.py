#!/usr/bin/env python3
"""MAP-Elites Behavioral Atlas for 6-species Particle Life.

Evolves a 5x5 grid of qualitatively distinct artificial chemistry regimes across
two behavioral dimensions:
  - X axis: Spatial Clustering (empty fraction of an 8x8 spatial grid)
  - Y axis: Kinetic Activity (log-scaled mean particle speed)

Within each niche, elites are selected for sustained non-degenerate structure,
local coherence (swirl for active worlds, crisp segregation/spacing for static
worlds), and stability over time.

Usage:
  python3 atlas.py                     # Evolve a 5x5 atlas and print summary
  python3 atlas.py --update-html atlas.html
  python3 atlas.py --json atlas.json -g 300 --seed 11
"""

import argparse
import json
import re
import time
import numpy as np

HASH_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDE"


def encode_hash(matrix: np.ndarray) -> str:
    flat = matrix.reshape(-1)
    chars = []
    for v in flat:
        code = int(np.clip(np.round((float(v) + 1.0) * 20.0), 0, 40))
        chars.append(HASH_ALPHABET[code])
    return "#m=" + "".join(chars)


def quantize(M: np.ndarray) -> np.ndarray:
    return np.clip(np.round(M * 20.0) / 20.0, -1.0, 1.0).astype(np.float32)


def simulate_metrics(
    M: np.ndarray,
    seed: int = 0,
    n_particles: int = 216,
    width: float = 340.0,
    r_max: float = 65.0,
    beta: float = 0.30,
    steps: int = 180,
    dt: float = 0.025,
):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, width, size=(n_particles, 2)).astype(np.float32)
    vel = np.zeros((n_particles, 2), dtype=np.float32)
    sp = (np.arange(n_particles) % 6).astype(np.int32)
    M32 = M.astype(np.float32)
    a_mat = M32[sp[:, None], sp[None, :]]

    damping = np.float32(0.5 ** (dt / 0.08))
    scale = np.float32(r_max * 11.5 * dt)
    w = np.float32(width)
    inv_w = np.float32(1.0 / width)
    rm = np.float32(r_max)
    rm2 = np.float32(r_max * r_max)
    inv_rm = np.float32(1.0 / r_max)
    b = np.float32(beta)
    inv_b = np.float32(1.0 / beta)
    inv_1mb = np.float32(1.0 / (1.0 - beta))
    mid = np.float32(1.0 + beta)
    dt32 = np.float32(dt)

    speed_history = []
    for t in range(steps):
        dx = pos[None, :, 0] - pos[:, None, 0]
        dy = pos[None, :, 1] - pos[:, None, 1]
        dx -= w * np.round(dx * inv_w)
        dy -= w * np.round(dy * inv_w)
        d2 = dx * dx + dy * dy
        mask = (d2 > 1e-4) & (d2 < rm2)
        d = np.sqrt(np.where(mask, d2, np.float32(1.0)))
        r = d * inv_rm
        f = np.where(
            r < b,
            r * inv_b - np.float32(1.0),
            a_mat * (np.float32(1.0) - np.abs(np.float32(2.0) * r - mid) * inv_1mb),
        )
        f = np.where(mask, f / d, np.float32(0.0))
        vel[:, 0] = vel[:, 0] * damping + np.sum(dx * f, axis=1) * scale
        vel[:, 1] = vel[:, 1] * damping + np.sum(dy * f, axis=1) * scale
        pos = (pos + vel * dt32) % w
        if t >= steps - 40 and t % 10 == 0:
            speed_history.append(float(np.mean(np.linalg.norm(vel, axis=1))))

    speeds = np.linalg.norm(vel, axis=1)
    mean_speed = float(np.mean(speeds))
    speed_stability = float(1.0 / (1.0 + np.std(speed_history) / (mean_speed + 1.0)))

    dx = pos[None, :, 0] - pos[:, None, 0]
    dy = pos[None, :, 1] - pos[:, None, 1]
    dx -= w * np.round(dx * inv_w)
    dy -= w * np.round(dy * inv_w)
    d2 = dx * dx + dy * dy
    nbr = (d2 > 1e-4) & (d2 < np.float32((0.8 * r_max) ** 2))
    nbr_count = float(np.sum(nbr))

    # Behavioral Descriptor 1: Spatial Clustering (empty fraction of 8x8 grid)
    gx = np.floor(pos[:, 0] / (width / 8.0)).astype(int) % 8
    gy = np.floor(pos[:, 1] / (width / 8.0)).astype(int) % 8
    counts = np.bincount(gy * 8 + gx, minlength=64)
    empty_frac = float(np.mean(counts == 0))
    fano = float(np.var(counts) / (np.mean(counts) + 1e-6))

    # Behavioral Descriptor 2: Kinetic Activity (log speed normalized to [0, 1])
    activity = float(
        np.clip((np.log(mean_speed + 1.0) - np.log(3.0)) / (np.log(175.0) - np.log(3.0)), 0.0, 1.0)
    )

    v_norm = vel / (speeds[:, None] + np.float32(1e-6))
    local_align = float(np.sum((v_norm @ v_norm.T) * nbr) / (nbr_count + 1e-6))
    global_align = float(np.linalg.norm(np.mean(v_norm, axis=0)))
    swirl = max(0.0, local_align - 0.5 * global_align)

    same_sp = sp[:, None] == sp[None, :]
    same_nbr = float(np.sum(nbr & same_sp)) / (nbr_count + 1e-6)

    avg_deg = nbr_count / n_particles
    deg_score = float(np.exp(-((np.log(avg_deg + 1.0) - np.log(16.0)) ** 2) / 1.3))
    drift_penalty = float(1.0 - 0.65 * global_align)
    order_term = (1.0 - activity) * (
        0.3 + min(1.0, fano / 5.0) * 0.5 + abs(same_nbr - 1.0 / 6.0)
    ) + activity * (0.25 + 1.5 * swirl)
    quality = float(deg_score * drift_penalty * speed_stability * order_term)

    asym = float(np.linalg.norm(M - M.T) / (np.linalg.norm(M) + 1e-6))

    return {
        "quality": round(quality, 3),
        "clustering": round(empty_frac, 3),
        "activity": round(activity, 3),
        "speed": round(mean_speed, 1),
        "swirl": round(swirl, 3),
        "fano": round(fano, 2),
        "asymmetry": round(asym, 3),
        "hash": encode_hash(M),
        "matrix": np.round(M.astype(float), 2).tolist(),
    }


def mutate(M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    child = M.astype(np.float64).copy()
    mode = rng.random()
    if mode < 0.50:
        k = int(rng.integers(2, 9))
        idx = rng.choice(36, size=k, replace=False)
        flat = child.reshape(-1)
        flat[idx] += rng.normal(0.0, 0.25, size=k)
    elif mode < 0.72:
        sym = 0.5 * (child + child.T)
        anti = 0.5 * (child - child.T)
        alpha = rng.uniform(0.25, 0.75)
        child = (1.0 - alpha) * child + alpha * (sym if rng.random() < 0.5 else anti)
    elif mode < 0.88:
        # Global attraction/repulsion shift (explores clustering axis)
        child += rng.normal(0.0, 0.18)
    else:
        i = int(rng.integers(0, 6))
        if rng.random() < 0.5:
            child[i, :] += rng.normal(0.0, 0.25, size=6)
        else:
            np.fill_diagonal(child, np.diag(child) + rng.normal(0.0, 0.30, size=6))
    return quantize(child)


def classify_regime(bx: int, by: int) -> str:
    """Assign a descriptive phase label from (clustering_bin, activity_bin)."""
    labels = [
        # by=0 (Static / Crystalline)
        ["Dilute Lattice", "Mosaic Glass", "Cellular Foam", "Dense Droplets", "Collapsed Core"],
        # by=1 (Creeping / Slow)
        ["Slow Drift", "Creeping Web", "Breathing Cells", "Gliding Colonies", "Heavy Globules"],
        # by=2 (Moderate Flow)
        ["Laminar Streams", "Braided Currents", "Mitotic Clusters", "Roaming Pods", "Tumbling Cores"],
        # by=3 (Active Swarms)
        ["Active Gas", "Swirl Filaments", "Predator Packs", "Vortex Swarms", "Dense Cyclones"],
        # by=4 (Turbulent / Hyperactive)
        ["Kinetic Plasma", "Chaotic Jets", "Turbulent Eddies", "Storm Cells", "Hyper-Vortices"],
    ]
    return labels[by][bx]


def run_map_elites(grid_size: int = 5, init_samples: int = 80, generations: int = 240, seed: int = 11):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    archive = {}

    def to_cell(clustering: float, activity: float):
        bx = int(np.clip((clustering - 0.08) / (0.72 - 0.08) * grid_size, 0, grid_size - 1))
        by = int(np.clip((activity - 0.04) / (0.94 - 0.04) * grid_size, 0, grid_size - 1))
        return (bx, by)

    total = init_samples + generations
    for i in range(total):
        if i < init_samples or not archive:
            mod = i % 5
            if mod == 0:
                A = rng.uniform(-1.0, 1.0, size=(6, 6))
                M = quantize(0.5 * (A + A.T))
            elif mod == 1:
                A = rng.uniform(-1.0, 1.0, size=(6, 6))
                M = quantize(0.65 * (A - A.T) + 0.35 * np.eye(6) * rng.uniform(0.2, 0.8))
            elif mod == 2:
                # Positive-biased (high clustering)
                A = rng.uniform(-0.3, 1.0, size=(6, 6))
                M = quantize(0.5 * (A + A.T) if i % 2 == 0 else A)
            elif mod == 3:
                # Negative-biased (low clustering / lattice)
                A = rng.uniform(-1.0, 0.4, size=(6, 6))
                M = quantize(0.5 * (A + A.T) if i % 2 == 0 else A)
            else:
                M = quantize(rng.uniform(-1.0, 1.0, size=(6, 6)))
        else:
            keys = list(archive.keys())
            parent_key = keys[int(rng.integers(0, len(keys)))]
            M = mutate(archive[parent_key][1], rng)

        res = simulate_metrics(M, seed=seed + i)
        cell = to_cell(res["clustering"], res["activity"])
        if cell not in archive or res["quality"] > archive[cell][0]:
            archive[cell] = (res["quality"], M, res)

    elapsed = time.time() - t0
    cells = []
    for by in range(grid_size):
        for bx in range(grid_size):
            if (bx, by) in archive:
                _, _, r = archive[(bx, by)]
                entry = {"bx": bx, "by": by, "name": classify_regime(bx, by), **r}
                cells.append(entry)

    payload = {
        "grid_size": grid_size,
        "evaluated": total,
        "filled": len(cells),
        "seed": seed,
        "elapsed_s": round(elapsed, 1),
        "x_axis": "Spatial Clustering",
        "y_axis": "Kinetic Activity",
        "cells": cells,
    }
    return payload


def update_html(html_path: str, payload: dict):
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()
    pattern = r"(/\* ATLAS_DATA_START \*/)(.*?)(/\* ATLAS_DATA_END \*/)"
    data_json = json.dumps(payload, separators=(",", ":"))
    new_html, count = re.subn(
        pattern,
        lambda m: f"{m.group(1)}\n      const ATLAS_DATA = {data_json};\n      {m.group(3)}",
        html,
        flags=re.DOTALL,
    )
    if count != 1:
        raise RuntimeError(f"Expected ATLAS_DATA markers in {html_path}, found {count}")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(new_html)


def main():
    parser = argparse.ArgumentParser(description="Evolve a 5x5 MAP-Elites Particle Life atlas.")
    parser.add_argument("-i", "--init", type=int, default=80, help="Initial random/seeded samples")
    parser.add_argument("-g", "--generations", type=int, default=240, help="Mutational search steps")
    parser.add_argument("--seed", type=int, default=11, help="Random seed")
    parser.add_argument("--json", type=str, default="", help="Optional path to write JSON archive")
    parser.add_argument("--update-html", type=str, default="", help="Update embedded ATLAS_DATA in an HTML file")
    args = parser.parse_args()

    payload = run_map_elites(grid_size=5, init_samples=args.init, generations=args.generations, seed=args.seed)
    print(
        f"Evaluated {payload['evaluated']} worlds in {payload['elapsed_s']}s "
        f"-> filled {payload['filled']}/{payload['grid_size']**2} niches\n"
    )
    by_coord = {(c["bx"], c["by"]): c for c in payload["cells"]}
    for by in range(payload["grid_size"] - 1, -1, -1):
        parts = []
        for bx in range(payload["grid_size"]):
            c = by_coord.get((bx, by))
            if c:
                parts.append(f"[{c['quality']:4.2f} v={c['speed']:5.1f} α={c['asymmetry']:.2f}]")
            else:
                parts.append("[       empty        ]")
        print(f"Act {by}: " + " ".join(parts))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote {args.json}")

    if args.update_html:
        update_html(args.update_html, payload)
        print(f"Updated {args.update_html}")


if __name__ == "__main__":
    main()
