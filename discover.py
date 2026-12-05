#!/usr/bin/env python3
"""Search 6x6 Particle Life force matrices for emergent non-equilibrium regimes.

Scores candidate interaction matrices by balancing:
  - Sustained kinetic activity (neither frozen nor explosive)
  - Spatial structure (clustered/filamentous rather than uniform gas or a single collapsed blob)
  - Local velocity coherence minus global drift (favoring multi-directional swarms & currents)

Outputs the top matrices along with their shareable URL hash for index.html.
"""

import argparse
import numpy as np

HASH_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDE"


def encode_hash(matrix: np.ndarray) -> str:
    flat = matrix.reshape(-1)
    chars = []
    for v in flat:
        code = int(np.clip(np.round((float(v) + 1.0) * 20.0), 0, 40))
        chars.append(HASH_ALPHABET[code])
    return "#m=" + "".join(chars)


def simulate_and_score(
    M: np.ndarray,
    seed: int = 0,
    n_particles: int = 240,
    width: float = 360.0,
    r_max: float = 65.0,
    beta: float = 0.30,
    steps: int = 160,
    dt: float = 0.025,
):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, width, size=(n_particles, 2))
    vel = np.zeros((n_particles, 2))
    sp = np.arange(n_particles) % 6
    damping = 0.5 ** (dt / 0.08)
    scale = r_max * 11.5 * dt

    for _ in range(steps):
        dx = pos[None, :, 0] - pos[:, None, 0]
        dy = pos[None, :, 1] - pos[:, None, 1]
        dx -= width * np.round(dx / width)
        dy -= width * np.round(dy / width)
        d2 = dx * dx + dy * dy
        mask = (d2 > 1e-4) & (d2 < r_max * r_max)
        d = np.sqrt(np.where(mask, d2, 1.0))
        r = d / r_max
        a = M[sp[:, None], sp[None, :]]
        f = np.where(
            r < beta,
            r / beta - 1.0,
            a * (1.0 - np.abs(2.0 * r - 1.0 - beta) / (1.0 - beta)),
        )
        f = np.where(mask, f / d, 0.0)
        vel[:, 0] = vel[:, 0] * damping + np.sum(dx * f, axis=1) * scale
        vel[:, 1] = vel[:, 1] * damping + np.sum(dy * f, axis=1) * scale
        pos = (pos + vel * dt) % width

    speeds = np.linalg.norm(vel, axis=1)
    mean_speed = float(np.mean(speeds))

    dx = pos[None, :, 0] - pos[:, None, 0]
    dy = pos[None, :, 1] - pos[:, None, 1]
    dx -= width * np.round(dx / width)
    dy -= width * np.round(dy / width)
    d2 = dx * dx + dy * dy
    nbr = (d2 > 1e-4) & (d2 < (0.8 * r_max) ** 2)

    v_norm = vel / (speeds[:, None] + 1e-6)
    local_align = float(np.sum((v_norm @ v_norm.T) * nbr) / (np.sum(nbr) + 1e-6))
    global_align = float(np.linalg.norm(np.mean(v_norm, axis=0)))

    gx = np.floor(pos[:, 0] / (width / 8.0)).astype(int) % 8
    gy = np.floor(pos[:, 1] / (width / 8.0)).astype(int) % 8
    counts = np.bincount(gy * 8 + gx, minlength=64)
    fano = float(np.var(counts) / (np.mean(counts) + 1e-6))
    empty_frac = float(np.mean(counts == 0))

    swirl = max(0.0, local_align - 0.5 * global_align)
    speed_score = np.exp(-((np.log(mean_speed + 1.0) - np.log(85.0)) ** 2) / 0.6)
    struct_score = np.exp(-((empty_frac - 0.50) ** 2) / 0.06) * min(1.0, fano / 6.0)
    score = float(speed_score * struct_score * (0.1 + swirl))
    return score, {
        "speed": mean_speed,
        "local_align": local_align,
        "global_align": global_align,
        "fano": fano,
        "empty": empty_frac,
    }


def main():
    parser = argparse.ArgumentParser(description="Discover emergent Particle Life matrices.")
    parser.add_argument("-n", "--samples", type=int, default=40, help="Number of random matrices to evaluate")
    parser.add_argument("-k", "--top", type=int, default=3, help="Number of top regimes to print")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    results = []
    for i in range(args.samples):
        M = np.round(rng.uniform(-1.0, 1.0, size=(6, 6)) * 20.0) / 20.0
        score, metrics = simulate_and_score(M, seed=args.seed + i)
        results.append((score, metrics, M))

    results.sort(key=lambda item: -item[0])
    for rank, (score, m, M) in enumerate(results[: args.top], start=1):
        print(
            f"#{rank}  score={score:.3f}  speed={m['speed']:.1f}  "
            f"local_align={m['local_align']:.2f}  global_align={m['global_align']:.2f}  "
            f"fano={m['fano']:.1f}  empty={m['empty']:.2f}"
        )
        print(f"    hash: {encode_hash(M)}")
        print(f"    matrix: {np.round(M, 2).tolist()}")


if __name__ == "__main__":
    main()
