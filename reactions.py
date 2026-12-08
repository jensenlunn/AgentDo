#!/usr/bin/env python3
"""Catalytic Particle Life — Chemical Oscillator & Ecosystem Evaluator.

Extends 6-species Particle Life with proximity-triggered catalytic reactions:
    A + C -> B + C   (within reaction radius r_react, rate p per step)

Evaluates candidate (force matrix, reaction network) pairs for:
  - Ecological survival (no rapid monoculture collapse; high Shannon entropy)
  - Population dynamics (sustained Lotka-Volterra / BZ oscillations via FFT)
  - Spatial wave / cluster structure

Usage:
  python3 reactions.py                  # Benchmark built-in catalytic regimes
  python3 reactions.py --search 25      # Search random catalytic networks for oscillators
"""

import argparse
import math
import numpy as np

SPECIES = 6

# Built-in catalytic presets:
# Each rule is (substrate A, catalyst C, product B, prob)
PRESETS = {
    "Spiral Waves": {
        "matrix": np.array([
            [ 0.35, -0.15,  0.00,  0.00,  0.00,  0.20],
            [ 0.20,  0.35, -0.15,  0.00,  0.00,  0.00],
            [ 0.00,  0.20,  0.35, -0.15,  0.00,  0.00],
            [ 0.00,  0.00,  0.20,  0.35, -0.15,  0.00],
            [ 0.00,  0.00,  0.00,  0.20,  0.35, -0.15],
            [-0.15,  0.00,  0.00,  0.00,  0.20,  0.35],
        ], dtype=np.float32),
        # Cyclic invasion: each species converts the previous species into itself
        "rules": [
            (0, 1, 1, 0.28),
            (1, 2, 2, 0.28),
            (2, 3, 3, 0.28),
            (3, 4, 4, 0.28),
            (4, 5, 5, 0.28),
            (5, 0, 0, 0.28),
        ],
    },
    "Hypercycle": {
        "matrix": np.array([
            [ 0.50,  0.35, -0.30,  0.00,  0.00, -0.25],
            [-0.25,  0.50,  0.35, -0.30,  0.00,  0.00],
            [ 0.00, -0.25,  0.50,  0.35, -0.30,  0.00],
            [ 0.00,  0.00, -0.25,  0.50,  0.35, -0.30],
            [-0.30,  0.00,  0.00, -0.25,  0.50,  0.35],
            [ 0.35, -0.30,  0.00,  0.00, -0.25,  0.50],
        ], dtype=np.float32),
        # Asymmetric catalytic cycle: C catalyzes A -> B (Eigen-Schuster hypercycle)
        "rules": [
            (0, 2, 1, 0.22),
            (1, 3, 2, 0.22),
            (2, 4, 3, 0.22),
            (3, 5, 4, 0.22),
            (4, 0, 5, 0.22),
            (5, 1, 0, 0.22),
        ],
    },
    "Metabolic Cells": {
        "matrix": np.array([
            [ 0.65,  0.45, -0.45, -0.15,  0.20,  0.35],
            [-0.20,  0.30,  0.50, -0.30, -0.15,  0.20],
            [-0.40, -0.15,  0.65,  0.45, -0.35,  0.20],
            [ 0.20, -0.35, -0.20,  0.30,  0.50, -0.25],
            [ 0.15,  0.20, -0.40, -0.15,  0.60,  0.45],
            [ 0.45, -0.25,  0.15,  0.20, -0.20,  0.25],
        ], dtype=np.float32),
        # Fuel-to-cytoplasm-to-waste cycle across three active membrane pairs
        "rules": [
            (5, 0, 1, 0.30),
            (1, 2, 3, 0.30),
            (3, 4, 5, 0.30),
            (0, 1, 2, 0.22),
            (2, 3, 4, 0.22),
            (4, 5, 0, 0.22),
        ],
    },
    "Predator-Prey Trio": {
        "matrix": np.array([
            [ 0.45,  0.65, -0.55,  0.20, -0.30,  0.20],
            [-0.55,  0.45,  0.65, -0.30,  0.20,  0.20],
            [ 0.65, -0.55,  0.45,  0.20,  0.20, -0.30],
            [ 0.25, -0.20,  0.10,  0.40,  0.55, -0.50],
            [ 0.10,  0.25, -0.20, -0.50,  0.40,  0.55],
            [-0.20,  0.10,  0.25,  0.55, -0.50,  0.40],
        ], dtype=np.float32),
        # Two coupled 3-species rock-paper-scissors ecosystems with cross-bleed
        "rules": [
            (0, 1, 1, 0.30),
            (1, 2, 2, 0.30),
            (2, 0, 0, 0.30),
            (3, 4, 4, 0.30),
            (4, 5, 5, 0.30),
            (5, 3, 3, 0.30),
            (0, 4, 3, 0.08),
            (3, 1, 0, 0.08),
        ],
    },
}


def simulate_chemistry(
    M: np.ndarray,
    rules: list[tuple[int, int, int, float]],
    seed: int = 42,
    n_particles: int = 240,
    width: float = 340.0,
    r_max: float = 65.0,
    r_react: float = 24.0,
    beta: float = 0.30,
    steps: int = 260,
    dt: float = 0.025,
) -> dict:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, width, size=(n_particles, 2)).astype(np.float32)
    vel = np.zeros((n_particles, 2), dtype=np.float32)
    sp = (np.arange(n_particles) % SPECIES).astype(np.int32)
    cooldown = np.zeros(n_particles, dtype=np.int32)

    M32 = M.astype(np.float32)
    damping = np.float32(0.5 ** (dt / 0.08))
    scale = np.float32(r_max * 11.5 * dt)
    w = np.float32(width)
    inv_w = np.float32(1.0 / width)
    rm2 = np.float32(r_max * r_max)
    rr2 = np.float32(r_react * r_react)
    inv_rm = np.float32(1.0 / r_max)
    b = np.float32(beta)
    inv_b = np.float32(1.0 / beta)
    inv_1mb = np.float32(1.0 / (1.0 - beta))
    mid = np.float32(1.0 + beta)
    dt32 = np.float32(dt)

    prod_tbl = np.full((SPECIES, SPECIES), -1, dtype=np.int32)
    prob_tbl = np.zeros((SPECIES, SPECIES), dtype=np.float32)
    for a, c, prod, prob in rules:
        prod_tbl[a, c] = prod
        prob_tbl[a, c] = prob

    pop_hist = np.zeros((steps, SPECIES), dtype=np.float32)
    total_reactions = 0

    for t in range(steps):
        a_mat = M32[sp[:, None], sp[None, :]]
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

        cooldown = np.maximum(0, cooldown - 1)
        if t % 2 == 0 and len(rules) > 0:
            near = (d2 > 1e-4) & (d2 < rr2)
            ready = np.where(cooldown == 0)[0]
            if len(ready) > 0:
                new_sp = sp.copy()
                for i in ready:
                    nbrs = np.where(near[i])[0]
                    if len(nbrs) == 0:
                        continue
                    ai = sp[i]
                    for j in nbrs:
                        cj = sp[j]
                        p = prob_tbl[ai, cj]
                        if p > 0.0 and rng.random() < p:
                            new_sp[i] = prod_tbl[ai, cj]
                            cooldown[i] = 10
                            total_reactions += 1
                            break
                sp = new_sp

        counts = np.bincount(sp, minlength=SPECIES).astype(np.float32) / n_particles
        pop_hist[t] = counts

    tail = pop_hist[steps // 2 :]
    mean_p = np.mean(tail, axis=0)
    alive = int(np.sum(tail[-1] > 0.01))
    nz = mean_p[mean_p > 1e-6]
    entropy = float(-np.sum(nz * np.log(nz)) / math.log(SPECIES))

    osc_std = float(np.mean(np.std(tail, axis=0)))
    centered = tail - mean_p[None, :]
    spec = np.abs(np.fft.rfft(centered, axis=0))[1:]
    spec_power = np.sum(spec ** 2, axis=1)
    peak_ratio = float(np.max(spec_power) / (np.sum(spec_power) + 1e-9)) if len(spec_power) else 0.0

    rxn_rate = total_reactions / (steps * n_particles)
    score = entropy * min(1.0, osc_std / 0.06) * (0.4 + 0.6 * peak_ratio) * (alive / SPECIES)

    return {
        "alive": alive,
        "entropy": round(entropy, 3),
        "osc_std": round(osc_std, 4),
        "spectral_peak": round(peak_ratio, 3),
        "rxn_rate": round(rxn_rate, 4),
        "score": round(score, 3),
        "final_pop": [round(float(x), 3) for x in tail[-1]],
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate Catalytic Particle Life reaction ecosystems.")
    p.add_argument("--search", type=int, default=0, help="Evaluate N random catalytic networks")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = p.parse_args()

    print(f"{'Preset':<20} {'Alive':>5} {'Entropy':>8} {'OscStd':>8} {'Peak':>6} {'Rxn/pt':>8} {'Score':>7}")
    print("-" * 68)
    for name, cfg in PRESETS.items():
        m = simulate_chemistry(cfg["matrix"], cfg["rules"], seed=args.seed)
        print(
            f"{name:<20} {m['alive']:>3}/6 {m['entropy']:>8.3f} {m['osc_std']:>8.4f} "
            f"{m['spectral_peak']:>6.3f} {m['rxn_rate']:>8.4f} {m['score']:>7.3f}"
        )

    if args.search > 0:
        rng = np.random.default_rng(args.seed + 100)
        best = None
        for k in range(args.search):
            M = np.round(rng.uniform(-0.8, 0.8, size=(SPECIES, SPECIES)) * 20) / 20
            n_rules = int(rng.integers(5, 9))
            rules = []
            for _ in range(n_rules):
                a = int(rng.integers(0, SPECIES))
                c = int(rng.integers(0, SPECIES))
                b = (a + int(rng.integers(1, SPECIES))) % SPECIES
                prob = float(np.round(rng.uniform(0.12, 0.35), 2))
                rules.append((a, c, b, prob))
            m = simulate_chemistry(M.astype(np.float32), rules, seed=args.seed + k)
            if best is None or m["score"] > best[0]["score"]:
                best = (m, rules)
        print(f"\nBest random network ({args.search} trials): score={best[0]['score']} alive={best[0]['alive']}/6 entropy={best[0]['entropy']} osc={best[0]['osc_std']}")
        print("Rules (A + C -> B + C, p):", best[1])


if __name__ == "__main__":
    main()
