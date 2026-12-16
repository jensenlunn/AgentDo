#!/usr/bin/env python3
"""Multi-Law Biome Osmosis & Species Chromatography Scanner for Particle Life.

Places two 6-species interaction laws (Biome A and Biome B) side by side on a
periodic torus with two smooth, equal-area phase boundaries:
  M(x) = (1 - w(x)) * M_A + w(x) * M_B

Even with zero external potential walls, asymmetric motility and cohesion across
the permeable law boundary drive two emergent phenomena:
  1. Active Osmosis          : Spontaneous density imbalance (% mass in A vs B)
  2. Species Chromatography  : Selective sorting of individual species across
                               the boundary (measured by species spread and
                               Jensen-Shannon divergence between A and B)

Usage:
  python3 biomes_scan.py                              # Scan all 21 preset pairs
  python3 biomes_scan.py --a Colonies --b Currents    # Detailed per-species breakdown
  python3 biomes_scan.py --a Crystals --b "#m=..."    # Compare a preset vs #m=... hash
"""

import argparse
import json
import math
import numpy as np

HASH_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDE"
HASH_INDEX = {c: i for i, c in enumerate(HASH_ALPHABET)}

SPECIES_NAMES = ["Red", "Gold", "Mint", "Blue", "Violet", "Ivory"]

PRESETS = {
    "Crystals": [
        [ 0.60, -0.40,  0.20, -0.40,  0.20, -0.40],
        [-0.40,  0.60, -0.40,  0.20, -0.40,  0.20],
        [ 0.20, -0.40,  0.60, -0.40,  0.20, -0.40],
        [-0.40,  0.20, -0.40,  0.60, -0.40,  0.20],
        [ 0.20, -0.40,  0.20, -0.40,  0.60, -0.40],
        [-0.40,  0.20, -0.40,  0.20, -0.40,  0.60],
    ],
    "Snakes": [
        [ 0.75,  0.45, -0.20,  0.00,  0.00, -0.35],
        [-0.35,  0.75,  0.45, -0.20,  0.00,  0.00],
        [ 0.00, -0.35,  0.75,  0.45, -0.20,  0.00],
        [ 0.00,  0.00, -0.35,  0.75,  0.45, -0.20],
        [-0.20,  0.00,  0.00, -0.35,  0.75,  0.45],
        [ 0.45, -0.20,  0.00,  0.00, -0.35,  0.75],
    ],
    "Currents": [
        [ 0.65,  0.85, -0.60,  0.85, -0.95,  0.85],
        [ 0.90, -1.00,  0.55,  0.95,  0.80,  0.95],
        [ 0.10, -0.85,  0.70,  0.25,  0.25, -0.15],
        [ 0.15, -0.70,  0.50, -0.85,  0.45,  0.70],
        [-0.05,  0.00, -0.40,  0.95,  0.45, -0.25],
        [-0.65, -0.55, -0.05,  0.90,  0.45, -0.55],
    ],
    "Membranes": [
        [ 0.85,  0.35, -0.60, -0.40, -0.40, -0.40],
        [ 0.55,  0.10, -0.30, -0.20, -0.20, -0.20],
        [-0.50, -0.20,  0.85,  0.35, -0.40, -0.40],
        [-0.30, -0.10,  0.55,  0.10, -0.20, -0.20],
        [-0.40, -0.20, -0.40, -0.20,  0.80,  0.40],
        [-0.20, -0.10, -0.20, -0.10,  0.55,  0.10],
    ],
    "Colonies": [
        [ 0.70,  0.30,  0.60,  0.05,  0.25, -0.40],
        [ 0.45, -0.60,  0.40,  0.70, -0.75,  0.25],
        [-0.80,  0.45, -0.85,  0.85, -0.75,  0.90],
        [ 0.60,  0.20,  0.55,  0.60,  0.90, -0.50],
        [ 0.20, -0.80,  0.25, -0.65,  0.15,  0.15],
        [-0.05,  0.05,  0.55,  0.60,  0.00,  0.20],
    ],
    "Symbiosis": [
        [ 0.30,  0.80, -0.45, -0.45, -0.20,  0.10],
        [ 0.80,  0.20, -0.45, -0.45,  0.10, -0.20],
        [-0.45, -0.45,  0.30,  0.80, -0.20,  0.10],
        [-0.45, -0.45,  0.80,  0.20,  0.10, -0.20],
        [ 0.25, -0.15, -0.15,  0.25,  0.40,  0.75],
        [-0.15,  0.25,  0.25, -0.15,  0.75,  0.40],
    ],
    "Predators": [
        [ 0.40,  0.90, -0.60,  0.00, -0.20,  0.30],
        [-0.75,  0.30,  0.85, -0.40,  0.00, -0.10],
        [ 0.50, -0.70,  0.35,  0.80, -0.35,  0.00],
        [ 0.00,  0.40, -0.70,  0.35,  0.85, -0.30],
        [ 0.25,  0.00,  0.45, -0.70,  0.30,  0.85],
        [-0.65,  0.20,  0.00,  0.40, -0.70,  0.35],
    ],
}


def decode_matrix(spec: str):
    """Resolve a preset name (case-insensitive) or #m=... hash to (label, 6x6 array)."""
    for name, mat in PRESETS.items():
        if name.lower() == spec.strip().lower():
            return name, np.array(mat, dtype=np.float64)

    raw = spec.strip()
    if raw.startswith("#m="):
        raw = raw[3:]
    elif raw.startswith("m="):
        raw = raw[2:]
    if len(raw) == 36 and all(c in HASH_INDEX for c in raw):
        vals = [(HASH_INDEX[c] - 20) / 20.0 for c in raw]
        return f"#m={raw[:8]}...", np.array(vals, dtype=np.float64).reshape(6, 6)

    raise ValueError(f"Unknown preset or invalid #m=... hash: {spec!r}")


def jensen_shannon_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits in [0, 1] between two discrete distributions."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    sp, sq = p.sum(), q.sum()
    if sp <= 0 or sq <= 0:
        return 0.0
    p = p / sp
    q = q / sq
    m = 0.5 * (p + q)
    kl_p = np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p / np.maximum(m, 1e-12), 1.0)), 0.0))
    kl_q = np.sum(np.where(q > 0, q * np.log2(np.where(q > 0, q / np.maximum(m, 1e-12), 1.0)), 0.0))
    return float(0.5 * (kl_p + kl_q))


def simulate_biome_pair(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    n_particles: int = 360,
    width: float = 720.0,
    height: float = 480.0,
    steps: int = 500,
    dt: float = 0.02,
    softness: float = 20.0,
    seed: int = 42,
):
    """Run one periodic two-biome simulation and measure steady-state partitioning."""
    rng = np.random.default_rng(seed)
    px = rng.uniform(0.0, width, n_particles)
    py = rng.uniform(0.0, height, n_particles)
    vx = rng.uniform(-15.0, 15.0, n_particles)
    vy = rng.uniform(-15.0, 15.0, n_particles)
    sp = np.arange(n_particles) % 6

    r_max = 88.0
    r_max_sq = r_max * r_max
    beta = 0.30
    inv_beta = 1.0 / beta
    inv_1m_beta = 1.0 / (1.0 - beta)
    mid = 1.0 + beta
    damping = 0.5 ** (dt / 0.08)
    scale = r_max * 11.5 * dt
    half_w, half_h = width * 0.5, height * 0.5

    # Toroidally smooth equal-area slab: x in [0, W/2) -> A (wB ~ 0), [W/2, W) -> B (wB ~ 1)
    k_slope = (width / (2.0 * math.pi * max(softness, 1.0))) * 2.2
    two_pi_over_w = 2.0 * math.pi / width

    a_a = mat_a[sp[:, None], sp[None, :]]
    a_b = mat_b[sp[:, None], sp[None, :]]

    burn_in = steps // 2
    crossings = 0
    prev_side = px >= half_w

    # Time-average over the final 25% of steps to reduce snapshot noise
    sample_start = int(steps * 0.75)
    n_samples = 0
    acc_frac_a = 0.0
    acc_va = 0.0
    acc_vb = 0.0
    acc_sp_in_a = np.zeros(6, dtype=np.float64)
    acc_hist_a = np.zeros(6, dtype=np.float64)
    acc_hist_b = np.zeros(6, dtype=np.float64)

    for step in range(steps):
        arg = np.clip(-np.sin(px * two_pi_over_w) * k_slope, -40.0, 40.0)
        w_b = 1.0 / (1.0 + np.exp(-arg))
        w_a = 1.0 - w_b

        dx = px[None, :] - px[:, None]
        dy = py[None, :] - py[:, None]
        dx = np.where(dx > half_w, dx - width, np.where(dx < -half_w, dx + width, dx))
        dy = np.where(dy > half_h, dy - height, np.where(dy < -half_h, dy + height, dy))
        d2 = dx * dx + dy * dy
        mask = (d2 > 1e-4) & (d2 < r_max_sq)
        d = np.sqrt(np.where(mask, d2, 1.0))
        r = d / r_max

        a_val = w_a[:, None] * a_a + w_b[:, None] * a_b
        f = np.where(
            r < beta,
            r * inv_beta - 1.0,
            a_val * (1.0 - np.abs(2.0 * r - mid) * inv_1m_beta),
        )
        f = np.where(mask, f / d, 0.0)
        fx = np.sum(dx * f, axis=1)
        fy = np.sum(dy * f, axis=1)

        vx = vx * damping + fx * scale
        vy = vy * damping + fy * scale
        px = (px + vx * dt) % width
        py = (py + vy * dt) % height

        cur_side = px >= half_w
        if step >= burn_in:
            crossings += int(np.sum(cur_side != prev_side))
        prev_side = cur_side

        if step >= sample_start and step % 5 == 0:
            in_a = ~cur_side
            in_b = cur_side
            spd = np.hypot(vx, vy)
            acc_frac_a += float(np.mean(in_a))
            acc_va += float(np.mean(spd[in_a])) if np.any(in_a) else 0.0
            acc_vb += float(np.mean(spd[in_b])) if np.any(in_b) else 0.0
            for s in range(6):
                s_mask = sp == s
                cnt_a = float(np.sum(in_a & s_mask))
                cnt_b = float(np.sum(in_b & s_mask))
                acc_sp_in_a[s] += cnt_a / max(cnt_a + cnt_b, 1.0)
                acc_hist_a[s] += cnt_a
                acc_hist_b[s] += cnt_b
            n_samples += 1

    frac_a = acc_frac_a / n_samples
    v_a = acc_va / n_samples
    v_b = acc_vb / n_samples
    sp_frac_a = acc_sp_in_a / n_samples
    sp_spread = float(np.max(sp_frac_a) - np.min(sp_frac_a))
    jsd = jensen_shannon_bits(acc_hist_a, acc_hist_b)
    flux = crossings / ((steps - burn_in) * dt)

    return {
        "frac_a": frac_a,
        "osmosis": abs(2.0 * frac_a - 1.0),
        "v_a": v_a,
        "v_b": v_b,
        "sp_frac_a": sp_frac_a.tolist(),
        "sp_spread": sp_spread,
        "jsd_bits": jsd,
        "flux_per_s": flux,
    }


def evaluate_pair(label_a, mat_a, label_b, mat_b, seeds=2, **kwargs):
    runs = [simulate_biome_pair(mat_a, mat_b, seed=100 + s * 37, **kwargs) for s in range(seeds)]
    sp_mean = np.mean([r["sp_frac_a"] for r in runs], axis=0).tolist()
    return {
        "biome_a": label_a,
        "biome_b": label_b,
        "frac_a": float(np.mean([r["frac_a"] for r in runs])),
        "osmosis": float(np.mean([r["osmosis"] for r in runs])),
        "v_a": float(np.mean([r["v_a"] for r in runs])),
        "v_b": float(np.mean([r["v_b"] for r in runs])),
        "sp_frac_a": sp_mean,
        "sp_spread": float(np.mean([r["sp_spread"] for r in runs])),
        "jsd_bits": float(np.mean([r["jsd_bits"] for r in runs])),
        "flux_per_s": float(np.mean([r["flux_per_s"] for r in runs])),
    }


def print_single_report(res):
    a, b = res["biome_a"], res["biome_b"]
    print(f"\nMulti-Law Interface: {a} (Biome A)  |  {b} (Biome B)")
    print("-" * 64)
    print(f"  Active Osmosis  : {res['frac_a']*100:5.1f}% in {a} / {(1-res['frac_a'])*100:5.1f}% in {b}  (imbalance {res['osmosis']*100:.1f}%)")
    print(f"  Mean Speed      : {res['v_a']:5.1f} px/s ({a}) vs {res['v_b']:5.1f} px/s ({b})")
    print(f"  Chromatography  : species spread {res['sp_spread']*100:.1f}%  |  JSD {res['jsd_bits']:.3f} bits")
    print(f"  Boundary Flux   : {res['flux_per_s']:.1f} crossings/s")
    print("\n  Per-Species Partition (% in Biome A):")
    for idx, frac in enumerate(res["sp_frac_a"]):
        bar_len = int(round(frac * 28))
        bar = "#" * bar_len + "." * (28 - bar_len)
        print(f"    {SPECIES_NAMES[idx]:<7} [{bar}] {frac*100:5.1f}% A  / {(1-frac)*100:5.1f}% B")
    print()


def main():
    parser = argparse.ArgumentParser(description="Measure active osmosis and species chromatography across Particle Life biome boundaries.")
    parser.add_argument("--a", type=str, default=None, help="Biome A preset name or #m=... hash")
    parser.add_argument("--b", type=str, default=None, help="Biome B preset name or #m=... hash")
    parser.add_argument("--particles", type=int, default=360, help="Number of particles (default: 360)")
    parser.add_argument("--steps", type=int, default=500, help="Simulation steps per seed (default: 500)")
    parser.add_argument("--softness", type=float, default=20.0, help="Interface transition width in px (default: 20)")
    parser.add_argument("--seeds", type=int, default=2, help="Random seeds to average per pair (default: 2)")
    parser.add_argument("--json", type=str, default=None, help="Optional output path for JSON results")
    args = parser.parse_args()

    sim_kw = dict(n_particles=args.particles, steps=args.steps, softness=args.softness)

    if args.a or args.b:
        if not (args.a and args.b):
            parser.error("Provide both --a and --b for a single-pair scan.")
        la, ma = decode_matrix(args.a)
        lb, mb = decode_matrix(args.b)
        res = evaluate_pair(la, ma, lb, mb, seeds=args.seeds, **sim_kw)
        print_single_report(res)
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(res, fh, indent=2)
        return

    names = list(PRESETS.keys())
    results = []
    print(f"Scanning all {len(names)*(len(names)-1)//2} preset pairs ({args.particles} particles, {args.steps} steps, {args.seeds} seeds)...\n")
    print(f"{'Biome A':<11} {'Biome B':<11} {'% in A':>7} {'vA':>6} {'vB':>6} {'SpSpread':>9} {'JSD':>6} {'Flux/s':>7}")
    print("-" * 70)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            la, lb = names[i], names[j]
            res = evaluate_pair(
                la, np.array(PRESETS[la], dtype=np.float64),
                lb, np.array(PRESETS[lb], dtype=np.float64),
                seeds=args.seeds,
                **sim_kw,
            )
            results.append(res)
            print(
                f"{la:<11} {lb:<11} {res['frac_a']*100:6.1f}% {res['v_a']:6.1f} {res['v_b']:6.1f} "
                f"{res['sp_spread']*100:8.1f}% {res['jsd_bits']:6.3f} {res['flux_per_s']:7.1f}"
            )

    top_osm = max(results, key=lambda r: r["osmosis"])
    top_chr = max(results, key=lambda r: r["jsd_bits"])
    print("\nHighlights:")
    print(
        f"  Strongest Active Osmosis        : {top_osm['biome_a']} | {top_osm['biome_b']} "
        f"({top_osm['frac_a']*100:.1f}% vs {(1-top_osm['frac_a'])*100:.1f}%)"
    )
    print(
        f"  Strongest Species Chromatography: {top_chr['biome_a']} | {top_chr['biome_b']} "
        f"(spread {top_chr['sp_spread']*100:.1f}%, JSD {top_chr['jsd_bits']:.3f} bits)"
    )

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
