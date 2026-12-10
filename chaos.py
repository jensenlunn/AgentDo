#!/usr/bin/env python3
"""Lyapunov Exponent & Predictability Scanner for 6-species Particle Life.

Estimates the maximal finite-time Lyapunov exponent (FTLE, λ_max) using the
Benettin twin-trajectory renormalization method: two identical particle systems
are evolved in lockstep after a tiny initial phase-space perturbation δ₀, and
their toroidal separation is periodically rescaled back to δ₀.

  λ_max < 0   : Contracting / stable (crystals, locked droplets)
  λ_max ≈ 0   : Marginal / edge of chaos (coherent gliders, limit cycles)
  λ_max > 0   : Chaotic (exponential divergence; predictability horizon τ = 1/λ)

Usage:
  python3 chaos.py                       # Measure λ_max for all 7 built-in presets
  python3 chaos.py --matrix "#m=..."     # Measure λ_max for a specific #m=... hash
  python3 chaos.py --atlas atlas.html    # Correlate λ_max vs asymmetry α across the 5x5 atlas
"""

import argparse
import json
import math
import re
import numpy as np

HASH_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDE"
HASH_INDEX = {c: i for i, c in enumerate(HASH_ALPHABET)}

PRESETS = {
    "Crystals": np.array([
        [ 0.60, -0.40,  0.20, -0.40,  0.20, -0.40],
        [-0.40,  0.60, -0.40,  0.20, -0.40,  0.20],
        [ 0.20, -0.40,  0.60, -0.40,  0.20, -0.40],
        [-0.40,  0.20, -0.40,  0.60, -0.40,  0.20],
        [ 0.20, -0.40,  0.20, -0.40,  0.60, -0.40],
        [-0.40,  0.20, -0.40,  0.20, -0.40,  0.60],
    ], dtype=np.float64),
    "Membranes": np.array([
        [ 0.85,  0.35, -0.60, -0.40, -0.40, -0.40],
        [ 0.55,  0.10, -0.30, -0.20, -0.20, -0.20],
        [-0.50, -0.20,  0.85,  0.35, -0.40, -0.40],
        [-0.30, -0.10,  0.55,  0.10, -0.20, -0.20],
        [-0.40, -0.20, -0.40, -0.20,  0.80,  0.40],
        [-0.20, -0.10, -0.20, -0.10,  0.55,  0.10],
    ], dtype=np.float64),
    "Symbiosis": np.array([
        [ 0.30,  0.80, -0.45, -0.45, -0.20,  0.10],
        [ 0.80,  0.20, -0.45, -0.45,  0.10, -0.20],
        [-0.45, -0.45,  0.30,  0.80, -0.20,  0.10],
        [-0.45, -0.45,  0.80,  0.20,  0.10, -0.20],
        [ 0.25, -0.15, -0.15,  0.25,  0.40,  0.75],
        [-0.15,  0.25,  0.25, -0.15,  0.75,  0.40],
    ], dtype=np.float64),
    "Snakes": np.array([
        [ 0.75,  0.45, -0.20,  0.00,  0.00, -0.35],
        [-0.35,  0.75,  0.45, -0.20,  0.00,  0.00],
        [ 0.00, -0.35,  0.75,  0.45, -0.20,  0.00],
        [ 0.00,  0.00, -0.35,  0.75,  0.45, -0.20],
        [-0.20,  0.00,  0.00, -0.35,  0.75,  0.45],
        [ 0.45, -0.20,  0.00,  0.00, -0.35,  0.75],
    ], dtype=np.float64),
    "Colonies": np.array([
        [ 0.70,  0.30,  0.60,  0.05,  0.25, -0.40],
        [ 0.45, -0.60,  0.40,  0.70, -0.75,  0.25],
        [-0.80,  0.45, -0.85,  0.85, -0.75,  0.90],
        [ 0.60,  0.20,  0.55,  0.60,  0.90, -0.50],
        [ 0.20, -0.80,  0.25, -0.65,  0.15,  0.15],
        [-0.05,  0.05,  0.55,  0.60,  0.00,  0.20],
    ], dtype=np.float64),
    "Currents": np.array([
        [ 0.65,  0.85, -0.60,  0.85, -0.95,  0.85],
        [ 0.90, -1.00,  0.55,  0.95,  0.80,  0.95],
        [ 0.10, -0.85,  0.70,  0.25,  0.25, -0.15],
        [ 0.15, -0.70,  0.50, -0.85,  0.45,  0.70],
        [-0.05,  0.00, -0.40,  0.95,  0.45, -0.25],
        [-0.65, -0.55, -0.05,  0.90,  0.45, -0.55],
    ], dtype=np.float64),
    "Predators": np.array([
        [ 0.40,  0.90, -0.60,  0.00, -0.20,  0.30],
        [-0.75,  0.30,  0.85, -0.40,  0.00, -0.10],
        [ 0.50, -0.70,  0.35,  0.80, -0.35,  0.00],
        [ 0.00,  0.40, -0.70,  0.35,  0.85, -0.30],
        [ 0.25,  0.00,  0.45, -0.70,  0.30,  0.85],
        [-0.65,  0.20,  0.00,  0.40, -0.70,  0.35],
    ], dtype=np.float64),
}


def decode_hash(text: str) -> np.ndarray:
    s = text.strip()
    if s.startswith("#m="):
        s = s[3:]
    elif s.startswith("m="):
        s = s[2:]
    if len(s) != 36 or any(c not in HASH_INDEX for c in s):
        raise ValueError(f"Invalid matrix hash: {text!r}")
    return np.array([(HASH_INDEX[c] / 20.0) - 1.0 for c in s], dtype=np.float64).reshape(6, 6)


def _step_system(pos, vel, a_mat, width, r_max, beta, dt, damping, scale):
    inv_w = 1.0 / width
    rm2 = r_max * r_max
    inv_rm = 1.0 / r_max
    inv_b = 1.0 / beta
    inv_1mb = 1.0 / (1.0 - beta)
    mid = 1.0 + beta

    dx = pos[None, :, 0] - pos[:, None, 0]
    dy = pos[None, :, 1] - pos[:, None, 1]
    dx -= width * np.round(dx * inv_w)
    dy -= width * np.round(dy * inv_w)
    d2 = dx * dx + dy * dy
    mask = (d2 > 1e-8) & (d2 < rm2)
    d = np.sqrt(np.where(mask, d2, 1.0))
    r = d * inv_rm
    f = np.where(
        r < beta,
        r * inv_b - 1.0,
        a_mat * (1.0 - np.abs(2.0 * r - mid) * inv_1mb),
    )
    f = np.where(mask, f / d, 0.0)
    vel[:, 0] = vel[:, 0] * damping + np.sum(dx * f, axis=1) * scale
    vel[:, 1] = vel[:, 1] * damping + np.sum(dy * f, axis=1) * scale
    pos[:] = (pos + vel * dt) % width


def estimate_lyapunov(
    M: np.ndarray,
    seed: int = 13,
    n_particles: int = 180,
    width: float = 340.0,
    r_max: float = 65.0,
    beta: float = 0.30,
    dt: float = 0.025,
    warmup: int = 100,
    renorm_every: int = 8,
    n_renorms: int = 24,
    delta0: float = 1e-3,
) -> dict:
    """Estimate maximal Lyapunov exponent λ_max (in 1/sim-second) via Benettin's method."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, width, size=(n_particles, 2)).astype(np.float64)
    vel = np.zeros((n_particles, 2), dtype=np.float64)
    sp = (np.arange(n_particles) % 6).astype(np.int32)
    M64 = np.asarray(M, dtype=np.float64)
    a_mat = M64[sp[:, None], sp[None, :]]

    damping = 0.5 ** (dt / 0.08)
    scale = r_max * 11.5 * dt

    for _ in range(warmup):
        _step_system(pos, vel, a_mat, width, r_max, beta, dt, damping, scale)

    d_pos = rng.normal(0.0, 1.0, size=pos.shape)
    d_vel = rng.normal(0.0, 1.0, size=vel.shape)
    norm0 = math.sqrt(float(np.sum(d_pos * d_pos) + np.sum(d_vel * d_vel))) + 1e-12
    pos2 = (pos + (d_pos / norm0) * delta0) % width
    vel2 = vel + (d_vel / norm0) * delta0

    log_growth = []
    speeds = []
    inv_w = 1.0 / width

    for _ in range(n_renorms):
        for _ in range(renorm_every):
            _step_system(pos, vel, a_mat, width, r_max, beta, dt, damping, scale)
            _step_system(pos2, vel2, a_mat, width, r_max, beta, dt, damping, scale)

        speeds.append(float(np.mean(np.linalg.norm(vel, axis=1))))

        dp = pos2 - pos
        dp -= width * np.round(dp * inv_w)
        dv = vel2 - vel
        dist = math.sqrt(float(np.sum(dp * dp) + np.sum(dv * dv)))

        if dist < 1e-15:
            log_growth.append(math.log(1e-15 / delta0))
            d_pos = rng.normal(0.0, 1.0, size=pos.shape)
            d_vel = rng.normal(0.0, 1.0, size=vel.shape)
            nrm = math.sqrt(float(np.sum(d_pos * d_pos) + np.sum(d_vel * d_vel)))
            pos2 = (pos + (d_pos / nrm) * delta0) % width
            vel2 = vel + (d_vel / nrm) * delta0
        else:
            log_growth.append(math.log(dist / delta0))
            ratio = delta0 / dist
            pos2 = (pos + dp * ratio) % width
            vel2 = vel + dv * ratio

    usable = log_growth[4:]
    window_t = renorm_every * dt
    lam = float(np.mean(usable) / window_t)
    lam_se = float(np.std(usable) / (math.sqrt(len(usable)) * window_t))
    asym = float(np.linalg.norm(M64 - M64.T) / (np.linalg.norm(M64) + 1e-9))
    mean_spd = float(np.mean(speeds))

    if lam < -0.15:
        regime = "Contracting"
    elif lam < 0.35:
        regime = "Edge of Chaos"
    else:
        regime = "Chaotic"

    tau = round(1.0 / lam, 2) if lam > 0.05 else None
    return {
        "lambda": round(lam, 3),
        "se": round(lam_se, 3),
        "tau": tau,
        "asymmetry": round(asym, 3),
        "speed": round(mean_spd, 1),
        "regime": regime,
    }


def scan_atlas(atlas_html_path: str, seed: int = 13):
    with open(atlas_html_path, "r", encoding="utf-8") as fh:
        html = fh.read()
    m = re.search(r"const\s+ATLAS_DATA\s*=\s*(\{.*?\});", html, re.S)
    if not m:
        raise ValueError(f"Could not find ATLAS_DATA in {atlas_html_path}")
    data = json.loads(m.group(1))
    elites = data.get("cells") or data.get("elites", [])

    rows = []
    for e in elites:
        res = estimate_lyapunov(np.array(e["matrix"], dtype=np.float64), seed=seed)
        rows.append((e.get("name") or e.get("label", "—"), e.get("clustering", 0), e.get("activity", 0), res))

    lams = np.array([r[3]["lambda"] for r in rows])
    asyms = np.array([r[3]["asymmetry"] for r in rows])
    acts = np.array([r[2] for r in rows])
    corr_asym = float(np.corrcoef(asyms, lams)[0, 1]) if len(rows) > 2 else 0.0
    corr_act = float(np.corrcoef(acts, lams)[0, 1]) if len(rows) > 2 else 0.0

    print(f"\nAtlas Lyapunov Scan ({len(rows)} MAP-Elites regimes)")
    print(f"Pearson r(asymmetry α, λ_max) = {corr_asym:+.3f}   |   r(activity, λ_max) = {corr_act:+.3f}\n")
    print(f"{'Label':<18} {'α':>5} {'Act':>5} {'λ_max':>8} {'τ (s)':>7}  Regime")
    print("-" * 64)
    for label, clu, act, r in sorted(rows, key=lambda x: x[3]["lambda"]):
        tau_s = f"{r['tau']:.2f}" if r["tau"] is not None else "  ∞"
        print(f"{label:<18} {r['asymmetry']:5.2f} {act:5.2f} {r['lambda']:+8.3f} {tau_s:>7}  {r['regime']}")


def main():
    p = argparse.ArgumentParser(description="Finite-time Lyapunov exponent scanner for Particle Life.")
    p.add_argument("--matrix", default=None, help="Measure a specific #m=... hash")
    p.add_argument("--atlas", default=None, help="Path to atlas.html to scan all 25 MAP-Elites worlds")
    p.add_argument("--seed", type=int, default=13, help="RNG seed")
    args = p.parse_args()

    if args.matrix:
        M = decode_hash(args.matrix)
        r = estimate_lyapunov(M, seed=args.seed)
        print(json.dumps(r, indent=2))
        return

    if args.atlas:
        scan_atlas(args.atlas, seed=args.seed)
        return

    print(f"\n{'Preset':<14} {'α':>5} {'Speed':>7} {'λ_max (±SE)':>16} {'τ (s)':>7}  Regime")
    print("-" * 68)
    for name, M in PRESETS.items():
        r = estimate_lyapunov(M, seed=args.seed)
        tau_s = f"{r['tau']:.2f}" if r["tau"] is not None else "  ∞"
        print(
            f"{name:<14} {r['asymmetry']:5.2f} {r['speed']:7.1f} "
            f"{r['lambda']:+8.3f} ± {r['se']:5.3f} {tau_s:>7}  {r['regime']}"
        )


if __name__ == "__main__":
    main()
