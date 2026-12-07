#!/usr/bin/env python3
"""Phase-Transition & Hysteresis Scanner for 6-species Particle Life.

Performs a warm-started bidirectional sweep (t: 0 -> 1 -> 0) along a path in
interaction-matrix space to detect phase transitions, critical points, and
hysteresis loops.

Two path modes:
  1. interpolate   : M(t) = (1 - t) * A + t * B   between any two presets or #m=... hashes
  2. nonreciprocal : sweeps a matrix from purely symmetric (t = 0, Newton's 3rd law)
                     to its full non-reciprocal / antisymmetric form (t = 1) at matched norm

Usage:
  python3 phase_scan.py --from Crystals --to Predators
  python3 phase_scan.py --mode nonreciprocal --from Currents
  python3 phase_scan.py --from "#m=..." --to "#m=..." --steps 25 --json scan.json
"""

import argparse
import json
import math
import numpy as np

HASH_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDE"
HASH_INDEX = {c: i for i, c in enumerate(HASH_ALPHABET)}

PRESETS = {
    "Snakes": np.array([
        [ 0.75,  0.45, -0.20,  0.00,  0.00, -0.35],
        [-0.35,  0.75,  0.45, -0.20,  0.00,  0.00],
        [ 0.00, -0.35,  0.75,  0.45, -0.20,  0.00],
        [ 0.00,  0.00, -0.35,  0.75,  0.45, -0.20],
        [-0.20,  0.00,  0.00, -0.35,  0.75,  0.45],
        [ 0.45, -0.20,  0.00,  0.00, -0.35,  0.75],
    ], dtype=np.float32),
    "Currents": np.array([
        [ 0.65,  0.85, -0.60,  0.85, -0.95,  0.85],
        [ 0.90, -1.00,  0.55,  0.95,  0.80,  0.95],
        [ 0.10, -0.85,  0.70,  0.25,  0.25, -0.15],
        [ 0.15, -0.70,  0.50, -0.85,  0.45,  0.70],
        [-0.05,  0.00, -0.40,  0.95,  0.45, -0.25],
        [-0.65, -0.55, -0.05,  0.90,  0.45, -0.55],
    ], dtype=np.float32),
    "Colonies": np.array([
        [ 0.70,  0.30,  0.60,  0.05,  0.25, -0.40],
        [ 0.45, -0.60,  0.40,  0.70, -0.75,  0.25],
        [-0.80,  0.45, -0.85,  0.85, -0.75,  0.90],
        [ 0.60,  0.20,  0.55,  0.60,  0.90, -0.50],
        [ 0.20, -0.80,  0.25, -0.65,  0.15,  0.15],
        [-0.05,  0.05,  0.55,  0.60,  0.00,  0.20],
    ], dtype=np.float32),
    "Symbiosis": np.array([
        [ 0.30,  0.80, -0.45, -0.45, -0.20,  0.10],
        [ 0.80,  0.20, -0.45, -0.45,  0.10, -0.20],
        [-0.45, -0.45,  0.30,  0.80, -0.20,  0.10],
        [-0.45, -0.45,  0.80,  0.20,  0.10, -0.20],
        [ 0.25, -0.15, -0.15,  0.25,  0.40,  0.75],
        [-0.15,  0.25,  0.25, -0.15,  0.75,  0.40],
    ], dtype=np.float32),
    "Membranes": np.array([
        [ 0.85,  0.35, -0.60, -0.40, -0.40, -0.40],
        [ 0.55,  0.10, -0.30, -0.20, -0.20, -0.20],
        [-0.50, -0.20,  0.85,  0.35, -0.40, -0.40],
        [-0.30, -0.10,  0.55,  0.10, -0.20, -0.20],
        [-0.40, -0.20, -0.40, -0.20,  0.80,  0.40],
        [-0.20, -0.10, -0.20, -0.10,  0.55,  0.10],
    ], dtype=np.float32),
    "Crystals": np.array([
        [ 0.60, -0.40,  0.20, -0.40,  0.20, -0.40],
        [-0.40,  0.60, -0.40,  0.20, -0.40,  0.20],
        [ 0.20, -0.40,  0.60, -0.40,  0.20, -0.40],
        [-0.40,  0.20, -0.40,  0.60, -0.40,  0.20],
        [ 0.20, -0.40,  0.20, -0.40,  0.60, -0.40],
        [-0.40,  0.20, -0.40,  0.20, -0.40,  0.60],
    ], dtype=np.float32),
    "Predators": np.array([
        [ 0.40,  0.90, -0.60,  0.00, -0.20,  0.30],
        [-0.75,  0.30,  0.85, -0.40,  0.00, -0.10],
        [ 0.50, -0.70,  0.35,  0.80, -0.35,  0.00],
        [ 0.00,  0.40, -0.70,  0.35,  0.85, -0.30],
        [ 0.25,  0.00,  0.45, -0.70,  0.30,  0.85],
        [-0.65,  0.20,  0.00,  0.40, -0.70,  0.35],
    ], dtype=np.float32),
}


def encode_hash(M: np.ndarray) -> str:
    flat = M.reshape(-1)
    chars = [HASH_ALPHABET[int(np.clip(np.round((float(v) + 1.0) * 20.0), 0, 40))] for v in flat]
    return "#m=" + "".join(chars)


def decode_hash(text: str) -> np.ndarray:
    s = text.strip()
    if s.startswith("#m="):
        s = s[3:]
    elif s.startswith("m="):
        s = s[2:]
    if len(s) != 36 or any(c not in HASH_INDEX for c in s):
        raise ValueError(f"Invalid matrix hash: {text!r}")
    vals = [(HASH_INDEX[c] / 20.0) - 1.0 for c in s]
    return np.array(vals, dtype=np.float32).reshape(6, 6)


def resolve_matrix(spec: str) -> tuple[str, np.ndarray]:
    for name, mat in PRESETS.items():
        if name.lower() == spec.strip().lower():
            return name, mat.copy()
    return spec.strip(), decode_hash(spec)


def matrix_at(M_a: np.ndarray, M_b: np.ndarray, t: float, mode: str) -> np.ndarray:
    t = float(np.clip(t, 0.0, 1.0))
    if mode == "interpolate":
        return np.clip((1.0 - t) * M_a + t * M_b, -1.0, 1.0).astype(np.float32)
    if mode == "nonreciprocal":
        sym = 0.5 * (M_a + M_a.T)
        anti = 0.5 * (M_a - M_a.T)
        base_norm = float(np.linalg.norm(M_a)) + 1e-6
        M = sym + t * anti
        m_norm = float(np.linalg.norm(M)) + 1e-6
        M = M * (base_norm / m_norm)
        return np.clip(M, -1.0, 1.0).astype(np.float32)
    raise ValueError(f"Unknown mode: {mode}")


def step_and_measure(
    pos: np.ndarray,
    vel: np.ndarray,
    sp: np.ndarray,
    M: np.ndarray,
    width: float = 340.0,
    r_max: float = 65.0,
    beta: float = 0.30,
    equilibrate: int = 80,
    sample_steps: int = 40,
    dt: float = 0.025,
) -> dict:
    a_mat = M[sp[:, None], sp[None, :]]
    damping = np.float32(0.5 ** (dt / 0.08))
    scale = np.float32(r_max * 11.5 * dt)
    w = np.float32(width)
    inv_w = np.float32(1.0 / width)
    rm2 = np.float32(r_max * r_max)
    inv_rm = np.float32(1.0 / r_max)
    b = np.float32(beta)
    inv_b = np.float32(1.0 / beta)
    inv_1mb = np.float32(1.0 / (1.0 - beta))
    mid = np.float32(1.0 + beta)
    dt32 = np.float32(dt)
    nbr_r2 = np.float32((0.8 * r_max) ** 2)

    speeds_acc = []
    clust_acc = []
    swirl_acc = []

    total = equilibrate + sample_steps
    for s in range(total):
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
        pos[:] = (pos + vel * dt32) % w

        if s >= equilibrate and (s - equilibrate) % 8 == 0:
            spds = np.linalg.norm(vel, axis=1)
            mean_spd = float(np.mean(spds))
            speeds_acc.append(mean_spd)

            gx = np.floor(pos[:, 0] / (width / 8.0)).astype(int) % 8
            gy = np.floor(pos[:, 1] / (width / 8.0)).astype(int) % 8
            counts = np.bincount(gy * 8 + gx, minlength=64)
            clust_acc.append(float(np.mean(counts == 0)))

            nbr = (d2 > 1e-4) & (d2 < nbr_r2)
            nbr_count = float(np.sum(nbr))
            v_norm = vel / (spds[:, None] + np.float32(1e-6))
            local_align = float(np.sum((v_norm @ v_norm.T) * nbr) / (nbr_count + 1e-6))
            global_align = float(np.linalg.norm(np.mean(v_norm, axis=0)))
            swirl_acc.append(max(0.0, local_align - 0.5 * global_align))

    mean_speed = float(np.mean(speeds_acc))
    activity = float(
        np.clip((math.log(mean_speed + 1.0) - math.log(3.0)) / (math.log(175.0) - math.log(3.0)), 0.0, 1.0)
    )
    asym = float(np.linalg.norm(M - M.T) / (np.linalg.norm(M) + 1e-6))

    return {
        "speed": round(mean_speed, 2),
        "activity": round(activity, 3),
        "clustering": round(float(np.mean(clust_acc)), 3),
        "swirl": round(float(np.mean(swirl_acc)), 3),
        "asymmetry": round(asym, 3),
        "hash": encode_hash(M),
    }


def run_scan(
    M_a: np.ndarray,
    M_b: np.ndarray,
    mode: str = "interpolate",
    n_points: int = 21,
    n_particles: int = 216,
    equilibrate: int = 80,
    seed: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    width = 340.0
    pos = rng.uniform(0.0, width, size=(n_particles, 2)).astype(np.float32)
    vel = np.zeros((n_particles, 2), dtype=np.float32)
    sp = (np.arange(n_particles) % 6).astype(np.int32)

    step_and_measure(pos, vel, sp, matrix_at(M_a, M_b, 0.0, mode), width=width, equilibrate=120, sample_steps=16)

    ts = np.linspace(0.0, 1.0, n_points)
    forward = []
    for t in ts:
        M = matrix_at(M_a, M_b, float(t), mode)
        m = step_and_measure(pos, vel, sp, M, width=width, equilibrate=equilibrate, sample_steps=40)
        m["t"] = round(float(t), 4)
        forward.append(m)

    backward = []
    for t in ts[::-1]:
        M = matrix_at(M_a, M_b, float(t), mode)
        m = step_and_measure(pos, vel, sp, M, width=width, equilibrate=equilibrate, sample_steps=40)
        m["t"] = round(float(t), 4)
        backward.append(m)
    backward.reverse()

    dt_step = 1.0 / max(1, n_points - 1)
    hyst_act = float(np.mean([abs(f["activity"] - b["activity"]) for f, b in zip(forward, backward)]))
    hyst_clu = float(np.mean([abs(f["clustering"] - b["clustering"]) for f, b in zip(forward, backward)]))

    best_idx = 0
    best_susc = -1.0
    for i in range(1, n_points):
        da = abs(forward[i]["activity"] - forward[i - 1]["activity"]) / dt_step
        dc = abs(forward[i]["clustering"] - forward[i - 1]["clustering"]) / dt_step
        ds = abs(forward[i]["swirl"] - forward[i - 1]["swirl"]) / dt_step
        susc = da + dc + ds
        if susc > best_susc:
            best_susc = susc
            best_idx = i

    crit_t = round(0.5 * (forward[best_idx]["t"] + forward[best_idx - 1]["t"]), 3)
    crit_M = matrix_at(M_a, M_b, crit_t, mode)

    return {
        "mode": mode,
        "points": n_points,
        "hysteresis_activity": round(hyst_act, 4),
        "hysteresis_clustering": round(hyst_clu, 4),
        "critical_t": crit_t,
        "critical_susceptibility": round(best_susc, 3),
        "critical_hash": encode_hash(crit_M),
        "forward": forward,
        "backward": backward,
    }


def render_ascii(res: dict, label: str):
    print(f"\nPhase Scan: {label}")
    print(
        f"Critical point: t_c = {res['critical_t']:.3f}  "
        f"(susceptibility = {res['critical_susceptibility']:.2f})  "
        f"hash = {res['critical_hash']}"
    )
    print(
        f"Hysteresis area: activity = {res['hysteresis_activity']:.3f}, "
        f"clustering = {res['hysteresis_clustering']:.3f}\n"
    )
    print(f"{'t':>5}  {'α':>5}  {'Act →/←':>11}  {'Clu →/←':>11}  {'Swl':>5}  Activity Trace (→ forward, ← back, ● overlap)")
    print("-" * 88)
    bar_w = 34
    for f, b in zip(res["forward"], res["backward"]):
        row = [" "] * bar_w
        pf = int(round(f["activity"] * (bar_w - 1)))
        pb = int(round(b["activity"] * (bar_w - 1)))
        if pf == pb:
            row[pf] = "●"
        else:
            lo, hi = min(pf, pb), max(pf, pb)
            for k in range(lo + 1, hi):
                row[k] = "·"
            row[pf] = "→"
            row[pb] = "←"
        print(
            f"{f['t']:5.2f}  {f['asymmetry']:5.2f}  "
            f"{f['activity']:5.2f}/{b['activity']:5.2f}  "
            f"{f['clustering']:5.2f}/{b['clustering']:5.2f}  "
            f"{f['swirl']:5.2f}  |{''.join(row)}|"
        )


def main():
    p = argparse.ArgumentParser(description="Bidirectional phase-transition & hysteresis scanner for Particle Life.")
    p.add_argument("--mode", choices=["interpolate", "nonreciprocal"], default="interpolate")
    p.add_argument("--from", dest="src", default="Crystals", help="Start preset name or #m=... hash")
    p.add_argument("--to", dest="dst", default="Predators", help="End preset name or #m=... hash (interpolate mode)")
    p.add_argument("--steps", type=int, default=21, help="Number of parameter points along [0, 1]")
    p.add_argument("--equilibrate", type=int, default=80, help="Relaxation steps per parameter point")
    p.add_argument("--seed", type=int, default=7, help="RNG seed")
    p.add_argument("--json", dest="json_out", default=None, help="Optional JSON output file")
    args = p.parse_args()

    name_a, M_a = resolve_matrix(args.src)
    name_b, M_b = resolve_matrix(args.dst) if args.mode == "interpolate" else (name_a, M_a)

    res = run_scan(M_a, M_b, mode=args.mode, n_points=args.steps, equilibrate=args.equilibrate, seed=args.seed)
    label = f"{name_a} ↔ {name_b}" if args.mode == "interpolate" else f"{name_a} (Symmetry → Non-Reciprocal)"
    render_ascii(res, label)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
