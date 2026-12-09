#!/usr/bin/env python3
"""Qdrant Hippocampus — Long-term vector memory for AgentDo Particle Life.

Stores discovered 6x6 Particle Life universes in Qdrant Cloud with dual named
vectors:
  - `genome`   (36-dim, Euclid): flattened 6x6 interaction matrix
  - `behavior` (6-dim, Cosine):  emergent behavioral fingerprint
                                 [clustering, activity, swirl, fano_norm, asym_norm, quality]

Zero extra Python dependencies beyond stdlib + numpy (reuses `atlas.py`).

Environment variables:
  QDRANT_URL        Qdrant REST endpoint (defaults to your configured cluster)
  QDRANT_API_KEY    Qdrant API key (required; never commit to git)
  QDRANT_COLLECTION Collection name (default: agentdo_universes)

Examples:
  python3 hippocampus.py init
  python3 hippocampus.py seed --html atlas.html
  python3 hippocampus.py explore --steps 40 --novelty 0.03
  python3 hippocampus.py query --hash "#m=gijA93gD4rAcf4EkctBskwpq9Acpej3csrhx" --space behavior
  python3 hippocampus.py convergent --limit 5
  python3 hippocampus.py stats
"""

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from atlas import (
    HASH_ALPHABET,
    classify_regime,
    encode_hash,
    mutate,
    quantize,
    simulate_metrics,
)

DEFAULT_QDRANT_URL = (
    "https://bc2fe376-ca93-4707-b205-33bdc3283b17.us-west-2-0.aws.cloud.qdrant.io:6333"
)
DEFAULT_COLLECTION = "agentdo_universes"
UUID_NAMESPACE = uuid.UUID("7f3b5c42-9a1d-4e8b-a321-00a9e7d00001")


def decode_hash(hash_str: str) -> np.ndarray:
    """Decode `#m=...` (36-char hash) back into a 6x6 float32 matrix."""
    raw = hash_str.strip()
    match = re.search(r"m=([0-9a-zA-E]{36})", raw)
    if not match:
        raise ValueError(f"Invalid Particle Life matrix hash: {hash_str!r}")
    chars = match.group(1)
    vals = []
    for ch in chars:
        idx = HASH_ALPHABET.find(ch)
        if idx < 0:
            raise ValueError(f"Invalid character {ch!r} in hash")
        vals.append(idx / 20.0 - 1.0)
    return quantize(np.array(vals, dtype=np.float32).reshape(6, 6))


def point_id_for_hash(hash_str: str) -> str:
    """Deterministic UUIDv5 from canonical matrix hash for idempotent upserts."""
    return str(uuid.uuid5(UUID_NAMESPACE, hash_str.strip()))


def behavior_vector(metrics: Dict[str, Any]) -> List[float]:
    """Build normalized 6-dim behavioral fingerprint vector."""
    clustering = float(np.clip(metrics.get("clustering", 0.0), 0.0, 1.0))
    activity = float(np.clip(metrics.get("activity", 0.0), 0.0, 1.0))
    swirl = float(np.clip(metrics.get("swirl", 0.0), 0.0, 1.0))
    fano = max(0.0, float(metrics.get("fano", 0.0)))
    fano_norm = min(1.0, math.log1p(fano) / math.log1p(25.0))
    asym = max(0.0, float(metrics.get("asymmetry", 0.0)))
    asym_norm = min(1.0, asym / 2.0)
    quality = float(np.clip(metrics.get("quality", 0.0), 0.0, 1.0))
    return [
        round(clustering, 5),
        round(activity, 5),
        round(swirl, 5),
        round(fano_norm, 5),
        round(asym_norm, 5),
        round(quality, 5),
    ]


def genome_vector(matrix: Any) -> List[float]:
    """Flatten 6x6 matrix to 36-dim float list."""
    arr = np.asarray(matrix, dtype=np.float32).reshape(36)
    return [round(float(x), 4) for x in arr]


def infer_regime_name(clustering: float, activity: float) -> str:
    """Map continuous (clustering, activity) to the 5x5 atlas regime label."""
    bx = int(np.clip((clustering - 0.08) / (0.72 - 0.08) * 5, 0, 4))
    by = int(np.clip((activity - 0.04) / (0.94 - 0.04) * 5, 0, 4))
    return classify_regime(bx, by)


class QdrantClient:
    """Minimal zero-dependency Qdrant REST client using urllib."""

    def __init__(self, url: str, api_key: str, collection: str, timeout: int = 30):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.collection = collection
        self.timeout = timeout

    def _request(
        self, method: str, path: str, body: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        endpoint = f"{self.url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["api-key"] = self.api_key

        req = urllib.request.Request(endpoint, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qdrant HTTP {exc.code} on {method} {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Qdrant at {self.url}: {exc.reason}") from exc

    def collection_exists(self) -> bool:
        try:
            self._request("GET", f"/collections/{self.collection}")
            return True
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):
                return False
            raise

    def ensure_collection(self) -> bool:
        """Create collection + payload indexes if missing. Returns True if created."""
        created = False
        if not self.collection_exists():
            self._request(
                "PUT",
                f"/collections/{self.collection}",
                {
                    "vectors": {
                        "genome": {"size": 36, "distance": "Euclid"},
                        "behavior": {"size": 6, "distance": "Cosine"},
                    }
                },
            )
            created = True

        indexes = {
            "source": "keyword",
            "name": "keyword",
            "hash": "keyword",
            "quality": "float",
            "asymmetry": "float",
            "clustering": "float",
            "activity": "float",
        }
        for field_name, field_schema in indexes.items():
            try:
                self._request(
                    "PUT",
                    f"/collections/{self.collection}/index",
                    {"field_name": field_name, "field_schema": field_schema},
                )
            except RuntimeError:
                pass
        return created

    def collection_info(self) -> Dict[str, Any]:
        return self._request("GET", f"/collections/{self.collection}").get("result", {})

    def upsert(self, points: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._request(
            "PUT",
            f"/collections/{self.collection}/points?wait=true",
            {"points": points},
        )

    def search(
        self,
        vector_name: str,
        vector: List[float],
        limit: int = 5,
        with_vector: bool = False,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        body: Dict[str, Any] = {
            "vector": {"name": vector_name, "vector": vector},
            "limit": limit,
            "with_payload": True,
            "with_vector": with_vector,
        }
        if score_threshold is not None:
            body["score_threshold"] = score_threshold
        resp = self._request("POST", f"/collections/{self.collection}/points/search", body)
        return resp.get("result", [])

    def scroll_all(self, limit: int = 100, with_vector: bool = True) -> List[Dict[str, Any]]:
        points: List[Dict[str, Any]] = []
        offset = None
        while True:
            body: Dict[str, Any] = {
                "limit": limit,
                "with_payload": True,
                "with_vector": with_vector,
            }
            if offset is not None:
                body["offset"] = offset
            resp = self._request("POST", f"/collections/{self.collection}/points/scroll", body)
            result = resp.get("result", {})
            batch = result.get("points", [])
            points.extend(batch)
            offset = result.get("next_page_offset")
            if offset is None or not batch:
                break
        return points


def build_point(
    metrics: Dict[str, Any],
    source: str,
    name: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    h = metrics["hash"]
    mat = metrics["matrix"]
    regime_name = name or infer_regime_name(metrics["clustering"], metrics["activity"])
    payload: Dict[str, Any] = {
        "name": regime_name,
        "source": source,
        "hash": h,
        "quality": metrics["quality"],
        "clustering": metrics["clustering"],
        "activity": metrics["activity"],
        "speed": metrics["speed"],
        "swirl": metrics["swirl"],
        "fano": metrics["fano"],
        "asymmetry": metrics["asymmetry"],
        "matrix": mat,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    if extra:
        payload.update(extra)
    return {
        "id": point_id_for_hash(h),
        "vector": {
            "genome": genome_vector(mat),
            "behavior": behavior_vector(metrics),
        },
        "payload": payload,
    }


def load_atlas_cells(html_path: str) -> List[Dict[str, Any]]:
    with open(html_path, "r", encoding="utf-8") as f:
        text = f.read()
    match = re.search(
        r"/\*\s*ATLAS_DATA_START\s*\*/.*?const\s+ATLAS_DATA\s*=\s*(\{.*?\});",
        text,
        flags=re.DOTALL,
    )
    if not match:
        raise RuntimeError(f"Could not locate ATLAS_DATA JSON in {html_path}")
    data = json.loads(match.group(1))
    return data.get("cells", [])


def cmd_init(client: QdrantClient, _args: argparse.Namespace) -> None:
    created = client.ensure_collection()
    info = client.collection_info()
    status = "Created" if created else "Ready"
    print(f"[{status}] Collection '{client.collection}' at {client.url}")
    print(f"  points_count : {info.get('points_count', 0)}")
    print(f"  status       : {info.get('status', 'unknown')}")


def cmd_seed(client: QdrantClient, args: argparse.Namespace) -> None:
    client.ensure_collection()
    cells = load_atlas_cells(args.html)
    points = [
        build_point(
            c,
            source="atlas_seed",
            name=c.get("name"),
            extra={"bx": c.get("bx"), "by": c.get("by")},
        )
        for c in cells
    ]
    client.upsert(points)
    print(f"Seeded {len(points)} universes from {args.html} into '{client.collection}'.")


def cmd_explore(client: QdrantClient, args: argparse.Namespace) -> None:
    client.ensure_collection()
    existing = client.scroll_all(limit=100, with_vector=False)
    parent_matrices: List[np.ndarray] = [
        np.array(p["payload"]["matrix"], dtype=np.float32)
        for p in existing
        if p.get("payload", {}).get("matrix")
    ]
    rng = np.random.default_rng(args.seed)
    added = 0

    print(
        f"Exploring {args.steps} candidates "
        f"(parents={len(parent_matrices)}, min_quality={args.min_quality}, novelty>={args.novelty})..."
    )

    for step in range(args.steps):
        if parent_matrices and rng.random() < 0.75:
            parent = parent_matrices[int(rng.integers(0, len(parent_matrices)))]
            M = mutate(parent, rng)
        else:
            M = quantize(rng.uniform(-1.0, 1.0, size=(6, 6)))

        metrics = simulate_metrics(M, seed=args.seed + step * 17)
        if metrics["quality"] < args.min_quality:
            continue

        bvec = behavior_vector(metrics)
        neighbors = client.search("behavior", bvec, limit=1)
        if neighbors:
            top_sim = float(neighbors[0].get("score", 0.0))
            novelty_dist = max(0.0, 1.0 - top_sim)
            if novelty_dist < args.novelty:
                continue
        else:
            novelty_dist = 1.0

        pt = build_point(
            metrics,
            source="hippocampus_explore",
            extra={"novelty_dist": round(novelty_dist, 4)},
        )
        client.upsert([pt])
        parent_matrices.append(M)
        added += 1
        print(
            f"  + [{added}] {pt['payload']['name']:18s} "
            f"q={metrics['quality']:.3f} v={metrics['speed']:5.1f} "
            f"α={metrics['asymmetry']:.2f} novelty={novelty_dist:.4f} {metrics['hash']}"
        )

    print(f"Done. Added {added} novel universes to '{client.collection}'.")


def cmd_query(client: QdrantClient, args: argparse.Namespace) -> None:
    M = decode_hash(args.hash)
    metrics = simulate_metrics(M, seed=args.seed)
    vec = behavior_vector(metrics) if args.space == "behavior" else genome_vector(M)
    hits = client.search(args.space, vec, limit=args.limit, with_vector=True)

    print(
        f"Query ({args.space} space) for {encode_hash(M)} "
        f"[q={metrics['quality']}, v={metrics['speed']}, α={metrics['asymmetry']}]:\n"
    )
    for idx, hit in enumerate(hits, start=1):
        p = hit.get("payload", {})
        other_dist = ""
        if args.space == "behavior" and hit.get("vector", {}).get("genome"):
            g_hit = np.array(hit["vector"]["genome"], dtype=np.float32)
            g_dist = float(np.linalg.norm(M.reshape(36) - g_hit))
            other_dist = f"  genome_L2={g_dist:.2f}"
        print(
            f"  #{idx} score={hit['score']:.4f}{other_dist}  {p.get('name', 'Unknown'):18s} "
            f"q={p.get('quality')} v={p.get('speed')} α={p.get('asymmetry')} "
            f"src={p.get('source')}  {p.get('hash')}"
        )


def cmd_convergent(client: QdrantClient, args: argparse.Namespace) -> None:
    """Find pairs with high behavioral similarity despite distant genomes."""
    pts = client.scroll_all(limit=200, with_vector=True)
    if len(pts) < 2:
        print("Need at least 2 stored universes to analyze convergent evolution.")
        return

    pairs: List[Tuple[float, float, float, Dict[str, Any], Dict[str, Any]]] = []
    for i in range(len(pts)):
        bi = np.array(pts[i]["vector"]["behavior"], dtype=np.float32)
        gi = np.array(pts[i]["vector"]["genome"], dtype=np.float32)
        bi_norm = np.linalg.norm(bi) + 1e-8
        for j in range(i + 1, len(pts)):
            bj = np.array(pts[j]["vector"]["behavior"], dtype=np.float32)
            gj = np.array(pts[j]["vector"]["genome"], dtype=np.float32)
            cos_sim = float(np.dot(bi, bj) / (bi_norm * (np.linalg.norm(bj) + 1e-8)))
            if cos_sim < args.min_sim:
                continue
            g_dist = float(np.linalg.norm(gi - gj))
            convergence_score = cos_sim * g_dist
            pairs.append((convergence_score, cos_sim, g_dist, pts[i]["payload"], pts[j]["payload"]))

    pairs.sort(key=lambda item: -item[0])
    print(f"Top {min(args.limit, len(pairs))} Convergent Evolution Pairs (similar behavior, distant genes):\n")
    for rank, (_, cos_sim, g_dist, pa, pb) in enumerate(pairs[: args.limit], start=1):
        print(f"  #{rank} behavior_cos={cos_sim:.4f}  genome_L2={g_dist:.2f}")
        print(f"     A: {pa.get('name'):18s} v={pa.get('speed')} α={pa.get('asymmetry')} {pa.get('hash')}")
        print(f"     B: {pb.get('name'):18s} v={pb.get('speed')} α={pb.get('asymmetry')} {pb.get('hash')}")


def cmd_stats(client: QdrantClient, _args: argparse.Namespace) -> None:
    info = client.collection_info()
    pts = client.scroll_all(limit=200, with_vector=False)
    by_source: Dict[str, int] = {}
    for p in pts:
        src = p.get("payload", {}).get("source", "unknown")
        by_source[src] = by_source.get(src, 0) + 1

    print(f"Collection : {client.collection}")
    print(f"Endpoint   : {client.url}")
    print(f"Status     : {info.get('status')}")
    print(f"Points     : {info.get('points_count', len(pts))}")
    if by_source:
        print("By source  : " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))

    top = sorted(pts, key=lambda x: -float(x.get("payload", {}).get("quality", 0.0)))[:5]
    if top:
        print("\nTop quality universes:")
        for p in top:
            pl = p["payload"]
            print(
                f"  - {pl.get('name'):18s} q={pl.get('quality'):.3f} "
                f"v={pl.get('speed'):5.1f} α={pl.get('asymmetry'):.2f} {pl.get('hash')}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Qdrant Hippocampus for AgentDo Particle Life.")
    parser.add_argument(
        "--url",
        default=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL),
        help="Qdrant REST endpoint URL",
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("QDRANT_COLLECTION", DEFAULT_COLLECTION),
        help="Qdrant collection name",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Create collection and payload indexes if needed")

    p_seed = sub.add_parser("seed", help="Seed Qdrant with elites embedded in atlas.html")
    p_seed.add_argument("--html", default="atlas.html", help="Path to atlas.html")

    p_exp = sub.add_parser("explore", help="Run novelty-gated evolution and upsert discoveries")
    p_exp.add_argument("--steps", type=int, default=40, help="Candidate worlds to simulate")
    p_exp.add_argument("--novelty", type=float, default=0.025, help="Min cosine distance in behavior space")
    p_exp.add_argument("--min-quality", type=float, default=0.45, help="Minimum quality score")
    p_exp.add_argument("--seed", type=int, default=int(dt.datetime.now().timestamp()) % 100000)

    p_q = sub.add_parser("query", help="Find nearest neighbors in behavior or genome space")
    p_q.add_argument("--hash", required=True, help="Particle Life #m=... hash")
    p_q.add_argument("--space", choices=["behavior", "genome"], default="behavior")
    p_q.add_argument("--limit", type=int, default=5)
    p_q.add_argument("--seed", type=int, default=42)

    p_conv = sub.add_parser("convergent", help="Find convergent evolution pairs")
    p_conv.add_argument("--limit", type=int, default=5)
    p_conv.add_argument("--min-sim", type=float, default=0.95)

    sub.add_parser("stats", help="Show collection statistics and top worlds")

    args = parser.parse_args()
    api_key = os.environ.get("QDRANT_API_KEY", "").strip()
    if not api_key:
        print("Error: QDRANT_API_KEY environment variable is required.", file=sys.stderr)
        print("  export QDRANT_API_KEY='your-qdrant-api-key'", file=sys.stderr)
        sys.exit(1)

    client = QdrantClient(url=args.url, api_key=api_key, collection=args.collection)
    dispatch = {
        "init": cmd_init,
        "seed": cmd_seed,
        "explore": cmd_explore,
        "query": cmd_query,
        "convergent": cmd_convergent,
        "stats": cmd_stats,
    }
    dispatch[args.command](client, args)


if __name__ == "__main__":
    main()
