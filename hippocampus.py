#!/usr/bin/env python3
"""Vector Hippocampus for AgentDo (Particle Life) backed by Qdrant Cloud.

Stores discovered 6x6 Particle Life universes using Qdrant named vectors:
  - "genome"   (36-D, Euclid): flattened 6x6 interaction matrix in [-1, 1]
  - "behavior" ( 6-D, Euclid): normalized behavioral fingerprint
      [clustering, activity, swirl, fano/20, asymmetry/2, quality]

Zero third-party HTTP dependencies — uses Python's standard library `urllib`
to talk directly to the Qdrant REST API, plus NumPy + `atlas.py` for physics.

Environment variables:
  QDRANT_URL         Cluster endpoint (defaults to jensenlunn's Qdrant Cloud)
  QDRANT_API_KEY     API key (never commit this to the repository)
  QDRANT_COLLECTION  Collection name (default: agentdo_universes)

Usage:
  export QDRANT_API_KEY="your-api-key"
  python3 hippocampus.py init
  python3 hippocampus.py seed
  python3 hippocampus.py explore -n 40 --min-novelty 0.12
  python3 hippocampus.py search --like Snakes --space behavior -k 5
  python3 hippocampus.py stats
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from atlas import classify_regime, encode_hash, mutate, quantize, simulate_metrics
from phase_scan import PRESETS, decode_hash

DEFAULT_QDRANT_URL = (
    "https://bc2fe376-ca93-4707-b205-33bdc3283b17.us-west-2-0.aws.cloud.qdrant.io:6333"
)
DEFAULT_COLLECTION = "agentdo_universes"
GENOME_DIM = 36
BEHAVIOR_DIM = 6


def behavior_vector(metrics: dict[str, Any]) -> list[float]:
    """Build a 6-D normalized behavioral descriptor in [0, 1]^6."""
    return [
        float(np.clip(metrics.get("clustering", 0.0), 0.0, 1.0)),
        float(np.clip(metrics.get("activity", 0.0), 0.0, 1.0)),
        float(np.clip(metrics.get("swirl", 0.0), 0.0, 1.0)),
        float(np.clip(metrics.get("fano", 0.0) / 20.0, 0.0, 1.0)),
        float(np.clip(metrics.get("asymmetry", 0.0) / 2.0, 0.0, 1.0)),
        float(np.clip(metrics.get("quality", 0.0), 0.0, 1.0)),
    ]


def genome_vector(matrix: np.ndarray | list[list[float]]) -> list[float]:
    """Flatten a 6x6 interaction matrix into a 36-D float list."""
    arr = np.asarray(matrix, dtype=np.float32).reshape(GENOME_DIM)
    return [round(float(x), 4) for x in arr]


def point_id_from_hash(matrix_hash: str) -> str:
    """Deterministic UUIDv5 derived from the canonical #m=... hash."""
    clean = matrix_hash.strip()
    if not clean.startswith("#m="):
        clean = "#m=" + clean.lstrip("m=")
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"agentdo:universe:{clean}"))


def regime_label_from_metrics(metrics: dict[str, Any], grid_size: int = 5) -> str:
    bx = int(np.clip((metrics["clustering"] - 0.08) / (0.72 - 0.08) * grid_size, 0, grid_size - 1))
    by = int(np.clip((metrics["activity"] - 0.04) / (0.94 - 0.04) * grid_size, 0, grid_size - 1))
    return classify_regime(bx, by)


class QdrantREST:
    """Minimal zero-dependency Qdrant REST client."""

    def __init__(self, url: str, api_key: str, collection: str, timeout: float = 20.0):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.collection = collection
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        endpoint = f"{self.url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(endpoint, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qdrant {method} {path} failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Qdrant at {self.url}: {exc.reason}") from exc

    def collection_exists(self) -> bool:
        try:
            self._request("GET", f"/collections/{self.collection}")
            return True
        except RuntimeError as exc:
            if "(404)" in str(exc):
                return False
            raise

    def ensure_collection(self) -> bool:
        """Create the named-vector collection and payload indexes if missing."""
        created = False
        if not self.collection_exists():
            self._request(
                "PUT",
                f"/collections/{self.collection}",
                {
                    "vectors": {
                        "genome": {"size": GENOME_DIM, "distance": "Euclid"},
                        "behavior": {"size": BEHAVIOR_DIM, "distance": "Euclid"},
                    }
                },
            )
            created = True

        indexes = [
            ("source", "keyword"),
            ("regime", "keyword"),
            ("hash", "keyword"),
            ("quality", "float"),
            ("asymmetry", "float"),
        ]
        for field_name, field_schema in indexes:
            self._request(
                "PUT",
                f"/collections/{self.collection}/index?wait=true",
                {"field_name": field_name, "field_schema": field_schema},
            )
        return created

    def upsert_points(self, points: list[dict[str, Any]]) -> dict[str, Any]:
        if not points:
            return {"status": "empty"}
        return self._request(
            "PUT",
            f"/collections/{self.collection}/points?wait=true",
            {"points": points},
        )

    def query(
        self,
        vector: list[float],
        using: str = "behavior",
        limit: int = 5,
        query_filter: dict[str, Any] | None = None,
        with_vector: bool = False,
    ) -> list[dict[str, Any]]:
        body: dict[str, Any] = {
            "query": vector,
            "using": using,
            "limit": limit,
            "with_payload": True,
            "with_vector": with_vector,
        }
        if query_filter:
            body["filter"] = query_filter
        res = self._request("POST", f"/collections/{self.collection}/points/query", body)
        result = res.get("result", {})
        if isinstance(result, dict):
            return result.get("points", [])
        return result

    def scroll(
        self,
        limit: int = 100,
        query_filter: dict[str, Any] | None = None,
        with_vector: bool = True,
    ) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        offset = None
        while True:
            body: dict[str, Any] = {
                "limit": min(limit - len(points), 100),
                "with_payload": True,
                "with_vector": with_vector,
            }
            if query_filter:
                body["filter"] = query_filter
            if offset is not None:
                body["offset"] = offset
            res = self._request("POST", f"/collections/{self.collection}/points/scroll", body)
            result = res.get("result", {})
            batch = result.get("points", [])
            points.extend(batch)
            offset = result.get("next_page_offset")
            if offset is None or len(points) >= limit or not batch:
                break
        return points

    def collection_info(self) -> dict[str, Any]:
        return self._request("GET", f"/collections/{self.collection}").get("result", {})


def build_point(
    matrix: np.ndarray,
    metrics: dict[str, Any],
    name: str,
    source: str,
    notes: str = "",
) -> dict[str, Any]:
    mat_hash = metrics.get("hash") or encode_hash(matrix)
    regime = metrics.get("name") or regime_label_from_metrics(metrics)
    return {
        "id": point_id_from_hash(mat_hash),
        "vector": {
            "genome": genome_vector(matrix),
            "behavior": behavior_vector(metrics),
        },
        "payload": {
            "name": name,
            "regime": regime,
            "source": source,
            "hash": mat_hash,
            "quality": float(metrics["quality"]),
            "clustering": float(metrics["clustering"]),
            "activity": float(metrics["activity"]),
            "speed": float(metrics["speed"]),
            "swirl": float(metrics["swirl"]),
            "fano": float(metrics["fano"]),
            "asymmetry": float(metrics["asymmetry"]),
            "matrix": np.round(np.asarray(matrix, dtype=float), 2).tolist(),
            "notes": notes,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        },
    }


def load_atlas_cells(atlas_html_path: Path) -> list[dict[str, Any]]:
    if not atlas_html_path.exists():
        return []
    text = atlas_html_path.read_text(encoding="utf-8")
    m = re.search(
        r"/\*\s*ATLAS_DATA_START\s*\*/\s*const\s+ATLAS_DATA\s*=\s*(\{.*?\});\s*/\*\s*ATLAS_DATA_END\s*\*/",
        text,
        flags=re.DOTALL,
    )
    if not m:
        return []
    data = json.loads(m.group(1))
    return data.get("cells", [])


def cmd_init(client: QdrantREST, _args: argparse.Namespace) -> None:
    created = client.ensure_collection()
    status = "Created" if created else "Verified existing"
    print(f"{status} collection '{client.collection}' at {client.url}")
    print("  vectors: genome (36-D Euclid), behavior (6-D Euclid)")
    print("  indexes: source, regime, hash, quality, asymmetry")


def cmd_seed(client: QdrantREST, args: argparse.Namespace) -> None:
    client.ensure_collection()
    points: list[dict[str, Any]] = []

    print("Evaluating built-in presets...")
    for idx, (name, mat) in enumerate(PRESETS.items()):
        metrics = simulate_metrics(mat, seed=args.seed + idx)
        points.append(build_point(mat, metrics, name=name, source="preset", notes="Curated preset"))
        print(
            f"  [preset] {name:<12} q={metrics['quality']:.2f} "
            f"v={metrics['speed']:5.1f} α={metrics['asymmetry']:.2f} {metrics['hash']}"
        )

    atlas_path = Path(args.atlas_html)
    cells = load_atlas_cells(atlas_path)
    if cells:
        print(f"Importing {len(cells)} MAP-Elites cells from {atlas_path}...")
        for cell in cells:
            mat = np.asarray(cell["matrix"], dtype=np.float32)
            points.append(
                build_point(
                    mat,
                    cell,
                    name=cell["name"],
                    source="atlas",
                    notes=f"MAP-Elites niche ({cell['bx'] + 1},{cell['by'] + 1})",
                )
            )

    client.upsert_points(points)
    print(f"\nUpserted {len(points)} universes into '{client.collection}'.")


def cmd_explore(client: QdrantREST, args: argparse.Namespace) -> None:
    client.ensure_collection()
    rng = np.random.default_rng(args.seed)

    # Pull existing elites from Qdrant as mutational parents
    existing = client.scroll(limit=200, with_vector=False)
    parents = [
        np.asarray(p["payload"]["matrix"], dtype=np.float32)
        for p in existing
        if p.get("payload", {}).get("matrix")
    ]
    print(
        f"Exploring {args.samples} candidates (loaded {len(parents)} parent worlds from Qdrant, "
        f"min_quality={args.min_quality}, min_novelty={args.min_novelty})..."
    )

    accepted: list[dict[str, Any]] = []
    skipped_quality = 0
    skipped_novelty = 0

    for i in range(args.samples):
        if parents and rng.random() < 0.7:
            base = parents[int(rng.integers(0, len(parents)))]
            M = mutate(base, rng)
            origin = "explore:mutate"
        else:
            M = quantize(rng.uniform(-1.0, 1.0, size=(6, 6)))
            origin = "explore:random"

        metrics = simulate_metrics(M, seed=args.seed + i)
        if metrics["quality"] < args.min_quality:
            skipped_quality += 1
            continue

        bvec = behavior_vector(metrics)
        if not args.force:
            hits = client.query(bvec, using="behavior", limit=1)
            if hits and float(hits[0]["score"]) < args.min_novelty:
                skipped_novelty += 1
                continue

        regime = regime_label_from_metrics(metrics)
        name = f"{regime} #{metrics['hash'][3:7]}"
        pt = build_point(M, metrics, name=name, source="explore", notes=origin)
        client.upsert_points([pt])
        parents.append(M)
        accepted.append(pt)
        print(
            f"  + [{len(accepted):02d}] {name:<26} q={metrics['quality']:.2f} "
            f"v={metrics['speed']:5.1f} α={metrics['asymmetry']:.2f} {metrics['hash']}"
        )

    print(
        f"\nDone: {len(accepted)} novel worlds stored "
        f"(filtered: {skipped_quality} low-quality, {skipped_novelty} near-duplicate)."
    )


def resolve_query_matrix(spec: str) -> tuple[str, np.ndarray]:
    for name, mat in PRESETS.items():
        if name.lower() == spec.strip().lower():
            return name, mat.copy()
    return spec.strip(), decode_hash(spec)


def cmd_search(client: QdrantREST, args: argparse.Namespace) -> None:
    label, mat = resolve_query_matrix(args.like)
    metrics = simulate_metrics(mat, seed=args.seed)
    vec = genome_vector(mat) if args.space == "genome" else behavior_vector(metrics)

    must: list[dict[str, Any]] = []
    if args.source:
        must.append({"key": "source", "match": {"value": args.source}})
    if args.min_quality is not None:
        must.append({"key": "quality", "range": {"gte": args.min_quality}})
    qfilter = {"must": must} if must else None

    hits = client.query(vec, using=args.space, limit=args.top, query_filter=qfilter)
    print(f"Query: {label} ({metrics['hash']})  space={args.space}")
    print(f"  q={metrics['quality']:.2f} clu={metrics['clustering']:.2f} act={metrics['activity']:.2f} v={metrics['speed']} α={metrics['asymmetry']:.2f}\n")
    print(f"{'#':>2}  {'Dist':>6}  {'Name':<24}  {'Src':<7}  {'Qual':>5}  {'Speed':>6}  {'Alpha':>5}  Hash")
    print("-" * 104)
    for rank, hit in enumerate(hits, start=1):
        p = hit.get("payload", {})
        print(
            f"{rank:>2}  {hit['score']:6.3f}  {str(p.get('name', '?'))[:24]:<24}  "
            f"{str(p.get('source', '?')):<7}  {p.get('quality', 0):5.2f}  "
            f"{p.get('speed', 0):6.1f}  {p.get('asymmetry', 0):5.2f}  {p.get('hash', '')}"
        )


def cmd_stats(client: QdrantREST, _args: argparse.Namespace) -> None:
    info = client.collection_info()
    pts_count = info.get("points_count", 0)
    status = info.get("status", "unknown")
    print(f"Collection : {client.collection} ({status})")
    print(f"Endpoint   : {client.url}")
    print(f"Points     : {pts_count}")

    points = client.scroll(limit=500, with_vector=False)
    by_source: dict[str, int] = {}
    by_regime: dict[str, int] = {}
    for pt in points:
        p = pt.get("payload", {})
        src = p.get("source", "unknown")
        reg = p.get("regime", "unknown")
        by_source[src] = by_source.get(src, 0) + 1
        by_regime[reg] = by_regime.get(reg, 0) + 1

    if by_source:
        print("\nBy source:")
        for k, v in sorted(by_source.items(), key=lambda kv: -kv[1]):
            print(f"  {k:<12} {v}")
    if by_regime:
        print("\nTop regimes:")
        for k, v in sorted(by_regime.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  {k:<22} {v}")


def cmd_export(client: QdrantREST, args: argparse.Namespace) -> None:
    points = client.scroll(limit=args.limit, with_vector=False)
    payloads = [p["payload"] for p in points if p.get("payload")]
    payloads.sort(key=lambda item: -float(item.get("quality", 0.0)))
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payloads, indent=2), encoding="utf-8")
    print(f"Exported {len(payloads)} universes to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qdrant Vector Hippocampus for AgentDo Particle Life."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL),
        help="Qdrant REST endpoint URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("QDRANT_API_KEY", ""),
        help="Qdrant API key (defaults to QDRANT_API_KEY env var)",
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("QDRANT_COLLECTION", DEFAULT_COLLECTION),
        help="Qdrant collection name",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Create/verify the Qdrant collection and payload indexes")

    p_seed = sub.add_parser("seed", help="Seed built-in presets and atlas.html elites into Qdrant")
    p_seed.add_argument("--atlas-html", default="atlas.html", help="Path to atlas.html")
    p_seed.add_argument("--seed", type=int, default=42, help="Simulation RNG seed")

    p_exp = sub.add_parser("explore", help="Explore and store novel Particle Life worlds")
    p_exp.add_argument("-n", "--samples", type=int, default=30, help="Candidate worlds to evaluate")
    p_exp.add_argument("--min-quality", type=float, default=0.45, help="Minimum quality score")
    p_exp.add_argument(
        "--min-novelty",
        type=float,
        default=0.12,
        help="Minimum Euclidean distance in 6-D behavior space to nearest stored world",
    )
    p_exp.add_argument("--force", action="store_true", help="Bypass Novelty Gate")
    p_exp.add_argument("--seed", type=int, default=101, help="Exploration RNG seed")

    p_search = sub.add_parser("search", help="Search similar universes by behavior or genome")
    p_search.add_argument("--like", required=True, help="Preset name (e.g. Snakes) or #m=... hash")
    p_search.add_argument(
        "--space",
        choices=["behavior", "genome"],
        default="behavior",
        help="Vector space to query (behavior = convergent dynamics, genome = close rules)",
    )
    p_search.add_argument("-k", "--top", type=int, default=5, help="Number of results")
    p_search.add_argument("--source", default="", help="Optional source filter (preset/atlas/explore)")
    p_search.add_argument("--min-quality", type=float, default=None, help="Optional quality floor")
    p_search.add_argument("--seed", type=int, default=42, help="Simulation RNG seed")

    sub.add_parser("stats", help="Show collection statistics and regime distribution")

    p_export = sub.add_parser("export", help="Export stored universes to JSON")
    p_export.add_argument("--out", default="hippocampus_export.json", help="Output JSON path")
    p_export.add_argument("--limit", type=int, default=200, help="Max worlds to export")

    args = parser.parse_args()
    if not args.api_key:
        print(
            "Warning: QDRANT_API_KEY is not set. Set QDRANT_API_KEY in your environment "
            "or pass --api-key before calling Qdrant Cloud.",
            file=sys.stderr,
        )

    client = QdrantREST(args.url, args.api_key, args.collection)
    dispatch = {
        "init": cmd_init,
        "seed": cmd_seed,
        "explore": cmd_explore,
        "search": cmd_search,
        "stats": cmd_stats,
        "export": cmd_export,
    }
    dispatch[args.command](client, args)


if __name__ == "__main__":
    main()
