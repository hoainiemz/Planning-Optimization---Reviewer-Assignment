"""MIDL -> canonical CSR, with pinned raw provenance and deterministic top-K."""
import hashlib
import io
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from src.core.instance import ProblemInstance
from src.datasets.base import BaseDatasetAdapter

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "configs/datasets/midl_source.json"
FILES = ("scores.npy", "covs.npy", "loads.npy", "loads-lb.npy")
POLICY = {
    "method": "top_k_affinity",
    "score_orientation": "reviewer_by_paper",
    "exclude_negative_scores": True,
    "exclude_nonfinite_scores": True,
    "allow_zero_scores": True,
    "tie_breaking": "reviewer_id_ascending",
}


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def instance_sha256(instance):
    """Stable content hash (independent of NPZ compression or ZIP metadata)."""
    h = hashlib.sha256()
    header = [1, instance.instance_id, instance.n_papers, instance.n_reviewers,
              instance.reviews_per_paper, instance.n_edges]
    h.update(json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    h.update(b"\0")
    for arr in (instance.paper_offsets, instance.reviewer_indices):
        h.update(np.asarray(arr, dtype="<i8").tobytes(order="C"))
    return h.hexdigest()


def _distribution(values):
    values = np.asarray(values)
    keys, counts = np.unique(values, return_counts=True)
    return {"min": int(values.min()), "max": int(values.max()),
            "mean": float(values.mean()),
            "histogram": {str(int(k)): int(v) for k, v in zip(keys, counts)}}


class MIDLAdapter(BaseDatasetAdapter):
    def __init__(self, manifest_path=DEFAULT_MANIFEST):
        self.manifest_path = Path(manifest_path)

    def _load_raw(self, raw_dir):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if set(manifest["files"]) != set(FILES):
            raise ValueError("Unexpected MIDL source manifest file list")
        arrays, records = {}, {}
        for name in FILES:
            expected = manifest["files"][name]
            payload = (Path(raw_dir) / name).read_bytes()
            blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            if len(payload) != expected["size"] or blob != expected["git_blob_sha1"]:
                raise ValueError(f"Raw source checksum/size mismatch: {name}")
            arrays[name] = np.load(io.BytesIO(payload), allow_pickle=False)
            records[name] = {
                "source_url": f"https://raw.githubusercontent.com/iesl/fair-matching/{manifest['commit']}/{manifest['directory']}/{name}",
                "size": len(payload), "git_blob_sha1": blob, "sha256": _sha256(payload),
            }
        return arrays, {"source_repository": manifest["repository"],
                        "source_commit": manifest["commit"], "source_files": records}

    def preprocess(self, raw_dir: Path, config: dict) -> tuple[ProblemInstance, dict]:
        if config.get("dataset") not in ("MIDL", "midl"):
            raise ValueError("MIDLAdapter expects dataset MIDL")
        b = _positive_int(config.get("reviews_per_paper"), "reviews_per_paper")
        policy = config.get("preprocessing", {})
        if not isinstance(policy, dict) or set(policy) != set(POLICY) | {"k"}:
            raise ValueError("Unexpected or missing preprocessing configuration keys")
        for key, value in POLICY.items():
            if type(policy[key]) is not type(value) or policy[key] != value:
                raise ValueError(f"Unsupported M03 policy: {key}={policy[key]!r}")
        k = _positive_int(policy["k"], "k")
        if config.get("instance_id") != f"midl_b{b}_k{k}":
            raise ValueError("instance_id must match configured b and k")

        arrays, provenance = self._load_raw(raw_dir)
        covs, loads, lower = (arrays[name] for name in ("covs.npy", "loads.npy", "loads-lb.npy"))
        for name, arr in (("covs", covs), ("loads", loads), ("loads-lb", lower)):
            if arr.ndim != 1 or not arr.size or arr.dtype.kind not in "iu" or np.any(arr < 0):
                raise ValueError(f"Invalid upstream vector: {name}")
        n, m = covs.size, loads.size
        if lower.size != m or np.any(lower > loads):
            raise ValueError("Invalid upstream load bounds")
        scores = arrays["scores.npy"]
        if scores.shape != (m, n) or scores.dtype.kind not in "iuf":
            raise ValueError(f"Expected numeric reviewer-by-paper scores ({m}, {n}), got {scores.shape}")
        # scores.T is a view; candidate order is decreasing score, then increasing ID.
        scores = scores.T
        finite = np.isfinite(scores)
        eligible = finite & (scores >= 0)
        rows = []
        for i in range(n):
            ids = np.flatnonzero(eligible[i])
            # MIDL affinities are float64; cast before negating to handle integer inputs safely.
            order = np.lexsort((ids, -scores[i, ids].astype(np.float64)))
            rows.append(ids[order[:k]])
        instance = ProblemInstance.from_candidates(config["instance_id"], m, b, rows)
        degrees = np.diff(instance.paper_offsets)
        reviewer_degrees = np.bincount(instance.reviewer_indices, minlength=m)
        insufficient = instance.insufficient_candidate_papers()
        isolated = np.flatnonzero(reviewer_degrees == 0)
        # Bound can be strengthened by the number of reviewers with at least one candidate edge.
        active = m - isolated.size
        demand = n * b
        metadata = {
            "dataset": "MIDL", **provenance,
            "preprocessing": dict(policy),
            "conflict_metadata": "unavailable; negative scores excluded by benchmark policy, not a verified COI mask",
            "upstream_constraints": {
                "coverage_values": np.unique(covs).tolist(),
                "reviewer_upper_load_values": np.unique(loads).tolist(),
                "reviewer_lower_load_values": np.unique(lower).tolist(),
                "applied_to_solver": False,
            },
            "statistics": {
                "raw_pairs": int(n * m), "excluded_negative_finite": int((finite & (scores < 0)).sum()),
                "excluded_nonfinite": int((~finite).sum()), "eligible_pairs_before_top_k": int(eligible.sum()),
                "selected_edges": instance.n_edges, "selected_density": instance.n_edges / (n * m),
                "candidate_count_per_paper": _distribution(degrees),
                "candidate_count_per_reviewer": _distribution(reviewer_degrees),
                "insufficient_candidate_paper_ids": insufficient.tolist(),
                "isolated_reviewer_ids": isolated.tolist(),
                "active_reviewers": int(active), "required_assignments": int(demand),
                "average_load_lower_bound": int((demand + m - 1) // m),
                "active_reviewer_lower_bound": int((demand + active - 1) // active) if active else None,
                "feasibility_status": "INFEASIBLE_BY_CANDIDATE_COUNT" if insufficient.size else "NOT_SOLVER_CHECKED",
            },
            "instance_content_sha256": instance_sha256(instance),
        }
        return instance, metadata
