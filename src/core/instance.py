"""Canonical zero-based CSR representation; no affinity scores."""
from dataclasses import dataclass
from pathlib import Path
from numbers import Integral
import json
import numpy as np


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _int_vector(value, name):
    arr = np.asarray(value)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a 1D integer array")
    if arr.dtype.kind == "u" and arr.size and int(arr.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64")
    arr = np.array(arr, dtype=np.int64, copy=True)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True, eq=False)
class ProblemInstance:
    instance_id: str
    n_papers: int
    n_reviewers: int
    reviews_per_paper: int
    paper_offsets: np.ndarray
    reviewer_indices: np.ndarray

    def __post_init__(self):
        if not isinstance(self.instance_id, str) or not self.instance_id.strip():
            raise ValueError("instance_id must be nonempty")
        for name in ("n_papers", "n_reviewers", "reviews_per_paper"):
            object.__setattr__(self, name, _positive_int(getattr(self, name), name))
        offsets = _int_vector(self.paper_offsets, "paper_offsets")
        indices = _int_vector(self.reviewer_indices, "reviewer_indices")
        if offsets.size != self.n_papers + 1 or offsets[0] != 0 or offsets[-1] != indices.size:
            raise ValueError("invalid CSR offsets shape or endpoints")
        if np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("CSR offsets must be nondecreasing")
        if np.any(indices < 0) or np.any(indices >= self.n_reviewers):
            raise ValueError("reviewer ID out of range")
        for start, end in zip(offsets[:-1], offsets[1:]):
            row = indices[start:end]
            if np.unique(row).size != row.size:
                raise ValueError("duplicate candidate reviewer in CSR row")
        object.__setattr__(self, "paper_offsets", offsets)
        object.__setattr__(self, "reviewer_indices", indices)

    @property
    def n_edges(self):
        return int(self.reviewer_indices.size)

    def candidates(self, paper_id: int):
        if isinstance(paper_id, (bool, np.bool_)) or not isinstance(paper_id, Integral) or not 0 <= paper_id < self.n_papers:
            raise IndexError("paper ID out of range")
        start, end = self.paper_offsets[paper_id:paper_id + 2]
        return self.reviewer_indices[start:end]

    def insufficient_candidate_papers(self):
        """Structural validity != feasibility. Keep impossible instances intact."""
        return np.flatnonzero(np.diff(self.paper_offsets) < self.reviews_per_paper)

    @classmethod
    def from_candidates(cls, instance_id, n_reviewers, reviews_per_paper, candidates):
        rows = list(candidates)
        offsets, indices = [0], []
        for row in rows:
            row = list(row)
            indices.extend(row)
            offsets.append(len(indices))
        vector = np.asarray(indices) if indices else np.empty(0, dtype=np.int64)
        return cls(instance_id, len(rows), n_reviewers, reviews_per_paper,
                   np.asarray(offsets, dtype=np.int64), vector)


def save_instance(instance: ProblemInstance, directory, metadata=None):
    """Persist canonical fields. Caller supplies dataset provenance when applicable."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    canonical = dict(schema_version=1, instance_id=instance.instance_id,
                     n_papers=instance.n_papers, n_reviewers=instance.n_reviewers,
                     reviews_per_paper=instance.reviews_per_paper, n_edges=instance.n_edges)
    meta = dict(metadata or {})
    for key, value in canonical.items():
        if key in meta and meta[key] != value:
            raise ValueError(f"metadata disagrees with instance: {key}")
    meta.update(canonical)
    serialized = json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    np.savez_compressed(directory / "instance.npz", **canonical,
                        paper_offsets=instance.paper_offsets, reviewer_indices=instance.reviewer_indices)
    (directory / "metadata.json").write_text(serialized, encoding="utf-8")


def load_instance(directory):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    with np.load(directory / "instance.npz", allow_pickle=False) as data:
        keys = ("schema_version", "instance_id", "n_papers", "n_reviewers", "reviews_per_paper", "n_edges")
        fields = {key: data[key].item() for key in keys}
        if fields["schema_version"] != 1 or any(meta.get(k) != v for k, v in fields.items()):
            raise ValueError("unsupported schema or metadata/NPZ mismatch")
        instance = ProblemInstance(fields["instance_id"], fields["n_papers"], fields["n_reviewers"],
                                   fields["reviews_per_paper"], data["paper_offsets"], data["reviewer_indices"])
        if instance.n_edges != fields["n_edges"]:
            raise ValueError("edge count mismatch")
    return instance
