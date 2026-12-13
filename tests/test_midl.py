import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.core.instance import load_instance
from src.datasets.midl import MIDLAdapter, instance_sha256
from scripts.preprocess_midl import preprocess

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_data(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # Rows are reviewers, columns are papers. Includes ties, zero, negative,
    # nonfinite and a paper with fewer than b eligible candidates.
    arrays = {
        "scores.npy": np.array([[.9, -1, np.nan], [.9, 0, -1], [.5, .2, np.inf], [0, .2, 0], [-1, .1, -np.inf]]),
        "covs.npy": np.array([3, 3, 3]),
        "loads.npy": np.array([4]*5),
        "loads-lb.npy": np.array([2]*5),
    }
    files = {}
    for name, arr in arrays.items():
        path = raw / name
        np.save(path, arr)
        payload = path.read_bytes()
        files[name] = {"size": len(payload), "git_blob_sha1": hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()}
    manifest = tmp_path / "source.json"
    manifest.write_text(json.dumps({"repository": "https://github.com/iesl/fair-matching", "directory": "data/midl", "commit": "synthetic-test", "files": files}))
    cfg = yaml.safe_load((ROOT / "configs/datasets/midl.yaml").read_text())
    cfg["reviews_per_paper"] = 2
    cfg["instance_id"] = "midl_b2_k2"
    cfg["preprocessing"]["k"] = 2
    return raw, manifest, cfg


def test_rank_filter_and_csr(fixture_data):
    raw, manifest, cfg = fixture_data
    instance, meta = MIDLAdapter(manifest).preprocess(raw, cfg)
    assert (instance.n_papers, instance.n_reviewers, instance.reviews_per_paper) == (3, 5, 2)
    np.testing.assert_array_equal(instance.paper_offsets, [0, 2, 4, 5])
    np.testing.assert_array_equal(instance.reviewer_indices, [0, 1, 2, 3, 3])
    stats = meta["statistics"]
    assert stats["eligible_pairs_before_top_k"] == 9
    assert stats["excluded_negative_finite"] == 3
    assert stats["excluded_nonfinite"] == 3
    assert stats["insufficient_candidate_paper_ids"] == [2]
    assert stats["isolated_reviewer_ids"] == [4]
    assert stats["feasibility_status"] == "INFEASIBLE_BY_CANDIDATE_COUNT"
    assert not meta["upstream_constraints"]["applied_to_solver"]
    assert meta["instance_content_sha256"] == instance_sha256(instance)


def test_large_k_keeps_zero_and_no_padding(fixture_data):
    raw, manifest, cfg = fixture_data
    cfg["preprocessing"]["k"] = 20
    cfg["instance_id"] = "midl_b2_k20"
    instance, meta = MIDLAdapter(manifest).preprocess(raw, cfg)
    assert instance.candidates(0).tolist() == [0, 1, 2, 3]
    assert instance.candidates(1).tolist() == [2, 3, 4, 1]
    assert instance.candidates(2).tolist() == [3]
    assert instance.n_edges == 9


def test_repeatable(fixture_data):
    raw, manifest, cfg = fixture_data
    adapter = MIDLAdapter(manifest)
    first, meta1 = adapter.preprocess(raw, cfg)
    second, meta2 = adapter.preprocess(raw, cfg)
    assert meta1 == meta2
    assert instance_sha256(first) == instance_sha256(second)


def test_reject_tampered_source(fixture_data):
    raw, manifest, cfg = fixture_data
    with (raw / "scores.npy").open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="checksum/size"):
        MIDLAdapter(manifest).preprocess(raw, cfg)


@pytest.mark.parametrize("key,value", [("allow_zero_scores", False), ("score_orientation", "paper_by_reviewer"), ("k", 0), ("k", True)])
def test_reject_unsupported_config(fixture_data, key, value):
    raw, manifest, cfg = fixture_data
    cfg["preprocessing"][key] = value
    with pytest.raises(ValueError):
        MIDLAdapter(manifest).preprocess(raw, cfg)


def test_saved_instance_roundtrip(fixture_data, tmp_path):
    raw, manifest, cfg = fixture_data
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    path, meta = preprocess(raw, config, tmp_path / "processed", manifest_path=manifest)
    instance = load_instance(path)
    assert meta["n_edges"] == instance.n_edges == 5
    assert meta["instance_content_sha256"] == instance_sha256(instance)
    assert meta["instance_npz_sha256"] == hashlib.sha256((path / "instance.npz").read_bytes()).hexdigest()
    assert json.loads((path / "metadata.json").read_text()) == meta
    with pytest.raises(FileExistsError):
        preprocess(raw, config, tmp_path / "processed", manifest_path=manifest)
    _, regenerated = preprocess(raw, config, tmp_path / "processed", manifest_path=manifest, force=True)
    assert regenerated["instance_content_sha256"] == meta["instance_content_sha256"]
