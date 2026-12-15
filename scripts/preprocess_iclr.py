"""Create the processed ICLR instance and verify the saved representation."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import yaml

from src.core.instance import load_instance, save_instance
from src.datasets.iclr import ICLRAdapter
from src.datasets.midl import instance_sha256

ROOT = Path(__file__).resolve().parents[1]


def preprocess(raw_dir, config_path, output_root, *, manifest_path=None, force=False):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    adapter = ICLRAdapter() if manifest_path is None else ICLRAdapter(manifest_path)
    instance, metadata = adapter.preprocess(raw_dir, config)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / instance.instance_id
    if destination.exists() and not force:
        raise FileExistsError(f"{destination} exists; use --force only to regenerate this instance")
    # Lưu vào thư mục tạm, đọc lại CSR và xác nhận hash trước khi thay thế.
    with tempfile.TemporaryDirectory(dir=output_root, prefix=".iclr-") as tmp:
        staged = Path(tmp) / "instance"
        save_instance(instance, staged, metadata)
        loaded = load_instance(staged)
        if instance_sha256(loaded) != metadata["instance_content_sha256"]:
            raise RuntimeError("CSR round-trip content checksum mismatch")
        meta_path = staged / "metadata.json"
        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_meta["instance_npz_sha256"] = hashlib.sha256((staged / "instance.npz").read_bytes()).hexdigest()
        meta_path.write_text(json.dumps(saved_meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if destination.exists():
            if not destination.is_dir() or destination.is_symlink():
                raise ValueError(f"Refusing to replace non-directory/symlink: {destination}")
            # Giữ bản trước cho tới khi bản mới đã sẵn sàng.
            backup = Path(tmp) / "previous"
            destination.rename(backup)
            try:
                staged.rename(destination)
            except BaseException:
                backup.rename(destination)
                raise
        else:
            staged.rename(destination)
    return destination, saved_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/iclr2018")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/datasets/iclr.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed", help="Output parent directory")
    parser.add_argument("--force", action="store_true", help="Regenerate existing processed instance")
    args = parser.parse_args()
    path, meta = preprocess(args.raw, args.config, args.out, force=args.force)
    s = meta["statistics"]
    print(f"Saved {path}")
    print(f"N={meta['n_papers']} M={meta['n_reviewers']} b={meta['reviews_per_paper']} E={meta['n_edges']}")
    print(f"Eligible pairs before top-K: {s['eligible_pairs_before_top_k']}")
    print(f"Conflict pairs: {s['conflict_pairs']}")
    print(f"Active reviewer lower bound: {s['active_reviewer_lower_bound']}")
    print(f"Candidate count/paper: {s['candidate_count_per_paper']}")
    print(f"Isolated reviewers: {len(s['isolated_reviewer_ids'])}")
    print(f"Insufficient candidate papers: {s['insufficient_candidate_paper_ids']}")
    print(f"Feasibility status: {s['feasibility_status']}")
    print(f"Content SHA-256: {meta['instance_content_sha256']}")
    print(f"Dropped source paper IDs: {s['dropped_papers']}")
    print("No solver executed; ready for official benchmark.")


if __name__ == "__main__":
    main()
