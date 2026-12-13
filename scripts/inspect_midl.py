"""Inspect verified raw arrays without inferring conflict rules or preprocessing."""
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.download_midl import MANIFEST, ROOT, verify
import hashlib


def array_stats(array):
    stats = {"shape": list(array.shape), "dtype": str(array.dtype), "size": int(array.size)}
    if array.dtype.kind not in "biuf":
        return stats
    finite = np.isfinite(array)
    vals = array[finite]
    stats.update(finite=int(finite.sum()), nan=int(np.isnan(array).sum()),
                 posinf=int(np.isposinf(array).sum()), neginf=int(np.isneginf(array).sum()),
                 negative=int((vals < 0).sum()), zero=int((vals == 0).sum()), positive=int((vals > 0).sum()))
    if vals.size:
        stats.update(min=float(vals.min()), max=float(vals.max()), mean=float(vals.mean()),
                     quantiles={str(q): float(np.quantile(vals, q)) for q in (0, .25, .5, .75, 1)})
    return stats


def inspect(raw_dir, manifest_path=MANIFEST):
    raw_dir = Path(raw_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    arrays, report = {}, {}
    for name, expected in manifest["files"].items():
        path = raw_dir / name
        payload = path.read_bytes()
        if not verify(payload, expected):
            raise ValueError(f"Unexpected source bytes: {path}")
        array = np.load(path, allow_pickle=False)
        arrays[name] = array
        report[name] = {**array_stats(array), "sha256": hashlib.sha256(payload).hexdigest()}
    scores = arrays["scores.npy"]
    n = arrays["covs.npy"].size
    m = arrays["loads.npy"].size
    lb = arrays["loads-lb.npy"].size
    possibilities = []
    if scores.shape == (n, m): possibilities.append("paper_by_reviewer")
    if scores.shape == (m, n): possibilities.append("reviewer_by_paper")
    return {"source_commit": manifest["commit"], "arrays": report,
            "inferred_dimensions": {"n_papers_from_covs_length": n, "n_reviewers_from_loads_length": m,
                                    "loads_lb_length": lb, "shape_compatible_orientations": possibilities},
            "limitations": ["Dimensions/orientation inferred from array shapes; confirm semantics in upstream code.",
                            "Negative, zero and nonfinite counts are descriptive, not a conflict mask.",
                            "No adapter, candidate selection or benchmark executed."]}


def write_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "midl_inspection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# MIDL raw-data inspection", "", f"Source commit: `{report['source_commit']}`", "",
             "| File | Shape | Dtype | Min | Max | Negative | Zero | NaN | Inf |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in report["arrays"].items():
        inf = s.get('posinf', 0) + s.get('neginf', 0)
        lines.append(f"| {name} | {s['shape']} | {s['dtype']} | {s.get('min', 'N/A')} | {s.get('max', 'N/A')} | {s.get('negative', 'N/A')} | {s.get('zero', 'N/A')} | {s.get('nan', 'N/A')} | {inf} |")
    lines += ["", "## Inferred dimensions (not yet confirmed)", "", "```json", json.dumps(report["inferred_dimensions"], indent=2), "```", "", "## Limitations", ""]
    lines += [f"- {s}" for s in report["limitations"]]
    lines += ["", "## Before implementing M03", "", "- [ ] Confirm orientation and coverage/load semantics in upstream code.", "- [ ] Establish whether conflicts or missing pairs are encoded; do not infer from score zero alone.", "- [ ] Lock b, K and deterministic tie-breaking.", "- [ ] Record any unavailable conflict metadata honestly."]
    (output / "midl_inspection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/midl")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/datasets")
    args = parser.parse_args()
    write_report(inspect(args.raw), args.out)
    print(f"Inspection reports written to {args.out}")


if __name__ == "__main__":
    main()
