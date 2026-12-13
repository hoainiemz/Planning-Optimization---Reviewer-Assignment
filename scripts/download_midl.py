"""Download the four original MIDL files from a pinned upstream commit."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/datasets/midl_source.json"


def git_blob_sha1(payload: bytes):
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def verify(payload, expected):
    return len(payload) == expected["size"] and git_blob_sha1(payload) == expected["git_blob_sha1"]


def download(out, manifest_path=MANIFEST):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, expected in manifest["files"].items():
        url = f"https://raw.githubusercontent.com/iesl/fair-matching/{manifest['commit']}/{manifest['directory']}/{name}"
        target = out / name
        if target.exists():
            payload = target.read_bytes()
            if not verify(payload, expected):
                raise ValueError(f"Existing {target} differs from source; move it before retrying")
        else:
            with urlopen(url, timeout=60) as response:
                payload = response.read(expected["size"] + 1)
            if not verify(payload, expected):
                raise ValueError(f"Source checksum/size mismatch: {name}")
            temp = target.with_suffix(target.suffix + ".part")
            temp.write_bytes(payload)
            temp.replace(target)
        records[name] = {"source_url": url, "size": len(payload),
                         "git_blob_sha1": git_blob_sha1(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        print(f"Verified {name}: {len(payload)} bytes")
    provenance = {"source_repository": manifest["repository"], "source_commit": manifest["commit"], "files": records}
    (out / "source_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/midl")
    args = parser.parse_args()
    download(args.out)


if __name__ == "__main__":
    main()
