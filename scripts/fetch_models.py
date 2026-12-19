"""Download one model from models.json at its pinned revision and verify every file's sha256.

Runs at image build time only (standard library, no Hugging Face client). Usage:

    python fetch_models.py <models.json> <model-name> <dest-dir>

Files land in <dest-dir>/<model-name>/. A file whose hash differs fails the build.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024
ATTEMPTS = 4


def fetch(url: str, dest: Path, sha256: str) -> None:
    for attempt in range(1, ATTEMPTS + 1):
        digest = hashlib.sha256()
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "parakeet-runpod-worker-build"})  # noqa: S310
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310 (https only)
                while chunk := resp.read(CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as exc:
            print(f"  attempt {attempt}/{ATTEMPTS} failed for {dest.name}: {type(exc).__name__}", flush=True)
            tmp.unlink(missing_ok=True)
            if attempt == ATTEMPTS:
                raise
            time.sleep(5 * attempt)
            continue
        if digest.hexdigest() != sha256:
            tmp.unlink(missing_ok=True)
            sys.exit(f"sha256 mismatch for {dest.name}: got {digest.hexdigest()}, want {sha256}")
        tmp.rename(dest)
        return


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    manifest, name, dest_root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    models = json.loads(manifest.read_text())
    if name not in models:
        sys.exit(f"unknown model {name!r}; known: {', '.join(models)}")
    spec = models[name]
    dest = dest_root / name
    dest.mkdir(parents=True, exist_ok=True)
    for filename, sha256 in spec["files"].items():
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        print(f"{name}: {filename} @ {spec['revision'][:12]}", flush=True)
        fetch(url, dest / filename, sha256)
    print(f"{name}: {len(spec['files'])} files verified", flush=True)


if __name__ == "__main__":
    main()
