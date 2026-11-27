"""Restore model files from repository parts and verify SHA-256."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for model in json.loads((root / "models/manifest.json").read_text()):
    destination = root / "models" / model["name"]
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as output:
        for part in model["parts"]:
            data = (root / part).read_bytes()
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != model["sha256"] or temporary.stat().st_size != model["size"]:
        temporary.unlink()
        raise RuntimeError("Model checksum mismatch: " + model["name"])
    temporary.replace(destination)
    print("Verified", destination)
