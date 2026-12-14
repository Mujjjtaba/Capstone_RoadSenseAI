"""Install the public CLIP backbone once. RoadSense inference is offline."""
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from ml.road_scene import CHECKPOINT, SHA256, URL


def main():
    if CHECKPOINT.is_file():
        with CHECKPOINT.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == SHA256:
                print("Verified", CHECKPOINT)
                return
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with urllib.request.urlopen(URL, timeout=90) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with temporary.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Downloaded weights failed SHA-256 verification")
        os.replace(temporary, CHECKPOINT)
    finally:
        temporary.unlink(missing_ok=True)
    print("Installed", CHECKPOINT)


if __name__ == "__main__":
    main()
