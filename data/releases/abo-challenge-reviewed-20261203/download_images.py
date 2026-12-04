"""Fetch the reviewed ABO images and verify their SHA-256 checksums."""
import csv
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def fetch(row):
    relative = Path(row["image_path"])
    if relative.is_absolute() or relative.parts[0] != "small" or ".." in relative.parts:
        raise ValueError(f"Invalid image path: {relative}")
    target = ROOT / "images" / relative
    expected = row["sha256"]
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    url = "https://amazon-berkeley-objects.s3.amazonaws.com/images/" + relative.as_posix()
    with urlopen(url, timeout=45) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Image checksum mismatch: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(target)


if __name__ == "__main__":
    with (ROOT / "image_manifest.csv").open(newline="") as handle:
        images = list(csv.DictReader(handle))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, images))
    print(f"Verified {len(images)} images.")
