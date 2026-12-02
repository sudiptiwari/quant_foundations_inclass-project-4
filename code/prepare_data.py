"""
prepare_data.py - one-off data preparation (safe to re-run, skips what already exists).

  1. unzip data/att_faces.zip  -> data/att_faces/   (entry names are checked first; nothing is executed)
  2. download Fashion-MNIST test images and MedNIST (non-face images) and check their SHA-256
  3. cache a random subset of each as data/nonface_pools.npz

Run from the project folder:   python code/prepare_data.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4lib as L

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILES = {   # name: (url, expected sha256)
    "fashion/t10k-images-idx3-ubyte.gz": (
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz",
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"),
    "mednist/MedNIST.tar.gz": (
        "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/MedNIST.tar.gz",
        "f2f4881ff8799a170b10a403495f0ce0ad7486491901cde67a647e6627e7f916"),
}
ZIP_SHA = "509d763bd2276aa054d260d7f1000e8be212738134f2f83d8ff13bc2adf1c8ec"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    zp = DATA / "att_faces.zip"
    if not zp.exists():
        sys.exit(f"Put att_faces.zip into {DATA}/ first.")
    print("att_faces.zip sha256 ok" if sha256(zp) == ZIP_SHA else "WARNING: att_faces.zip differs from the one used for the report")
    (DATA / "att_faces").mkdir(parents=True, exist_ok=True)
    L.extract_faces_zip(zp, DATA / "att_faces")
    for rel, (url, digest) in FILES.items():
        f = DATA / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, f)
        assert sha256(f) == digest, f"checksum mismatch for {rel}"
    pools = DATA / "nonface_pools.npz"
    if not pools.exists():
        fashion = L.load_fashion_pool(DATA / "fashion/t10k-images-idx3-ubyte.gz")
        med, cls = L.load_mednist_pool(DATA / "mednist/MedNIST.tar.gz", per_class=200, seed=12345)
        np.savez_compressed(pools, fashion=fashion, mednist=med, mednist_cls=cls)
    print("data ready:", pools)


if __name__ == "__main__":
    main()
