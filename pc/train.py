"""Prepare phone motion data for activity recognition."""

import io
import math
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
)
DATA = ROOT / "data/uci-har.zip"


def dataset():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        partial = DATA.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        with zipfile.ZipFile(partial) as archive:
            archive.getinfo("UCI HAR Dataset.zip")
        partial.replace(DATA)
    with zipfile.ZipFile(DATA) as archive:
        return zipfile.ZipFile(io.BytesIO(archive.read("UCI HAR Dataset.zip")))


def load_split(archive, split):
    def read(name, dtype):
        with archive.open(f"UCI HAR Dataset/{split}/{name}_{split}.txt") as file:
            return np.loadtxt(file, dtype=dtype)

    labels = read("y", int)
    subjects = read("subject", int)
    windows = np.empty((len(labels), 128, 6), dtype="<i2")
    clipped = 0
    # Counts per g and per rad/s. Total acceleration retains the gravity signal.
    for offset, sensor, scale in [(0, "total_acc", 8192), (3, "body_gyro", 4096)]:
        for i, axis in enumerate("xyz"):
            samples = read(f"Inertial Signals/{sensor}_{axis}", np.float64)
            counts = np.rint(samples * scale)
            clipped += np.count_nonzero((counts < -32768) | (counts > 32767))
            windows[:, :, offset + i] = counts.clip(-32768, 32767)
    print(f"{split}: {len(labels)} windows, {len(set(subjects))} people, {clipped} clipped samples")
    return windows, labels, subjects


def extract_features(windows):
    features = np.empty((len(windows), 18), dtype=np.int32)
    for axis in range(6):
        x = windows[:, :, axis].astype(np.int64)
        total = x.sum(axis=1)
        spread = [math.isqrt(n) for n in 128 * (x * x).sum(axis=1) - total * total]
        features[:, 3 * axis : 3 * axis + 3] = np.column_stack((total, spread, np.ptp(x, axis=1)))
    return features


def main():
    with dataset() as archive:
        for split in ("train", "test"):
            windows, _, _ = load_split(archive, split)
            print(f"{split} features: {extract_features(windows).shape}")


if __name__ == "__main__":
    main()
