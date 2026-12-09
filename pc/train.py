"""Compare floating-point and 8-bit activity classifiers on the PC."""

import csv
import io
import math
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
)
DATA = ROOT / "data/uci-har.zip"
RESULTS = ROOT / "results"
ACTIVITIES = ("Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying")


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


def normalize(features, center, divisor):
    # C signed division truncates toward zero.
    return np.trunc((features - center) / divisor).clip(-32768, 32767).astype(np.int16)


def fit(features, labels):
    center = np.rint(features.mean(axis=0)).astype(np.int32)
    # Aim for a standard deviation near 1024 counts without clipping training values.
    scale = np.maximum(features.std(axis=0) / 1024, np.abs(features - center).max(axis=0) / 32767)
    divisor = (2 ** np.ceil(np.log2(np.maximum(scale, 1)))).astype(np.int32)
    x = normalize(features, center, divisor)
    model = LogisticRegression(max_iter=1000).fit(x / 1024, labels)
    weights = (model.coef_ / 1024).astype(np.float32)
    bias = model.intercept_.astype(np.float32)
    return center, divisor, weights, bias


def validate(features, labels, subjects):
    predictions = np.empty_like(labels)
    for train, valid in GroupKFold(n_splits=3).split(features, labels, subjects):
        center, divisor, weights, bias = fit(features[train], labels[train])
        x = normalize(features[valid], center, divisor)
        predictions[valid] = (x @ weights.T + bias).argmax(axis=1) + 1
    print(f"Training subjects, 3-fold grouped accuracy: {accuracy_score(labels, predictions):.2%}")


def quantize(weights, bias):
    # One scale keeps class scores comparable. Bias uses the same units as the dot product.
    scale = float(np.abs(weights).max()) / 127
    w8 = np.rint(weights.astype(np.float64) / scale).astype(np.int8)
    b32 = np.rint(bias.astype(np.float64) / scale)
    bound = np.abs(b32) + 32768 * np.abs(w8.astype(np.int64)).sum(axis=1)
    if np.any(bound > np.iinfo(np.int32).max):
        raise OverflowError("Quantized score may exceed int32")
    return w8, b32.astype(np.int32)


def predict(mode, x, model, labels):
    weights, bias = model
    inputs = x.astype(np.int64 if mode == "int8" else np.float32)
    predictions = (inputs @ weights.T + bias).argmax(axis=1) + 1
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")
    print(f"{mode}: {accuracy:.2%} accuracy, {macro_f1:.4f} macro F1")
    return predictions


@plt.style.context({"font.family": "STIXGeneral", "font.size": 10})
def save_results(subjects, labels, fp, q):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["subject", "activity", "float32", "int8"])
        writer.writerows(zip(subjects, labels, fp, q))
    changed = fp != q
    fixed = np.count_nonzero(changed & (q == labels))
    lost = np.count_nonzero(changed & (fp == labels))
    print(
        f"Quantization changed {changed.sum()} of {len(labels)} labels: {fixed} fixed, {lost} lost"
    )
    fig, ax = plt.subplots(figsize=(5.4, 4.25), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        labels,
        q,
        display_labels=ACTIVITIES,
        cmap="Blues",
        colorbar=False,
        values_format="d",
        xticks_rotation=35,
        ax=ax,
    )
    ax.set(
        title="Activity recognition with 8-bit weights",
        xlabel="Predicted activity",
        ylabel="Recorded activity",
    )
    fig.savefig(RESULTS / "confusion.png", dpi=300)
    plt.close(fig)


def main():
    with dataset() as archive:
        train, y, people = load_split(archive, "train")
        features = extract_features(train)
        validate(features, y, people)
        center, divisor, weights, bias = fit(features, y)
        floating = weights, bias
        integer = quantize(weights, bias)

        test, labels, subjects = load_split(archive, "test")
    if not set(people).isdisjoint(subjects):
        raise ValueError("Training and test subjects overlap")
    x = normalize(extract_features(test), center, divisor)
    fp = predict("float32", x, floating, labels)
    q = predict("int8", x, integer, labels)
    save_results(subjects, labels, fp, q)


if __name__ == "__main__":
    main()
