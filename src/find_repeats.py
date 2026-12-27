"""Step 3 helper: find the same photo filed under different CelebA-Spoof person IDs.

Run from the project root:  .venv/Scripts/python src/find_repeats.py

Compares every pair of crops with a 256-bit difference hash, then confirms a match by the
correlation of small grey thumbnails. Writes results/repeated_photos.csv, used by make_splits.py.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "data" / "crops" / "celeba_spoof"
CACHE = ROOT / "data" / "celeba_thumbnails.npy"
MAX_BITS = 24           # of 256 hash bits that may differ
MIN_CORRELATION = 0.95  # of the 32x32 grey thumbnails
MIN_CONTRAST = 8        # near-black crops carry too little detail to compare


def thumbnail(name):
    grey = cv2.imread(str(CROPS / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA)


def main():
    rows = pd.read_csv(ROOT / "results" / "celeba_spoof.csv")
    if CACHE.exists() and len(np.load(CACHE, mmap_mode="r")) == len(rows):
        thumbs = np.load(CACHE)
    else:
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(8) as pool:
            thumbs = np.stack(list(pool.map(thumbnail, rows.presentation_id)))
        np.save(CACHE, thumbs)

    bits = []
    for t in thumbs:
        small = cv2.resize(t, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits.append((small[:, 1:] > small[:, :-1]).ravel())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    signs = torch.tensor(np.array(bits) * 2.0 - 1, dtype=torch.float32, device=device)
    flat = thumbs.reshape(len(thumbs), -1).astype(np.float32)
    contrast = flat.std(1)
    flat = (flat - flat.mean(1, keepdims=True)) / np.maximum(flat.std(1, keepdims=True), 1e-3)
    person = rows.subject_id.astype("category").cat.codes.to_numpy()

    found = []
    for start in range(0, len(signs), 2000):
        # Agreement of +/-1 vectors is 256 - 2 * (number of differing bits).
        near = (signs[start:start + 2000] @ signs.T) >= 256 - 2 * MAX_BITS
        a, b = (i.cpu().numpy() for i in near.nonzero(as_tuple=True))
        a = a + start
        keep = (a < b) & (person[a] != person[b]) & (np.minimum(contrast[a], contrast[b]) > MIN_CONTRAST)
        a, b = a[keep], b[keep]
        corr = (flat[a] * flat[b]).mean(1)
        ok = corr >= MIN_CORRELATION
        found.append(pd.DataFrame({"a": a[ok], "b": b[ok], "correlation": corr[ok].round(4)}))
    found = pd.concat(found)
    pairs = pd.DataFrame({
        "image_a": rows.presentation_id.to_numpy()[found.a], "person_a": rows.subject_id.to_numpy()[found.a],
        "image_b": rows.presentation_id.to_numpy()[found.b], "person_b": rows.subject_id.to_numpy()[found.b],
        "correlation": found.correlation.to_numpy()})
    pairs.to_csv(ROOT / "results" / "repeated_photos.csv", index=False)
    print(f"{len(pairs)} repeated-photo pairs between different IDs, "
          f"{len(set(pairs.person_a) | set(pairs.person_b))} IDs involved")


if __name__ == "__main__":
    main()
