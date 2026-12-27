"""Step 4: pack all crops of a split into one array file, so training does not open 80,000 files.

Run from the project root:  .venv/Scripts/python src/pack_data.py

Writes data/packed/<split>.npy (N x 112 x 112 x 3, RGB, uint8) and <split>.csv with one row per crop.
Rows are stored in a fixed random order.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACKED = ROOT / "data" / "packed"
SPLITS = ["train", "val", "test", "cross_test"]
SEED = 425


def crop_list():
    """One row per crop with its path and the split and labels of its presentation."""
    splits = pd.read_csv(ROOT / "results" / "splits.csv")
    frames = pd.read_csv(ROOT / "results" / "crops.csv")[["presentation_id", "path"]]
    images = splits.loc[splits.dataset == "celeba_spoof", ["presentation_id"]].copy()
    images["path"] = "data/crops/celeba_spoof/" + images.presentation_id + ".png"
    return pd.concat([images, frames]).merge(splits, on="presentation_id", validate="many_to_one")


def read(path):
    image = cv2.imread(str(ROOT / path), cv2.IMREAD_COLOR)
    assert image is not None and image.shape == (112, 112, 3), path
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def pack(split, crops):
    rows = crops[crops.split == split].sort_values("path").sample(frac=1, random_state=SEED)
    array = np.lib.format.open_memmap(PACKED / f"{split}.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(rows), 112, 112, 3))
    with ThreadPoolExecutor(8) as pool:
        for i, image in enumerate(pool.map(read, rows.path)):
            array[i] = image
    array.flush()
    rows.to_csv(PACKED / f"{split}.csv", index=False)
    print(f"{split}: {len(rows)} crops of {rows.presentation_id.nunique()} presentations", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    PACKED.mkdir(parents=True, exist_ok=True)
    table = crop_list()
    for name in sys.argv[1:] or SPLITS:
        pack(name, table)
