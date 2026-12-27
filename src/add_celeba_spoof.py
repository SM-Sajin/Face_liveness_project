"""Steps 1 and 2 for CelebA-Spoof: sample images, crop the faces and list them.

Run from the project root:  .venv/Scripts/python src/add_celeba_spoof.py

Reads the 74 zip parts in CelebA_spoof/ directly, so nothing has to be unzipped. Each image is
one presentation. The spoof type comes from the label file, not the folder name: 2,022 photos of
screens are stored under live/ folders. Face boxes are the ones supplied with the corpus.
"""
import csv
import io
import json
import random
import struct
import zlib
import zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTS = sorted((ROOT / "CelebA_spoof").glob("CelebA_Spoof.zip.*"))
OUT = ROOT / "results" / "celeba_spoof.csv"
CROP_DIR = ROOT / "data" / "crops" / "celeba_spoof"
YUNET = ROOT / "data" / "models" / "face_detection_yunet_2023mar.onnx"  # fetched by crop_faces.py
SIZE, SEED, WORKERS = 112, 425, 8
# Images kept per person and spoof type (many images of one person are near-duplicates).
CAP = {("train", 1): 4, ("train", 0): 6, ("test", 1): 10, ("test", 0): 10}
# Face position in a CASIA training crop as x, y, w, h fractions (measured by crop_faces.py).
CASIA_FRAMING = np.array([0.121, 0.037, 0.803, 0.923])
SPOOF_TYPES = [("live", "none"), ("photo", "print"), ("poster", "print"), ("a4", "print"),
               ("face_mask", "paper_mask"), ("upper_body_mask", "paper_mask"),
               ("region_mask", "paper_mask"), ("pc", "replay"), ("pad", "replay"),
               ("phone", "replay"), ("3d_mask", "mask3d")]


class SplitFile(io.RawIOBase):
    """Read the numbered zip parts as one file."""

    def __init__(self):
        self.files = [p.open("rb") for p in PARTS]
        self.starts = [0]
        for p in PARTS:
            self.starts.append(self.starts[-1] + p.stat().st_size)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.starts[-1])[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.starts[-1]:
            return 0
        i = bisect_right(self.starts, self.pos) - 1
        self.files[i].seek(self.pos - self.starts[i])
        data = self.files[i].read(min(len(buffer), self.starts[i + 1] - self.pos))
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def entry(info):
    return info.header_offset, info.compress_size, info.compress_type, info.CRC


def read_entry(stream, item):
    """Read one zip member by position, so workers need not parse the 1.15M-entry index."""
    offset, size, method, crc = item
    stream.seek(offset)
    header = stream.read(30)
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    stream.seek(offset + 30 + name_len + extra_len)
    data = stream.read(size)
    data = zlib.decompress(data, -15) if method == zipfile.ZIP_DEFLATED else data
    if zlib.crc32(data) != crc:
        raise ValueError(f"damaged data at offset {offset}")
    return data


def load(stream, image_item, box_item):
    """Return the image and its corpus face box in pixels (box coordinates assume a 224 px image)."""
    image = cv2.imdecode(np.frombuffer(read_entry(stream, image_item), np.uint8), cv2.IMREAD_COLOR)
    x, y, w, h = map(float, read_entry(stream, box_item).split()[:4])
    height, width = image.shape[:2]
    return image, (x * width / 224, y * height / 224, w * width / 224, h * height / 224)


def crop_face(image, box, framing):
    """Same rule as crop_faces.py: match the CASIA framing and stay inside the image."""
    x, y, w, h = box
    rx, ry, rw, rh = framing
    cw, ch = w / rw, h / rh
    height, width = image.shape[:2]
    cx, cy = x - rx * cw + cw / 2, y - ry * ch + ch / 2
    shrink = min(1.0, width / cw, height / ch)
    cw, ch = max(1, int(cw * shrink)), max(1, int(ch * shrink))
    x0 = int(np.clip(round(cx - cw / 2), 0, width - cw))
    y0 = int(np.clip(round(cy - ch / 2), 0, height - ch))
    return cv2.resize(image[y0:y0 + ch, x0:x0 + cw], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crop_batch(job):
    batch, framing = job
    cv2.setNumThreads(1)
    stream = io.BufferedReader(SplitFile(), 1 << 17)
    done = []
    for name, image_item, box_item in batch:
        image, box = load(stream, image_item, box_item)
        if min(box[2:]) < 1:
            continue
        cv2.imwrite(str(CROP_DIR / f"{name}.png"), crop_face(image, box, framing))
        done.append((name, round(min(box[2:]))))
    return done


def corpus_box_framing(stream, items):
    """Express the CASIA framing relative to the corpus boxes, using training images only."""
    detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), score_threshold=0.6)
    relative = []
    for image_item, box_item in items:
        image, (x, y, w, h) = load(stream, image_item, box_item)
        scale = min(1.0, 640 / max(image.shape[:2]))
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = detector.detect(small)
        for face in faces if faces is not None else []:
            fx, fy, fw, fh = face[:4] / scale
            if x < fx + fw / 2 < x + w and y < fy + fh / 2 < y + h and min(w, h) >= 1:
                relative.append(((fx - x) / w, (fy - y) / h, fw / w, fh / h))
                break
    dx, dy, sw, sh = np.median(np.array(relative), axis=0)
    rx, ry, rw, rh = CASIA_FRAMING
    print(f"box framing measured on {len(relative)} of {len(items)} training images")
    return np.array([rx - dx * rw / sw, ry - dy * rh / sh, rw / sw, rh / sh])


def main():
    stream = io.BufferedReader(SplitFile(), 1 << 20)
    archive = zipfile.ZipFile(stream)
    labels = {s: json.loads(archive.read(f"CelebA_Spoof/metas/intra_test/{s}_label.json"))
              for s in ("train", "test")}
    people = {s: {p.split("/")[2] for p in labels[s]} for s in labels}
    shared = people["train"] & people["test"]
    print("people in both official splits, removed from train:", sorted(shared))

    groups = defaultdict(list)
    for split, table in labels.items():
        for path, label in table.items():
            person = path.split("/")[2]
            if not (split == "train" and person in shared):
                groups[split, person, label[40]].append(path)
    rng = random.Random(SEED)
    rows = []
    for (split, person, kind), paths in sorted(groups.items()):
        cap = CAP[split, int(kind == 0)]
        for path in sorted(rng.sample(sorted(paths), min(cap, len(paths)))):
            spoof, attack = SPOOF_TYPES[kind]
            rows.append(dict(presentation_id=f"celeba_{split}_{Path(path).stem}", official_split=split,
                             subject_id=f"celeba_{int(person):05d}", label=int(kind == 0),
                             attack_type=attack, spoof_type=spoof, path=path))
    assert len({r["presentation_id"] for r in rows}) == len(rows)

    def items(row):
        base = "CelebA_Spoof/" + row["path"]
        return entry(archive.getinfo(base)), entry(archive.getinfo(base.rsplit(".", 1)[0] + "_BB.txt"))

    framing = corpus_box_framing(
        stream, [items(r) for r in rng.sample([r for r in rows if r["official_split"] == "train"], 500)])
    print("framing relative to corpus box:", framing.round(3))

    CROP_DIR.mkdir(parents=True, exist_ok=True)
    tasks = sorted(((r["presentation_id"], *items(r)) for r in rows), key=lambda t: t[1][0])
    batches = [(tasks[i:i + 500], framing) for i in range(0, len(tasks), 500)]
    sizes = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for n, done in enumerate(pool.map(crop_batch, batches), 1):
            sizes.update(done)
            if n % 40 == 0:
                print(f"  {n}/{len(batches)} batches", flush=True)

    kept = [{**r, "face_px": sizes[r["presentation_id"]]} for r in rows if r["presentation_id"] in sizes]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    print(f"{len(kept)} crops listed in results/{OUT.name}; {len(rows) - len(kept)} skipped (empty face box)")
    people_by = defaultdict(set)
    for r in kept:
        people_by[r["official_split"], r["attack_type"]].add(r["subject_id"])
    for key, n in sorted(Counter((r["official_split"], r["attack_type"]) for r in kept).items()):
        print(f"  {key[0]:5} {key[1]:10} {n:6} images {len(people_by[key]):5} people")


if __name__ == "__main__":
    main()
