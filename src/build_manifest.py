"""Step 1: list every presentation (one video = one row) with label, attack type and ID.

Run from the project root:  .venv/Scripts/python src/build_manifest.py
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "425 dataset"
OUT = ROOT / "results" / "manifest.csv"
VIDEO_EXT = {".mp4", ".mov"}
FIELDS = ["presentation_id", "dataset", "role", "official_split", "subject_id", "mask_id",
          "label", "attack_type", "path", "file_prefix", "n_frames"]

# CASIA-FASD video codes. HR_1 is genuine, although the PNG copy stores it under spoof/.
CASIA_TYPE = {**dict.fromkeys(["1", "2", "HR_1"], "none"),
              **dict.fromkeys(["3", "4", "5", "6", "HR_2", "HR_3"], "print"),
              **dict.fromkeys(["7", "8", "HR_4"], "replay")}

rows = []


def add(dataset, role, path, attack_type, subject="", mask="", split="", prefix="", n_frames=0):
    rows.append(dict(
        presentation_id=f"{dataset}_{len(rows):04d}", dataset=dataset, role=role,
        official_split=split, subject_id=subject, mask_id=mask,
        label=int(attack_type == "none"), attack_type=attack_type,
        path=path.relative_to(ROOT).as_posix(), file_prefix=prefix, n_frames=n_frames))


def videos(folder):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXT)


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n <= 0:
        print("WARNING: cannot read", path)
    return n


def casia():
    # Names starting with b or f are ready-made augmented copies, so only plain "s..." files count.
    pattern = re.compile(r"^s(\d+)v(\w+?)f\d+\.png$")
    for split in ("train", "test"):
        found = defaultdict(int)
        for cls in ("live", "spoof"):
            folder = DATA / "casia-fasdzip" / "casia-fasd" / split / cls
            for file in folder.iterdir():
                m = pattern.match(file.name)
                if m:
                    found[(int(m[1]), m[2], folder)] += 1
        for (subject, code, folder), n in sorted(found.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            add("casia", "main", folder, CASIA_TYPE[code], subject=f"casia_{split}_{subject:02d}",
                split=split, prefix=f"s{subject}v{code}f", n_frames=n)


def masks():
    # Silicone videos appear to share one performer, so they form a single group for splitting.
    for p in videos(DATA / "archive"):
        add("silicone", "mask", p, "mask3d", subject="silicone_performer",
            mask="silicone", n_frames=frame_count(p))
    for p in videos(DATA / "cloth_mask"):
        mask = next(part for part in p.parts if part in ("id1", "id2"))
        add("textile", "mask", p, "mask3d", subject="textile_wearer",
            mask=f"textile_{mask}", n_frames=frame_count(p))
    # Curved paper cut-outs held in the hand: not counted as 3D masks.
    for p in videos(DATA / "mask_attack"):
        add("paper", "mask", p, "paper_mask", mask=f"paper_{int(p.stem):02d}",
            n_frames=frame_count(p))


def optional():
    frames = DATA / "Anti Spoofing Replay attack Dataset" / "FULL_DATASET_KAGGLE" / "FULL_DATASET_FRAMES"
    for folder in sorted(frames.glob("*/*/*"), key=lambda f: (int(f.name), f.parent.name)):
        cls, split = folder.parent.name, folder.parent.parent.name
        add("kaggle_replay", "optional", folder, "none" if cls == "real" else "replay",
            subject=f"kaggle_{int(folder.name):02d}", split=split,
            n_frames=len(list(folder.glob("*.jpg"))))
    for name, dataset in [("Antispoofing Replay Dataset", "replay_30"),
                          ("Replay Attack Dataset - Display & Mobile Spoofing", "replay_display")]:
        for p in videos(DATA / name):
            add(dataset, "optional", p, "replay", n_frames=frame_count(p))


casia()
masks()
optional()

# Sanity check against the published CASIA-FASD design: 3 live and 9 attack videos per person.
counts = Counter((r["official_split"], r["label"]) for r in rows if r["dataset"] == "casia")
assert counts == {("train", 1): 60, ("train", 0): 180, ("test", 1): 90, ("test", 0): 270}, counts

OUT.parent.mkdir(exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)

print(f"{len(rows)} presentations written to {OUT.relative_to(ROOT).as_posix()}")
for key, n in sorted(Counter((r["role"], r["dataset"], r["attack_type"]) for r in rows).items()):
    print(f"  {key[0]:8} {key[1]:15} {key[2]:10} {n}")
