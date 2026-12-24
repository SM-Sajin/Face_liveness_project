"""Step 2: make the 112x112 face crops and list them.

Run from the project root:  .venv/Scripts/python src/crop_faces.py

CASIA images are already face crops and are only listed. Mask videos are cropped with the
YuNet detector (OpenCV Zoo), which is not trained on any liveness label. The detector box is
widened to match how the CASIA training crops frame a face.
"""
import csv
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "manifest.csv"
CROPS_CSV = ROOT / "results" / "crops.csv"
CROP_DIR = ROOT / "data" / "crops"
MODEL = ROOT / "data" / "models" / "face_detection_yunet_2023mar.onnx"
MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
FRAMES_PER_VIDEO = 20
SIZE = 112

if not MODEL.exists():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL)
detector = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), score_threshold=0.6)


def largest_face(image):
    """Return (x, y, w, h, score) of the largest face in image coordinates, or None."""
    scale = min(1.0, 640 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    return (*(face[:4] / scale), float(face[-1]))

#up to n evenly spaced items from a list

def evenly(items, n):
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, min(n, len(items))).round().astype(int))]

#evenly spaced frames sorted by frame num

def casia_frames(row):
    folder = ROOT / row["path"]
    prefix = row["file_prefix"]
    files = sorted(folder.glob(prefix + "*.png"), key=lambda p: int(p.stem[len(prefix):]))
    return evenly(files, FRAMES_PER_VIDEO)


def casia_framing(rows):
    """Median detector box, as fractions of the image side, over the CASIA TRAINING crops."""
    boxes = []
    for row in rows:
        image = cv2.imread(str(casia_frames(row)[0]))
        pad = SIZE // 2  # the detector needs some margin around a tight crop
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        face = largest_face(cv2.resize(padded, None, fx=2, fy=2))
        if face:
            x, y, w, h = (v / 2 for v in face[:4])
            boxes.append(((x - pad) / SIZE, (y - pad) / SIZE, w / SIZE, h / SIZE))
    print(f"CASIA framing measured on {len(boxes)} of {len(rows)} training videos")
    return np.median(np.array(boxes), axis=0)


def widen_and_crop(image, face, framing):
    """Crop so that the detected face sits where it does in a CASIA crop.

    A crop that would leave the frame is shrunk and shifted back inside, not padded: padding
    leaves streaks that would appear only in mask images and give the model a shortcut.
    """
    x, y, w, h = face[:4]
    rx, ry, rw, rh = framing
    cw, ch = w / rw, h / rh
    height, width = image.shape[:2]
    shrink = min(1.0, width / cw, height / ch)
    x0, y0 = x - rx * cw, y - ry * ch
    adjusted = shrink < 1 or x0 < 0 or y0 < 0 or x0 + cw > width or y0 + ch > height
    cx, cy = x0 + cw / 2, y0 + ch / 2
    cw, ch = int(cw * shrink), int(ch * shrink)
    x0 = int(np.clip(round(cx - cw / 2), 0, width - cw))
    y0 = int(np.clip(round(cy - ch / 2), 0, height - ch))
    crop = image[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA), bool(adjusted)


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(evenly(list(range(total)), FRAMES_PER_VIDEO))
    for index in range(max(wanted) + 1):
        if not cap.grab():
            break
        if index in wanted:
            ok, frame = cap.retrieve()
            if ok:
                yield index, frame
    cap.release()

#measure average face framing

with MANIFEST.open(newline="", encoding="utf-8") as f:
    manifest = list(csv.DictReader(f))
casia = [r for r in manifest if r["dataset"] == "casia"]
framing = casia_framing([r for r in casia if r["official_split"] == "train"])
print("framing x, y, w, h:", framing.round(3))

crops, missed, adjusted = [], {}, 0
for row in casia:
    for file in casia_frames(row):
        crops.append((row["presentation_id"], file.relative_to(ROOT).as_posix(),
                      int(file.stem[len(row["file_prefix"]):]), ""))

masks = [r for r in manifest if r["role"] == "mask"]
for number, row in enumerate(masks, 1):
    out = CROP_DIR / row["presentation_id"]
    out.mkdir(parents=True, exist_ok=True)
    for index, frame in video_frames(ROOT / row["path"]):
        face = largest_face(frame)
        if face is None:
            missed[row["presentation_id"]] = missed.get(row["presentation_id"], 0) + 1
            continue
        crop, was_adjusted = widen_and_crop(frame, face, framing)
        adjusted += was_adjusted
        file = out / f"{index:05d}.png"
        cv2.imwrite(str(file), crop)
        crops.append((row["presentation_id"], file.relative_to(ROOT).as_posix(), index, f"{face[4]:.3f}"))
    if number % 10 == 0:
        print(f"  {number}/{len(masks)} mask videos done", flush=True)

with CROPS_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["presentation_id", "path", "frame", "detector_score"])
    writer.writerows(crops)

covered = {c[0] for c in crops}
print(f"{len(crops)} crops listed in {CROPS_CSV.relative_to(ROOT).as_posix()}")
print("mask crops:", sum(c[3] != "" for c in crops), "| frames without a face:", sum(missed.values()),
      "| crops moved to stay inside the frame:", adjusted)
print("frames without a face, by video:", missed)
print("videos with no crop at all:",
      [r["presentation_id"] for r in casia + masks if r["presentation_id"] not in covered])

## Saved metadata for all crops and print summary stats