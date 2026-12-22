# Data note (Step 1)

`manifest.csv` has one row per presentation (one video, or one person's frame folder).
Rebuild it with `.venv/Scripts/python src/build_manifest.py`.
`label` is 1 for live and 0 for attack.

## Main data: CASIA-FASD (`casia-fasdzip`)

| Official split | People | Live | Print | Replay |
|---|---|---|---|---|
| train | 20 | 60 | 120 | 60 |
| test | 30 | 90 | 180 | 90 |

Two corrections are applied by the script:

- The `HR_1` videos are stored under `spoof/` but are live faces. They are labelled live.
- Training files starting with `b` or `f` are ready-made augmented copies. They are not used.

## Mask videos

| Manifest dataset | Videos | Attack type | What it is |
|---|---|---|---|
| silicone | 33 | mask3d | Worn silicone masks; wigs, glasses, hats and lighting vary |
| textile | 23 | mask3d | Two worn printed-fabric masks (`textile_id1`, `textile_id2`) |
| paper | 10 | paper_mask | Curved paper face cut-outs held in the hand, ten different faces |

Judged by eye from one middle frame per video, so please check:

- The same clothes recur across the silicone videos, so we treat them as one performer. The number
  of distinct silicone masks could not be determined reliably, so they form one group.
- Both textile masks appear to be worn by the same person.
- The paper cut-outs are not counted in APCER3D. They would be reported in their own row.

This leaves three independent 3D-mask groups (silicone, textile_id1, textile_id2).
A suggestion for Step 3: train on textile_id1, validate on textile_id2, test on silicone.

## Optional data

`kaggle_replay` (80 live, 80 attack; labelled replay here on the strength of the folder name),
`replay_30` (30 replay videos), `replay_display` (36 replay videos). Not used unless we decide to.

## Still open: licences

No licence or readme file was found in the data folders. Before Step 6 we need, for each dataset,
the page it was downloaded from and its licence terms. CASIA-FASD is normally released under an
agreement with its authors, so check where our copy came from.

## Face crops (Step 2)

`crops.csv` lists the 112×112 crops, up to 20 evenly spaced frames per video
(rebuild with `.venv/Scripts/python src/crop_faces.py`; images go to `data/crops/`, not to Git).

- 12,000 CASIA crops (the original images, only listed) and 1,307 mask crops.
- Mask faces were found with the YuNet detector from the OpenCV Zoo, which must be cited in the report.
  The box was widened to match the framing of the CASIA training crops.
- 6 frames had no detected face and were skipped. No video was lost.
- 70 crops were shrunk or shifted to stay inside the frame, so their framing differs slightly.
- The optional replay datasets were not cropped.

### Open risk: sharpness

Median Laplacian variance (higher means sharper), from a sample of up to 300 crops per group:

| CASIA live | CASIA attack | silicone | textile | paper |
|---|---|---|---|---|
| 319 | 223 | 835 | 718 | 526 |

A model could learn "very sharp means attack" and look better on masks than it is. In Step 4,
apply random blur and down-scaling to training images of every class. This may not remove the
effect, so the report must state it under limitations.
