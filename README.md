# Face Liveness Detection with 3D-Mask Rejection

This project trains a small neural network from scratch to tell a real, live face from a fake one. The fakes are printed photos, screen replays, paper masks and 3D masks. The network gives each face a score between 0 and 1, and the face is accepted as live if the score is at least a fixed threshold, τ = 0.744.

## Result

Final test result of the deep CNN (trained for 40 epochs):

| Measure | Result | 95% interval | Errors | Out of |
|---|---|---|---|---|
| BPCER (live rejected) | 1.11% | 0.90% to 1.35% | 102 | 9,178 |
| APCER (attacks accepted) | 16.04% | 14.26% to 17.72% | 1,670 | 10,413 |
| **ACER** (average of the two) | **8.57%** | 7.68% to 9.40% | | |
| APCER, 3D mask | 2.02% | 0.96% to 3.33% | 20 | 990 |
| APCER, paper mask | 10.71% | 8.42% to 13.15% | 341 | 3,185 |
| APCER, print | 12.59% | 9.39% to 16.03% | 283 | 2,247 |
| APCER, replay | 25.71% | 22.43% to 28.82% | 1,026 | 3,991 |

The network rejects 98% of the 3D masks in the test set, which are thin printed films. Its main weakness is photos shown on a PC screen: it accepts 47.7% of them.

We also scored mask videos from other sources, which were never used in training:

| Mask | Videos | Accepted | APCER |
|---|---|---|---|
| Silicone | 33 | 8 | 24.24% |
| Cloth | 23 | 3 | 13.04% |
| Paper cut-out | 10 | 1 | 10.00% |

### Print the result table again

```
python src/evaluate.py
```

This reads the saved result in `results/metrics.json`, so it needs neither the datasets nor a GPU. Install the packages first (see [Setup](#setup)).

### Graphs

The two kinds of error at every threshold, with the chosen τ marked:

<img src="results/test/error_curve.png" alt="Test error curve with the threshold marked at APCER 16.0% and BPCER 1.1%" width="420">

Attacks accepted, by kind, on validation and test:

<img src="results/test/error_by_kind.png" alt="Share of each CelebA-Spoof attack kind accepted; PC screens are highest on test at 47.7%" width="600">

## Data

| Split | Live | Print | Replay | Paper mask | 3D mask | Total |
|---|---|---|---|---|---|---|
| Train | 28,772 | 12,920 | 15,819 | 13,026 | 4,368 | 74,905 |
| Validation | 3,159 | 1,458 | 1,725 | 1,440 | 480 | 8,262 |
| Test | 9,238 | 2,267 | 4,031 | 3,197 | 1,000 | 19,733 |
| Mask videos | 0 | 0 | 0 | 10 | 56 | 66 |

Each count is one CelebA-Spoof image or one video. No person ID appears in more than one split. Six test people (142 images) are left out of the result above, because one of their photos also appears in training or validation under another ID. With them, the ACER is 8.52%.

- **CelebA-Spoof:** a fixed random sample of the corpus. Its terms allow non-commercial research only and forbid sharing the images.
- **CASIA-FASD:** all 50 people.
- **Mask videos:** silicone, cloth and paper masks. The download pages and licences still have to be added here.

**No face images are included in this repository.** [results/data_note.md](results/data_note.md) describes the data, the corrections we made and the known problems.

## Model

Both networks take a 112×112 colour face crop.

| | Reference CNN | Deep CNN (final) |
|---|---|---|
| Convolution layers | 3 | 8 |
| Parameters | 36,129 | 583,009 |
| Best epoch (of 40) | 37 | 40 |
| Validation ACER | 6.00% | **1.94%** |

- The deep CNN was chosen because its validation error was lower. The best epoch and τ were also chosen on validation, then fixed before testing.
- Only the deep CNN was scored on test. Repeating the test gave identical results.
- The attack type is never used in training. The network only learns live or attack.

The layers are listed in [results/model_layers.md](results/model_layers.md), and every epoch and setting in [results/training/training_record.md](results/training/training_record.md).

## Setup

We used Python 3.13 on Windows 11 with an NVIDIA GTX 1650 (4 GB).

```
git clone https://github.com/SM-Sajin/Face_liveness_project.git
cd Face_liveness_project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run everything from the start

You need the datasets and an NVIDIA GPU. Put CASIA-FASD and the mask videos in `425 dataset/`, and the 74 CelebA-Spoof zip parts in `CelebA_spoof/` without unzipping them. The expected folder names are in `src/build_manifest.py`.

The saved results in this repository are protected from being overwritten. To make your own, first delete `results/frozen.json` and `results/metrics.json`.

| Step | Commands | What it does |
|---|---|---|
| 1 | `python src/build_manifest.py` | Lists every video with its label |
| 2 | `python src/crop_faces.py`<br>`python src/add_celeba_spoof.py` | Makes the face crops |
| 3 | `python src/find_repeats.py`<br>`python src/make_splits.py` | Finds repeated photos and splits the people |
| 4 | `python src/pack_data.py`<br>`python src/check_step4.py` | Packs the crops and checks the data and networks |
| 5 | `python src/train.py reference`<br>`python src/train.py deep`<br>`python src/select_model.py` | Trains both networks (about 2 hours on our GPU) and fixes the final one |
| 6 | `python src/evaluate.py`<br>`python src/error_breakdown.py` | Scores the test set once and explains the errors |

Training again may give slightly different numbers. The trained weights are not in the repository.

## Folders

| Path | Contents |
|---|---|
| `src/` | All code |
| `results/metrics.json` | The final test numbers |
| `results/test/` | Test record, scores and graphs |
| `results/training/` | Training record, history of every epoch and graphs |
| `results/splits.csv` | Which split each image or video belongs to |

## Limitations

- **3D masks:** those in the main test set are thin printed films. The silicone and cloth videos show that other masks can be harder to reject, but they contain very few different masks and wearers.
- **Test is harder than validation** (8.57% against 1.94% ACER), mainly because of PC screens, A4 prints, posters and upper-body paper masks. Expect different errors with other cameras and screens.
- **Image quality gives clues.** In CelebA-Spoof the live faces are web photos and the attacks were photographed again, so the network may partly learn how a picture was taken.
- **Mask wearers are not labelled** in CelebA-Spoof, so the same wearer may appear in both training and test.
- **Most of the test set is CelebA-Spoof**, so the overall numbers mainly describe that corpus.

This is a learning project. Do not use it to protect a real system.

## Credits

- Y. Zhang et al., "CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations," ECCV 2020. [Dataset page](https://github.com/ZhangYuanhan-AI/CelebA-Spoof)
- Z. Zhang et al., "A Face Antispoofing Database with Diverse Attacks," ICB 2012 (CASIA-FASD).
- W. Wu, H. Peng and S. Yu, "YuNet: A Tiny Millisecond-level Face Detector," Machine Intelligence Research, 2023. We used it, through the [OpenCV Zoo](https://github.com/opencv/opencv_zoo), only to find faces in the mask videos.
