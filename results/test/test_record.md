# Test record

Written by `src/evaluate.py`. The network and τ were frozen before this split was opened.

## Main result

| Measure | Result | 95% interval | Errors | Out of |
|---|---|---|---|---|
| BPCER (live rejected) | 1.11% | 0.90% to 1.35% | 102 | 9,178 |
| APCER (attacks accepted) | 16.04% | 14.26% to 17.72% | 1,670 | 10,413 |
| ACER | 8.57% | 7.68% to 9.40% | | |
| APCER, 3D mask | 2.02% | 0.96% to 3.33% | 20 | 990 |
| APCER, paper mask | 10.71% | 8.42% to 13.15% | 341 | 3,185 |
| APCER, print | 12.59% | 9.39% to 16.03% | 283 | 2,247 |
| APCER, replay | 25.71% | 22.43% to 28.82% | 1,026 | 3,991 |

3D masks rejected: 97.98%. Model: deep CNN, epoch 40, τ = 0.744 (chosen on validation).

6 people (142 images) were left out because one of their photos is also in another split; this was decided before scoring. With them the ACER is 8.52%.

## Validation and test

| | Validation | Test |
|---|---|---|
| ACER | 1.94% | 8.57% |
| BPCER | 1.80% | 1.11% |
| APCER | 2.08% | 16.04% |
| APCER, 3D mask | 0.83% | 2.02% |
| APCER, paper mask | 1.32% | 10.71% |
| APCER, print | 2.13% | 12.59% |
| APCER, replay | 3.01% | 25.71% |

## By corpus

| Corpus | Live | Attacks | BPCER | APCER | ACER |
|---|---|---|---|---|---|
| casia | 90 | 270 | 1.11% | 1.48% | 1.30% |
| celeba_spoof | 9,088 | 10,143 | 1.11% | 16.43% | 8.77% |

## Mask videos from other sources

Never used in training. They have no live faces, so only APCER exists. The silicone masks appear to be worn by one performer and both cloth masks by one person, so these rates say little about other masks.

| Type | Videos | Accepted | APCER | Mean live score |
|---|---|---|---|---|
| Silicone mask | 33 | 8 | 24.24% | 0.426 |
| Cloth mask | 23 | 3 | 13.04% | 0.294 |
| Paper cut-out | 10 | 1 | 10.00% | 0.178 |

## The 40 rounds

Testing does not train the network, so there are no epochs. Each round runs the same frozen network over the same crops. Every round gave the same errors, and the same scores to at least 6 decimals, so the result is repeatable. Average speed: 1,624 crops per second.

| Round | ACER | BPCER | APCER | APCER 3D | Seconds |
|---|---|---|---|---|---|
| 1 | 8.57% | 1.11% | 16.04% | 2.02% | 16.7 |
| 2 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 3 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 4 | 8.57% | 1.11% | 16.04% | 2.02% | 17.7 |
| 5 | 8.57% | 1.11% | 16.04% | 2.02% | 16.9 |
| 6 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 7 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 8 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 9 | 8.57% | 1.11% | 16.04% | 2.02% | 16.1 |
| 10 | 8.57% | 1.11% | 16.04% | 2.02% | 16.4 |
| 11 | 8.57% | 1.11% | 16.04% | 2.02% | 16.7 |
| 12 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 13 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 14 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 15 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 16 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 17 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 18 | 8.57% | 1.11% | 16.04% | 2.02% | 16.4 |
| 19 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 20 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 21 | 8.57% | 1.11% | 16.04% | 2.02% | 16.8 |
| 22 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 23 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 24 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 25 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 26 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 27 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 28 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 29 | 8.57% | 1.11% | 16.04% | 2.02% | 16.2 |
| 30 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 31 | 8.57% | 1.11% | 16.04% | 2.02% | 16.4 |
| 32 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 33 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 34 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 35 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 36 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 37 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 38 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 39 | 8.57% | 1.11% | 16.04% | 2.02% | 16.3 |
| 40 | 8.57% | 1.11% | 16.04% | 2.02% | 16.4 |

## Settings

| Setting | Value |
|---|---|
| Started | 2026-12-28T00:29:27 |
| Finished | 2026-12-28T00:32:19 |
| Split | test |
| Model | deep |
| Parameters | 583009 |
| Weights | models/deep_best.pt |
| Weights sha256 | 547796d8f314a0508b6607dd05cfbf3a870df411174f05395dd1113d0514425b |
| Epoch | 40 |
| Tau | 0.744 |
| Decision | accept as live if score >= tau |
| Video score | mean of its crop scores |
| Augmentation | none |
| Rounds | 40 |
| Batch size | 256 |
| Crops per round | 26573 |
| Presentations scored | 19733 |
| Presentations reported | 19591 |
| People reported | 1028 |
| Interval | percentile bootstrap over people, 2000 resamples, seed 425 |
| Gpu | NVIDIA GeForce GTX 1650 |
| Python | 3.13.5 |
| Torch | 2.14.1+cu126 |
| Cuda | 12.6 |
| Opencv | 5.1.0 |
| System | Windows-11-10.0.26300-SP0 |

## Files

- `metrics.json` (one folder up): every number quoted in the report.
- `error_curve.png`, `score_distribution.png`, `error_by_type.png`, `mask_videos.png`: figures.
- `test_scores.csv`, `mask_video_scores.csv`: the score of every image or video.
- `rounds.csv`: every round. `error_examples.csv`: which images are in the example figures.
- `data/test_examples/`: example faces. Kept out of Git, because the corpus terms forbid redistributing its images.

The curve is descriptive. It was not used to choose τ.

## Why test is worse than validation (`src/error_breakdown.py`, written after scoring)

`error_by_kind.csv` and `error_by_kind.png` split the CelebA-Spoof attacks into their ten kinds. PC-screen attacks are
the largest part of the gap. Validation people came from the official training part of CelebA-Spoof, while test is its
separate official test part, whose attacks look different to the network. Nothing was changed after seeing this.
