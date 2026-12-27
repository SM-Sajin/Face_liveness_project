# Data note (Step 1)

`manifest.csv` has one row per presentation (one video, or one person's frame folder).
Rebuild it with `.venv/Scripts/python src/build_manifest.py`.
`label` is 1 for live and 0 for attack.

## CASIA-FASD (`casia-fasdzip`)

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

These are only three independent 3D-mask groups. Since CelebA-Spoof was added (last section), they are
better kept out of training and used as a cross-corpus test.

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

## CelebA-Spoof (Steps 1 and 2)

`celeba_spoof.csv` has one row per image, and each image is one presentation. Rebuild it with
`.venv/Scripts/python src/add_celeba_spoof.py` (about 3 minutes). It reads the zip parts directly.
The crop of each row is `data/crops/celeba_spoof/<presentation_id>.png`.

The corpus has 561,575 images. We keep a fixed random sample (seed 425), because many images of one
person are near-duplicates: per person, at most 4 live images and 6 of each spoof type in train,
and 10 of each in test.

| Official split | Live | Print | Replay | Paper mask | 3D mask |
|---|---|---|---|---|---|
| train | 31,897 | 14,264 | 17,490 | 14,484 | 4,860 (810 people) |
| test | 9,148 | 2,087 | 3,941 | 3,197 | 1,000 (100 people) |

- Print is photo, poster and A4. Replay is PC, pad and phone. Paper mask is the corpus's face,
  upper-body and region masks. 3D mask is its "3D Mask" label.
- 2,022 training images in `live/` folders are labelled as PC attacks. A sample shows screen patterns,
  so the label file is used and the folder name is ignored.
- Three people (5028, 7332, 9735) are in both official splits. They were removed from train.
- Faces are cropped with the boxes supplied by the corpus, adjusted to the CASIA framing.

Limits to state in the report:

- The 3D masks are thin printed films worn on the face, not rigid or silicone masks.
- A "person" is the face shown. The people wearing the masks are not labelled, and the same wearers
  may appear in both train and test.
- Live images are web photographs, while attacks were re-photographed. A model may partly learn this
  difference. Median sharpness in the training sample is 559 for live and 775 for 3D masks, a smaller gap than with
  CASIA and the mask videos.
- Terms: non-commercial research only, and no redistribution of the images.

## Splits (Step 3)

`splits.csv` assigns every presentation to one split. Rebuild with `src/find_repeats.py`
(about 4 minutes the first time), then `src/make_splits.py`. Counts are presentations
(one CelebA-Spoof image, or one video).

| Split | Corpus | Live | Print | Replay | Paper mask | 3D mask | People |
|---|---|---|---|---|---|---|---|
| train | CelebA-Spoof | 28,724 | 12,824 | 15,771 | 13,026 | 4,368 | 7,317 |
| train | CASIA | 48 | 96 | 48 | 0 | 0 | 16 |
| val | CelebA-Spoof | 3,147 | 1,434 | 1,713 | 1,440 | 480 | 812 |
| val | CASIA | 12 | 24 | 12 | 0 | 0 | 4 |
| test | CelebA-Spoof | 9,148 | 2,087 | 3,941 | 3,197 | 1,000 | 1,004 |
| test | CASIA | 90 | 180 | 90 | 0 | 0 | 30 |
| cross_test | mask videos | 0 | 0 | 0 | 10 | 56 | - |

- 3D-mask people: 727 in train, 80 in val, 100 in test.
- The official test people of both corpora are unchanged. Validation takes about 10% of the CelebA-Spoof
  training people, spread over the attack types, and CASIA training people 3, 6, 12 and 14 (seed 425).
- cross_test has 33 silicone, 23 textile and 10 paper mask videos. It has no live faces, so only APCER can
  be reported on it, beside the main test result.

**Repeated photos.** Some CelebA-Spoof photos are filed under several person IDs, mostly screen
photos of a few faces under IDs 6302-6358 and 7139-7149. A search over all pairs of sampled crops found
879 such pairs across 95 IDs (`repeated_photos.csv`). Linked IDs are treated as one person, and 68 training
images of 7 people whose photos are also in test were dropped.

**Correction after training.** That search missed some repeats. A second one, which aligns the two faces before
comparing them, found the same photo across splits for 23 validation images (4 people) and 9 test images
(6 people); see `cross_split_repeats.csv`. Without those validation people the deep CNN's validation ACER is
1.95% instead of 1.94%, and the best threshold is still 0.744. `evaluate.py` leaves the
6 test people (142 images) out of the test result; this was decided before scoring.
The search finds the same photo, not different photos of one person under two IDs.

## Training batches (Step 4)

`src/pack_data.py` packs the crops of each split into one array file in `data/packed/` (about 4.4 GB, not
in Git): 78,553 train, 9,174 validation, 26,573 test and 1,307 cross_test crops.

- A batch has 64 live and 64 attack crops. 13 of each 64 come from CASIA. The attack type is never used to
  choose or label a training image.
- An epoch is 563 batches (72,064 crops) and passes once over the CelebA-Spoof live crops. The CASIA live
  crops are therefore drawn several times per epoch, each time with new random augmentation.
- `src/check_step4.py` checks the batches and that both networks can memorise 32 crops.
