"""Step 3: assign every presentation to train, val, test or cross_test.

Run from the project root:  .venv/Scripts/python src/make_splits.py   (after find_repeats.py)

- CelebA-Spoof IDs that share a photo are treated as one person. If such a person is in the
  official test set, their training images are dropped.
- The official test people of CelebA-Spoof and CASIA-FASD stay in test.
- Validation people are taken out of the official training people of both corpora.
- The silicone, textile and paper mask videos are never trained on. They form cross_test.
"""
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = 425
CELEBA_VAL_SHARE = 0.10
CASIA_VAL_PEOPLE = 4
COLUMNS = ["presentation_id", "split", "dataset", "subject_id", "label", "attack_type"]


def link_people(celeba):
    """Map each CelebA-Spoof ID to one representative of all IDs it shares a photo with."""
    parent = {p: p for p in celeba.subject_id.unique()}

    def root(p):
        while parent[p] != p:
            p = parent[p]
        return p

    pairs = pd.read_csv(RESULTS / "repeated_photos.csv")
    for a, b in zip(pairs.person_a, pairs.person_b):
        first, second = sorted((root(a), root(b)))
        parent[second] = first
    return {p: root(p) for p in parent}


def celeba_validation_people(train):
    """10% of the people, drawn separately for each combination of attack types they appear in."""
    kinds = train.groupby("subject_id")["spoof_type"].agg(lambda s: tuple(sorted(set(s))))
    strata = defaultdict(list)
    for person, combination in kinds.items():
        strata[combination].append(person)
    rng = random.Random(SEED)
    chosen = set()
    for combination in sorted(strata):
        people = sorted(strata[combination])
        chosen.update(rng.sample(people, round(CELEBA_VAL_SHARE * len(people))))
    return chosen


def main():
    celeba = pd.read_csv(RESULTS / "celeba_spoof.csv").assign(dataset="celeba_spoof")
    celeba["subject_id"] = celeba.subject_id.map(link_people(celeba))
    test_people = set(celeba[celeba.official_split == "test"].subject_id)
    leak = (celeba.official_split == "train") & celeba.subject_id.isin(test_people)
    print(f"dropped from train: {leak.sum()} images of {celeba[leak].subject_id.nunique()} people "
          "whose photos are also in test")
    celeba = celeba[~leak]

    manifest = pd.read_csv(RESULTS / "manifest.csv")
    casia = manifest[manifest.dataset == "casia"]
    masks = manifest[manifest.role == "mask"].copy()

    casia_people = sorted(casia[casia.official_split == "train"].subject_id.unique())
    val_people = (celeba_validation_people(celeba[celeba.official_split == "train"])
                  | set(random.Random(SEED).sample(casia_people, CASIA_VAL_PEOPLE)))

    main_data = pd.concat([celeba, casia])
    main_data["split"] = main_data.official_split.mask(main_data.subject_id.isin(val_people), "val")
    masks["split"] = "cross_test"
    masks["subject_id"] = masks.subject_id.fillna(masks.mask_id)  # paper cut-outs have no wearer
    splits = pd.concat([main_data, masks])[COLUMNS]

    # Checks: one split per person, no repeated rows, nothing left unassigned.
    assert splits.groupby("subject_id").split.nunique().max() == 1, "a person is in two splits"
    assert splits.presentation_id.is_unique
    assert not splits.isna().any().any()
    assert (splits.label == (splits.attack_type == "none")).all()

    splits.to_csv(RESULTS / "splits.csv", index=False)
    order = ["train", "val", "test", "cross_test"]
    kinds = {"none": "live", "print": "print", "replay": "replay",
             "paper_mask": "paper_mask", "mask3d": "mask3d"}
    counts = (splits.assign(kind=splits.attack_type.map(kinds),
                            split=pd.Categorical(splits.split, order))
              .pivot_table(index=["split", "dataset"], columns="kind", values="label",
                           aggfunc="size", fill_value=0, observed=True)[list(kinds.values())])
    counts["people"] = splits.groupby(["split", "dataset"]).subject_id.nunique()
    counts.to_csv(RESULTS / "split_counts.csv")
    print(counts.to_string())
    print("\n3D-mask people:", splits[splits.attack_type == "mask3d"].groupby("split").subject_id.nunique().to_dict())
    print("CASIA validation people:", sorted(p for p in val_people if p.startswith("casia")))


if __name__ == "__main__":
    main()
