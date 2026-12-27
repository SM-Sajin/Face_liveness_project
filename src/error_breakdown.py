"""Step 6: which kinds of CelebA-Spoof attack are accepted, on validation and on test.

Run from the project root, after evaluate.py:  .venv/Scripts/python src/error_breakdown.py

Reads the saved scores only. It was written after the test result was known, to explain it, and changes
neither the network nor the threshold. Writes results/test/error_by_kind.csv and .png.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pack_data import ROOT
from plot_training import BLUE, ORANGE, save

RESULTS = ROOT / "results"
KINDS = {"pc": "PC screen", "a4": "A4 print", "upper_body_mask": "Upper-body paper mask", "poster": "Poster", "phone": "Phone screen",
         "face_mask": "Face paper mask", "pad": "Tablet screen", "photo": "Photo print", "3d_mask": "3D mask", "region_mask": "Region paper mask"}


def main():
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    kind = pd.read_csv(RESULTS / "celeba_spoof.csv").set_index("presentation_id").spoof_type
    table = pd.DataFrame({"kind": KINDS})
    for split, file in (("validation", RESULTS / "training" / metrics["model"] / "val_scores.csv"),
                        ("test", RESULTS / "test" / "test_scores.csv")):
        scores = pd.read_csv(file)
        attacks = scores[(scores.dataset == "celeba_spoof") & (scores.label == 0)]
        groups = (attacks.score >= metrics["tau"]).groupby(kind[attacks.presentation_id].to_numpy())
        table[f"{split}_images"], table[f"{split}_accepted"] = groups.size(), groups.sum()
        table[f"{split}_APCER"] = groups.mean().round(6)
    assert not table.isna().any().any()
    table = table.sort_values("test_APCER", ascending=False)
    table.to_csv(RESULTS / "test" / "error_by_kind.csv", index=False)
    print(table.to_string(index=False))

    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    y = np.arange(len(table))
    for shift, split, color in ((-0.2, "validation", BLUE), (0.2, "test", ORANGE)):
        values = 100 * table[f"{split}_APCER"]
        axis.barh(y + shift, values, height=0.36, color=color, label=split.capitalize())
        for position, value in zip(y + shift, values):
            axis.annotate(f"{value:.1f}%", (value, position), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    axis.set_yticks(y, table.kind)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set(title="CelebA-Spoof attacks accepted, by kind", xlabel="APCER (%)", xlim=(0, 115 * table.test_APCER.max()))
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
    save(figure, RESULTS / "test" / "error_by_kind.png")


if __name__ == "__main__":
    main()
