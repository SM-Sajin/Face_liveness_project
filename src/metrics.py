"""Error rates from presentation scores (Algorithm 3), and the validation rule for the threshold."""
import numpy as np

THRESHOLDS = np.round(np.arange(0.001, 1.0, 0.001), 3)


def presentation_scores(rows, crop_scores):
    """Average the crop scores of each presentation: one row per image or video."""
    keys = ["presentation_id", "dataset", "subject_id", "label", "attack_type"]
    return rows.assign(score=crop_scores).groupby(keys, as_index=False).agg(
        score=("score", "mean"), crops=("score", "size"))


def share(mask):
    return float(mask.mean()) if len(mask) else None


def error_rates(table, tau):
    """BPCER, APCER, ACER and the APCER of each attack type. A face is accepted if score >= tau."""
    accepted = table.score >= tau
    live = table.label == 1
    result = {"n_live": int(live.sum()), "n_attack": int((~live).sum()),
              "BPCER": share(~accepted[live]), "APCER": share(accepted[~live])}
    both = result["BPCER"] is not None and result["APCER"] is not None
    result["ACER"] = (result["BPCER"] + result["APCER"]) / 2 if both else None
    for kind in ("print", "replay", "paper_mask", "mask3d"):
        chosen = table.attack_type == kind
        if chosen.any():
            result[f"APCER_{kind}"], result[f"n_{kind}"] = share(accepted[chosen]), int(chosen.sum())
    return result


def error_curve(table, thresholds=THRESHOLDS):
    """BPCER and APCER at every threshold."""
    live = np.sort(table.score[table.label == 1].to_numpy())
    attack = np.sort(table.score[table.label == 0].to_numpy())
    bpcer = np.searchsorted(live, thresholds, side="left") / len(live)
    apcer = 1 - np.searchsorted(attack, thresholds, side="left") / len(attack)
    return bpcer, apcer


def best_threshold(table):
    """The threshold with the lowest ACER. If several tie, the middle one."""
    bpcer, apcer = error_curve(table)
    acer = (bpcer + apcer) / 2
    tied = np.flatnonzero(acer <= acer.min() + 1e-12)
    return float(THRESHOLDS[tied[len(tied) // 2]]), float(acer.min())
