"""Fit the two image classifiers and the two conditional probability tables."""

import numpy as np

from model import CUTS, combine, design, load, normalize, peak, relations

# Hand-set smoothing targets. Rows follow CUTS, columns follow RELATIONS.
# fmt: off
START = np.array([
    [.10,.45,.10,.10,.02,.10,.03,.10,  0],
    [.03,.07,.05,.20,.12,.23,.12,.13,.05],
    [.01,.02,.02,.03,.10,.12,.55,.13,.02],
    [.30,.12,.03,.40,.02,.05,.02,.05,.01],
    [.04,.06,.02,.08,.08,.10,.40,.17,.05],
    [.02,.03,.02,.05,.08,.08,.48,.22,.02],
    [.05,.10,.40,.05,.03,.12,.05,.18,.02],
    [.04,.06,.12,.10,.10,.16,.20,.18,.04],
    [.04,.06,.12,.10,.10,.16,.20,.18,.04],
    [.07,.08,.50,.05,.02,.10,.03,.13,.02],
])
# fmt: on
START = normalize(START)


def weights(clips):
    _, ids, counts = np.unique(clips, return_inverse=True, return_counts=True)
    return normalize(1 / counts[ids]) * len(clips)


def cut_table(d):
    """P(relation | cut), with five clips of smoothing per cut type."""
    table = []
    for col, prior in zip(d["cut"].T, START):
        present = col.astype(bool)
        y = normalize(d["relation"][present])
        clips = d["clip"][present]
        n = len(np.unique(clips))
        if n:
            observed = np.average(y, axis=0, weights=weights(clips))
            prior = (n * observed + 5 * prior) / (n + 5)
        table.append(prior)
    return np.array(table)


def angle_table(d):
    """P(angle | relation). An unsigned rating supports both turn directions."""
    ok = d["angle"] >= 0
    angle, width = d["angle"][ok], d["spread"][ok]
    curves = (peak(angle, width) + peak(-angle, width)) / 2
    membership = normalize(d["relation"][ok])
    clips = d["clip"][ok]

    def average(mass):
        per_clip = [
            normalize(mass[clips == c]) @ curves[clips == c] for c in np.unique(clips[mass > 0])
        ]
        if not per_clip:
            return np.ones(36) / 36, 0
        return 0.95 * np.mean(per_clip, axis=0) + 0.05 / 36, len(per_clip)

    pooled, _ = average(np.ones(len(clips)))
    table = []
    for col in membership.T:
        observed, n = average(col)
        table.append(normalize(n * observed + 5 * pooled) if n else observed)
    return np.array(table)


def fit_visual(x, y, w, penalty):
    mu, sd = x.mean(0), x.std(0).clip(min=0.015)
    z = design(x, mu, sd)
    base = (w @ y + 2 * START.mean(0)) / (w.sum() + 2)
    reg = np.diag([4] + [penalty] * x.shape[1])
    pre = np.linalg.inv(0.5 * (z.T * w) @ z + reg)
    coef = np.zeros((z.shape[1], 9))
    for _ in range(100):
        logits = z @ coef + np.log(base)
        p = normalize(np.exp(logits - logits.max(1, keepdims=True)))
        step = pre @ (z.T @ (w[:, None] * (y - p)) - reg @ coef)
        coef += step
        if np.abs(step).max() < 1e-7:
            break
    return {"visual_mu": mu, "visual_sd": sd, "visual_coef": coef, "base": base}


def fit_cuts(x, y, w):
    mu, sd = x.mean(0), x.std(0).clip(min=0.05)
    z = design(x, mu, sd, 4)
    reg = np.diag([0] + [200] * x.shape[1])
    prior = (w @ y + 0.5) / (w.sum() + 1)
    coef = np.zeros((z.shape[1], len(CUTS)))
    coef[0] = np.log(prior / (1 - prior))
    for label, b, tags in zip(CUTS, coef.T, y.T):
        if label in ("J-cut", "L-cut") or tags.sum() < 5:
            continue
        for _ in range(22):
            p = 1 / (1 + np.exp(-np.clip(z @ b, -35, 35)))
            hessian = (z.T * (p * (1 - p) * w)) @ z + reg
            step = np.linalg.solve(hessian, z.T @ (w * (p - tags)) + reg @ b)
            b -= step
            if np.abs(step).max() < 1e-7:
                break
    return {"cut_mu": mu, "cut_sd": sd, "cut_coef": coef}


def fit(d, penalty=64):
    w = weights(d["clip"])
    x = np.column_stack([d["extra"], d["visual"]])
    return dict(
        **fit_visual(d["visual"], normalize(d["relation"]), w, penalty),
        **fit_cuts(x, d["cut"], w),
        cut_to_relation=cut_table(d),
        angles=angle_table(d),
    )


def cross_validate(d):
    folds = d["movie"] % 5
    target = normalize(d["relation"])
    scores = []
    for penalty in (4, 16, 64, 256):
        visual, cut = np.zeros_like(target), np.zeros_like(target)
        for f in range(5):
            train = {k: v[folds != f] for k, v in d.items()}
            test = {k: v[folds == f] for k, v in d.items()}
            visual[folds == f], cut[folds == f] = relations(fit(train, penalty), test)
        for mix in (0, 0.05, 0.10, 0.20, 0.35, 0.50):
            q = combine(visual, cut, True, mix)
            loss = -(target * np.log(q)).sum(1)
            scores.append((np.average(loss, weights=weights(d["clip"])), penalty, mix))
    return min(scores)


if __name__ == "__main__":
    loss, penalty, mix = cross_validate(load("train"))
    print(f"Five movie-grouped folds: penalty={penalty}, cut weight={mix:.0%}, loss={loss:.4f}")
