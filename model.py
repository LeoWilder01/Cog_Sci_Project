"""Read numerical inputs and estimate spatial relations from frame cues."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
DEG = np.arange(36) * 10
ABS = np.minimum(DEG, 360 - DEG)
RELATIONS = [
    "Same subject, similar view",
    "Same subject, new view",
    "Reciprocal views",
    "Detail and wider view",
    "Interior and exterior",
    "Another part of the scene",
    "Separate locations",
    "Unclear spatial link",
    "View within a screen",
]
CUTS = [
    "Cut on action",
    "Cutaway",
    "Cross-cut",
    "Emphasis/de-emphasis",
    "Match cut",
    "Smash cut",
    "Reaction in/out",
    "L-cut",
    "J-cut",
    "Speaker change",
]


def load(name):
    with np.load(DATA / f"{name}.npz", allow_pickle=False) as f:
        return dict(f)


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def peak(center, width):
    delta = (DEG - np.asarray(center)[..., None] + 180) % 360 - 180
    return normalize(np.exp(-0.5 * (delta / np.asarray(width)[..., None]) ** 2))


def unsigned(p):
    q = p[..., :19].copy()
    q[..., 1:18] += p[..., 35:18:-1]
    return q


def target(angle):
    # A 135-degree rating gives half credit to each neighboring bin.
    return np.maximum(1 - abs(angle[:, None] / 10 - np.arange(19)), 0)


def design(x, mu, sd, limit=3):
    return np.column_stack([np.ones(len(x)), np.clip((x - mu) / sd, -limit, limit)])


def relations(m, data):
    v = data["visual"]
    z = design(v, m["visual_mu"], m["visual_sd"])
    logits = z @ m["visual_coef"] + np.log(m["base"])
    direct = normalize(np.exp(logits - logits.max(1, keepdims=True)))
    x = np.column_stack([data["extra"], v])
    cut = design(x, m["cut_mu"], m["cut_sd"], 4)
    scores = 1 / (1 + np.exp(-np.clip(cut @ m["cut_coef"], -35, 35)))
    via_cut = normalize(scores) @ m["cut_to_relation"]
    return direct, via_cut


def combine(direct, via_cut, adjacent, weight=0.10):
    w = np.broadcast_to(weight * np.asarray(adjacent), len(direct))[:, None]
    return (1 - w) * direct + w * via_cut
