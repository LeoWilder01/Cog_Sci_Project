"""Run all held-out comparisons. The training split stays fixed."""

from itertools import combinations

import numpy as np

from bayes import background_likelihood, joint_prior, posterior, predict
from model import (
    ABS,
    CUTS,
    RELATIONS,
    combine,
    load,
    normalize,
    peak,
    relations,
    target,
    unsigned,
)
from sequence import consistency, dropped_batch, endpoint_batch, entropy, shared
from train import fit


def clip_means(values, clips):
    return np.array([values[clips == c].mean(axis=0) for c in np.unique(clips)])


def relation_losses(m, d):
    direct, cut = relations(m, d)
    given = normalize(d["cut"]) @ m["cut_to_relation"]
    likelihood = background_likelihood(d)

    def with_background(probabilities):
        prior = joint_prior(probabilities, m["angles"])
        return posterior(prior, likelihood).sum(axis=2)

    estimates = {
        "Predicted cut": cut,
        "Given cut": given,
        "Frames": with_background(direct),
        "Frames + predicted cut": with_background(combine(direct, cut, True)),
    }
    y = normalize(d["relation"])
    return {k: clip_means(-(y * np.log(q)).sum(1), d["clip"]).mean() for k, q in estimates.items()}


def index_pairs(d):
    return {(c, i, j): k for k, (c, i, j) in enumerate(zip(d["clip"], d["i"], d["j"]))}


def windows(data, size):
    """Look up each pair once, in the order AB, AC, AD, BC, BD, CD."""
    index = index_pairs(data)
    starts = [(c, i) for c, i, j in index if j - i == size - 1]
    clips = np.array([c for c, _ in starts])
    edges = [
        np.array([index[c, i + u, i + v] for c, i in starts])
        for u, v in combinations(range(size), 2)
    ]
    return clips, edges


def match_objects(m, data, p):
    same_view = normalize(m["angles"][0] * background_likelihood(data)[:, 0, :])
    w = data["overlap"][:, None]
    return (1 - w) * p + w * same_view


def add_priors(p, data):
    """Adjust turn direction, repeated views and the preference for room axes."""
    q = p.copy()
    k = np.arange(1, 18)
    odds = 3.0 ** data["turn"][:, None]
    mass = p[:, k] + p[:, -k]
    q[:, k] = mass * p[:, k] * odds / (p[:, k] * odds + p[:, -k])
    q[:, -k] = mass - q[:, k]

    reuse = 1 + 4 * data["repeat"][:, None] * np.exp(-0.5 * (ABS / 15) ** 2)
    axis = (peak(0, 20) + peak(180, 20)) / 2
    perpendicular = (2 * axis + peak(90, 20) + peak(-90, 20)) / 4
    room = 0.8 / 36 + 0.1 * axis + 0.1 * perpendicular
    return normalize(q * reuse * room)


def variants(m, d):
    original = predict(m, d, d["j"] == d["i"] + 1)
    matched = match_objects(m, d, original)
    return original, matched, add_priors(matched, d)


def angle_losses(m, d):
    base, matched, extended = variants(m, d)
    index = index_pairs(d)
    last = {c: d["j"][d["clip"] == c].max() for c in np.unique(d["clip"])}
    valid = d["angle"] >= 0
    four = []
    for c, i in zip(d["clip"][valid], d["i"][valid]):
        start = min(i // 3 * 3, last[c] - 3)
        edges = {
            a + b: base[index[c, start + u, start + v]]
            for u, a in enumerate("ABCD")
            for v, b in enumerate("ABCD")
            if u < v
        }
        pair = "ABCD"[i - start : i - start + 2]
        four.append(shared(edges, "ABCD", pair))
    y = target(d["angle"][valid])

    def score(p):
        loss = -(y * np.log(unsigned(p))).sum(1)
        return clip_means(loss, d["clip"][valid]).mean()

    return [score(x) for x in (base[valid], np.array(four), matched[valid], extended[valid])]


def triangle_scores(d, predictions):
    clips, (ab, ac, bc) = windows(d, 3)
    rows = []
    for t in range(0, 41, 10):
        scores = [
            clip_means(consistency(p[ab], p[bc], p[ac], t), clips).mean() for p in predictions
        ]
        rows.append([(1 + 2 * (t // 10)) / 36, *scores])
    return np.array(rows)


def deletion(m, d, p):
    clips, (ab, ac, ad, bc, bd, cd) = windows(d, 4)
    # A and C are now adjacent. D has not moved in the edit.
    new_ac = predict(m, {k: v[ac] for k, v in d.items()}, True)
    after = entropy(dropped_batch(new_ac, p[ad], p[cd]))
    before = []
    for start in range(0, len(clips), 128):
        part = slice(start, start + 128)
        edges = [p[k[part]] for k in (ab, ac, ad, bc, bd, cd)]
        before.extend(entropy(endpoint_batch(*edges)))
    match = (d["points"][[ab, bc, bd]] >= 8).any(axis=0)
    return clips, np.array(before), after, match


def main():
    train = load("train")
    model = fit(train)
    for label, names in [("relation", RELATIONS), ("cut", CUTS)]:
        for name, count in zip(names, train[label].sum(0)):
            print(f"{name:32} {count:3}   {count / len(train[label]):5.1%}")
    print("Unsigned training ratings (0 to 180 in steps of 15)")
    print([int((train["angle"] == a).sum()) for a in range(0, 181, 15)])

    print("\nRelation loss, 211 pairs")
    for name, value in relation_losses(model, load("test")).items():
        print(f"{name:26} {value:.4f}")
    print("\nAngle loss, 428 pairs")
    for name, value in zip(
        ["Pair", "Four shots", "Pair + links", "Pair + links + priors"],
        angle_losses(model, load("angles")),
    ):
        print(f"{name:26} {value:.4f}")

    d = load("sequences")
    predictions = variants(model, d)
    print("\nConsistency, 3,329 triples")
    print("Degrees   Uniform      Pair    +links   +priors")
    for i, row in enumerate(triangle_scores(d, predictions)):
        print(f"{10 * i:7d} " + "".join(f"{x:10.2%}" for x in row))

    ids, before, after, match = deletion(model, d, predictions[0])
    shift = after - before
    print("\nDeletion, 100 clips. Positive means higher entropy after deletion.")
    print(f"Mean bits: {clip_means(before, ids).mean():.4f} -> {clip_means(after, ids).mean():.4f}")
    print(f"Clips with higher entropy: {(clip_means(shift, ids) > 0).sum()}")
    print("Group        Windows   Increase   Mean bits")
    for name, mask in [("All", ids >= 0), ("Matched", match), ("Unmatched", ~match)]:
        delta = clip_means(shift[mask], ids[mask]).mean()
        print(f"{name:12} {mask.sum():7} {(shift[mask] > 0).mean():10.1%} {delta:+11.4f}")


if __name__ == "__main__":
    main()
