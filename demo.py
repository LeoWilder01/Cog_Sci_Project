"""Follow four shots from The Pink Panther. Run with --gen for the Julia check."""

import json
import sys
from itertools import combinations
from pathlib import Path

from bayes import background_likelihood, joint_prior, posterior, predict
from model import ABS, combine, load, relations
from sequence import consistency, entropy, shared
from train import fit


def example():
    shots = load("angles")
    mask = (shots["clip"] == 4) & (shots["i"] >= 6) & (shots["j"] < 10)
    return {k: v[mask] for k, v in shots.items()}


def main():
    model = fit(load("train"))
    shots = example()
    names = ["ABCD"[i - 6] + "ABCD"[j - 6] for i, j in zip(shots["i"], shots["j"])]
    adjacent = shots["j"] == shots["i"] + 1
    relation_probs = combine(*relations(model, shots), adjacent)
    prior = joint_prior(relation_probs, model["angles"])
    likelihood = background_likelihood(shots)
    updated = posterior(prior, likelihood)
    before = prior.sum(axis=1)
    after = updated.sum(axis=1)
    edges = dict(zip(names, after))

    print("The Pink Panther | probability of a turn within 20 degrees of zero")
    print("Pair    Matched points    Prior    Posterior")
    small = ABS <= 20
    for i, pair in enumerate(names):
        print(
            f"{pair} {shots['points'][i]:14} {before[i, small].sum():10.1%}"
            f" {after[i, small].sum():11.1%}"
        )

    print("\nThree-shot consistency within 20 degrees (uniform 13.89%)")
    scores = {}
    for a, b, c in combinations("ABCD", 3):
        value = consistency(edges[a + b], edges[b + c], edges[a + c])
        scores[a + b + c] = float(value)
        print(f"{a + b + c}  {value:.2%}")

    # After deleting B, AC becomes a cut and gets a new prediction.
    edited = edges.copy()
    ac = {key: values[[names.index("AC")]] for key, values in shots.items()}
    edited["AC"] = predict(model, ac, adjacent=True)[0]
    print("\nUncertainty about D relative to A")
    for order, pairs in [("ABCD", edges), ("ACD", edited)]:
        print(f"{order:5} {entropy(shared(pairs, order)):.3f} bits")

    if "--gen" in sys.argv:
        data = {"edges": {k: v.tolist() for k, v in edges.items()}, "exact": scores}
        Path(__file__).with_name("gen").joinpath("input.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
