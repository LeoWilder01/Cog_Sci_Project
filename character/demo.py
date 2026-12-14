"""Separate character study. All option ratings were fixed before this calculation."""

import json
from itertools import product
from pathlib import Path

import numpy as np

folder = Path(__file__).parent
case = json.loads((folder / "case.json").read_text())
settings = case["settings"]
levels = np.array(list(product(range(3), repeat=len(case["axes"]))))
profiles = np.array(case["axis_values"])[levels]
states = np.array(list(product(range(2), range(2), range(3))))


def joint_prior():
    prior, transition = np.ones(1), np.ones((1, 1))
    for k in ("controlled", "fear", "goal"):
        p = np.array(case["state_prior"][k])
        stay = case["stay"][k]
        transition = np.kron(transition, stay * np.eye(len(p)) + (1 - stay) * p)
        prior = np.kron(prior, p)
    return np.outer(np.array(case["axis_prior"])[levels].prod(1), prior), transition


def likelihood(options):
    """P(action | preferences, temporary state) under a softmax choice rule."""
    f = np.array([o["features"] for o in options])
    delta = np.array([o["controlled_delta"] for o in options])
    threat = np.array([o["threat"] for o in options])
    control, fear, goal = states.T
    features = f + control[:, None, None] * delta
    utility = np.einsum("pd,skd->psk", profiles, features)
    bonus = np.stack([f[:, 2:5] @ [0.4, 0.3, 0.3], f[:, 0], (f[:, 1] + f[:, 5]) / 2])
    utility += settings["goal_strength"] * bonus[goal]
    utility -= settings["fear_threat_strength"] * fear[:, None] * threat
    x = np.exp(settings["beta"] * (utility - utility.max(2, keepdims=True)))
    lapse = settings["lapse"]
    return (1 - lapse) * x / x.sum(2, keepdims=True) + lapse / len(options)


def condition(joint, transition, event):
    f = event["context_factors"]
    cue = np.array(f["goal"])[states[:, 2]]
    for i, key in enumerate(("controlled", "fear")):
        cue *= np.where(states[:, i], f[key], 1 - f[key])
    p = (joint @ transition) * cue
    return p / p.sum()


def update(prior, likelihood_of_choice):
    weights = prior * likelihood_of_choice
    return weights / weights.sum()


def main():
    answers = json.loads((folder / "answers.json").read_text())
    start, transition = joint_prior()
    joint = start
    print("Truman | most likely choice, probability with and without early choices")
    for e in case["events"]:
        options = e["options"]
        prior = condition(joint, transition, e)
        actions = likelihood(options)
        if e["split"] == "train":
            k = [o["id"] for o in options].index(answers[e["id"]])
            joint = update(prior, actions[:, :, k])
            continue

        pred = np.einsum("ps,psk->k", prior, actions)
        base = np.einsum("ps,psk->k", condition(start, transition, e), actions)
        k = pred.argmax()
        print(
            e["id"],
            options[k]["text"],
            f"{pred[k]:.1%} vs {base[k]:.1%}",
            "same winner" if base.argmax() == k else "changed winner",
            "match" if options[k]["id"] == answers[e["id"]] else "miss",
        )


if __name__ == "__main__":
    main()
