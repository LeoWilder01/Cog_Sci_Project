"""Infer spatial relation and viewing angle from a pair of shots."""

import numpy as np

from model import RELATIONS, combine, peak, relations


def joint_prior(relation_probs, angles_given_relation):
    """P(relation, angle | frame cues), before using the background match."""
    return relation_probs[:, :, None] * angles_given_relation


def background_likelihood(data):
    """Relative likelihood of the observed background shift. One is neutral."""
    matched = data["points"] >= 8
    likelihood = np.ones((len(matched), len(RELATIONS), 36))
    signal = peak(data["yaw"][matched], data["sd"][matched])
    # Only the first four relations use this cue. Allow 25% uniform noise.
    likelihood[matched, :4, :] = 0.25 + 0.75 * 36 * signal[:, None, :]
    return likelihood


def posterior(prior, likelihood):
    """Normalize jointly over all relations and angles for each pair."""
    weights = prior * likelihood
    return weights / weights.sum(axis=(1, 2), keepdims=True)


def predict(model, data, adjacent):
    direct, via_cut = relations(model, data)
    relation_probs = combine(direct, via_cut, adjacent)
    prior = joint_prior(relation_probs, model["angles"])
    joint = posterior(prior, background_likelihood(data))
    return joint.sum(axis=1)  # Sum out the relation to get 36 angle probabilities.
