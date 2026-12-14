"""Separate an independent three-shot check from inference with shared headings."""

from itertools import combinations

import numpy as np

from model import ABS


def consistency(ab, bc, ac, tolerance=20):
    """Probability that the signed turns close, before fitting a common layout."""
    if not 0 <= tolerance <= 180:
        raise ValueError("Choose a tolerance from 0 to 180 degrees")
    # Add the two turns through B, wrapping at 360 degrees.
    via_b = sum(ab[..., i, None] * np.roll(bc, i, axis=-1) for i in range(36))
    # For each possible total turn, count the AC mass within tolerance.
    nearby = sum(np.roll(ac, j, axis=-1) for j in np.flatnonzero(ABS <= tolerance))
    return (via_b * nearby).sum(axis=-1)


def shared(pairs, order, query="AD"):
    """Exact marginal for any pair of shots in a three- or four-shot sequence."""
    grid = np.indices((36,) * (len(order) - 1), dtype=np.int16)
    heading = dict(zip(order, [0, *grid]))
    weight = np.ones(grid.shape[1:])
    for a, b in combinations(order, 2):
        turn = (heading[b] - heading[a]) % 36
        weight *= pairs[a + b][turn]
    a, b = query
    bins = ((heading[b] - heading[a]) % 36).ravel()
    return np.bincount(bins, weights=weight.ravel(), minlength=36) / weight.sum()


def entropy(p):
    return -(p * np.log2(np.maximum(p, 1e-300))).sum(axis=-1)


def endpoint_batch(ab, ac, ad, bc, bd, cd):
    """Same sum as shared(), evaluated in batches for all A-D windows."""
    # For each D, multiply two length-36 vectors over B and C through the BC matrix.
    turn = (np.arange(36)[None, :] - np.arange(36)[:, None]) % 36
    b = ab[:, :, None] * bd[:, turn]
    c = ac[:, :, None] * cd[:, turn]
    out = ad * ((bc[:, turn] @ c) * b).sum(axis=1)
    return out / out.sum(axis=1, keepdims=True)


def dropped_batch(ac, ad, cd):
    turn = (np.arange(36)[None, :] - np.arange(36)[:, None]) % 36
    out = ad * (ac[:, :, None] * cd[:, turn]).sum(axis=1)
    return out / out.sum(axis=1, keepdims=True)
