import unittest
from itertools import product

import numpy as np
from numpy.testing import assert_allclose

from bayes import background_likelihood, joint_prior, posterior, predict
from demo import example
from model import load, normalize, unsigned
from sequence import consistency, dropped_batch, endpoint_batch, shared
from train import fit


class Checks(unittest.TestCase):
    def test_probabilities(self):
        m = fit(load("train"))
        d = example()
        p = predict(m, d, d["j"] == d["i"] + 1)
        self.assertEqual(p.shape, (6, 36))
        for x in (m["cut_to_relation"], m["angles"], p, unsigned(p)):
            self.assertTrue((x >= 0).all())
            assert_allclose(x.sum(1), 1)

    def test_neutral_evidence(self):
        d = example()
        m = fit(load("train"))
        prior = joint_prior(np.full((6, 9), 1 / 9), m["angles"])
        updated = posterior(prior, background_likelihood(d))
        missing = d["points"] == 0
        assert_allclose(updated[missing], prior[missing])
        self.assertFalse(np.allclose(updated[~missing], prior[~missing]))
        assert_allclose(updated.sum(axis=(1, 2)), 1)

    def test_wraparound(self):
        turns = np.eye(36)
        # 350 + 30 gives 20 degrees.
        assert_allclose(consistency(turns[35], turns[3], turns[2], tolerance=0), 1)
        assert_allclose(consistency(turns[35], turns[3], turns[5], tolerance=20), 0)

    def test_uniform(self):
        p = np.ones(36) / 36
        assert_allclose(consistency(p, p, p), 5 / 36)

    def test_exact(self):
        p, q, r = normalize(np.random.default_rng(7).random((3, 36)))
        brute = sum(
            p[a] * q[b] * r[c]
            for a, b, c in product(range(36), repeat=3)
            if abs((a + b - c + 18) % 36 - 18) <= 2
        )
        assert_allclose(consistency(p, q, r), brute)

    def test_sequence(self):
        ab, ac, ad, bc, bd, cd = normalize(np.random.default_rng(9).random((6, 1, 36)))
        edges = dict(
            zip(["AB", "AC", "AD", "BC", "BD", "CD"], [x[0] for x in (ab, ac, ad, bc, bd, cd)])
        )
        assert_allclose(endpoint_batch(ab, ac, ad, bc, bd, cd)[0], shared(edges, "ABCD"))
        assert_allclose(dropped_batch(ac, ad, cd)[0], shared(edges, "ACD"))


if __name__ == "__main__":
    unittest.main()
