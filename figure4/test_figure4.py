"""Unit and analytic tests for reproduce_figure4.py.  Run: python -m unittest -v"""

import unittest

import numpy as np

import reproduce_figure4 as r4


class ToyModels(unittest.TestCase):
    def test_sickness_table(self):
        rows = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 0]])
        np.testing.assert_array_equal(r4.sickness_score(rows), [0, 5, 5, 2])

    def test_max_profit(self):
        self.assertEqual(r4.max_profit(r4.MAX_SCORES)[0], 5.0)


class Shapley(unittest.TestCase):
    def test_hand_derived_values(self):
        # Fever: 1/2 [(5 - 0) + (2 - 5)] = 1.  Man 1: 1/2 [5 + (5 - 4)] = 3.
        np.testing.assert_allclose(r4.exact_shapley(r4.sickness_game()), [1, 1, 0])
        np.testing.assert_allclose(r4.exact_shapley(r4.max_game()), [3, 2, 0])

    def test_local_accuracy_on_random_max_games(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            x, ref = rng.random(6), rng.random(6)
            game = r4.Game("t", list("abcdef"), r4.max_profit, x, ref)
            phi = r4.exact_shapley(game)
            self.assertAlmostEqual(phi.sum(), x.max() - ref.max())

    def test_max_shap_matches_enumeration(self):
        rng = np.random.default_rng(1)
        for m in (2, 3, 6, 9):
            for _ in range(25):
                x = rng.integers(0, 6, m).astype(float)  # ties included on purpose
                ref = rng.integers(0, 6, m).astype(float)
                game = r4.Game("t", [str(i) for i in range(m)], r4.max_profit, x, ref)
                np.testing.assert_allclose(r4.max_shap(x, ref), r4.exact_shapley(game), atol=1e-10)

    def test_official_kernel_shap_is_exact_for_three_features(self):
        for game in (r4.sickness_game(), r4.max_game()):
            phi, base = r4.kernel_shap_official(game)
            np.testing.assert_allclose(phi, r4.exact_shapley(game), atol=1e-8)
            self.assertAlmostEqual(base, r4.max_profit(game.reference)[0]
                                   if game.name == "B" else 0.0)


class Baselines(unittest.TestCase):
    def test_original_deeplift_routes_everything_to_argmax(self):
        np.testing.assert_allclose(r4.original_deeplift_max(r4.MAX_SCORES, np.zeros(3)), [5, 0, 0])

    def test_wide_kernel_lime_equals_banzhaf(self):
        three = r4.max_game(np.array([5.0, 4.0, 3.0]))
        coef, _ = r4.lime_population(three, width=1e4)
        np.testing.assert_allclose(coef, r4.banzhaf(three), atol=1e-6)
        self.assertFalse(np.allclose(r4.banzhaf(three), r4.exact_shapley(three)))

    def test_official_lime_converges_to_population_limit(self):
        game = r4.sickness_game()
        target, _ = r4.lime_population(game, 0.25)
        runs = np.array([r4.lime_official(game, 5000, s)[0] for s in range(10)])
        np.testing.assert_allclose(runs.mean(axis=0), target, atol=0.05)


if __name__ == "__main__":
    unittest.main()
