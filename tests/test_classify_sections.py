"""Tests for separating the layers of the sections of a segmentation.

These need no network, so they run in the default environment.
"""

import contextlib
import io
import unittest

import numpy as np

from nrti_analysis.analysis.classify_sections import (
    deepest_dip,
    find_layers,
    main,
    separate_layer,
)

N = 600
ENERGY = np.arange(N)


def _dips(centres, width=3.0, depth=1.0):
    """An optical depth with Gaussian dips at the given bins."""
    tau = np.zeros(N)
    for centre in centres:
        tau += depth * np.exp(-0.5 * ((ENERGY - centre) / width) ** 2)
    return tau


BASE = _dips([60, 200, 340, 480])  # the shared material
EXTRA = _dips([130, 270, 410], depth=0.3)  # the layer on top


def _noisy(transmission, rng, relative=0.005):
    error = relative * transmission
    return transmission + rng.normal(0.0, 1.0, N) * error, error


class SeparateLayerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_the_layer_on_top_is_recovered(self):
        base, base_error = _noisy(0.9 * np.exp(-BASE), self.rng)
        top, top_error = _noisy(0.8 * np.exp(-1.3 * BASE - EXTRA), self.rng)
        result = separate_layer(top, top_error, base, base_error)
        self.assertAlmostEqual(result["k"], 1.3, delta=0.03)
        self.assertGreater(result["explained"], 0.75)
        self.assertGreater(result["dip"], 20.0)
        # what is left is the extra layer, up to a constant
        left = result["depth"] - np.nanmedian(result["depth"])
        np.testing.assert_allclose(left[[130, 270, 410]], -0.3, atol=0.05)
        np.testing.assert_allclose(left[[60, 200, 340, 480]], 0.0, atol=0.05)

    def test_a_thicker_piece_of_the_same_material_leaves_no_dips(self):
        base, base_error = _noisy(np.exp(-BASE), self.rng)
        top, top_error = _noisy(np.exp(-1.5 * BASE), self.rng)
        result = separate_layer(top, top_error, base, base_error)
        self.assertAlmostEqual(result["k"], 1.5, delta=0.05)
        self.assertLess(result["dip"], 5.0)

    def test_an_unrelated_section_explains_nothing(self):
        base, base_error = _noisy(np.exp(-BASE), self.rng)
        top, top_error = _noisy(np.exp(-_dips([100, 300, 500])), self.rng)
        result = separate_layer(top, top_error, base, base_error)
        self.assertLess(result["explained"], 0.3)

    def test_unusable_bins_are_skipped(self):
        base, base_error = _noisy(np.exp(-BASE), self.rng)
        top, top_error = _noisy(np.exp(-BASE - EXTRA), self.rng)
        top[:20] = np.nan
        base[30:40] = 0.0
        result = separate_layer(top, top_error, base, base_error)
        self.assertTrue(np.all(np.isnan(result["layer"][:20])))
        self.assertTrue(np.all(np.isnan(result["layer"][30:40])))
        self.assertGreater(result["dip"], 20.0)


class FindLayersTests(unittest.TestCase):
    def test_only_the_section_with_a_layer_is_reported(self):
        rng = np.random.default_rng(1)
        rows = [
            _noisy(np.exp(-BASE), rng),  # 0: the base
            _noisy(np.exp(-BASE - EXTRA), rng),  # 1: the base with a layer
            _noisy(np.ones(N), rng),  # 2: open beam
            _noisy(np.exp(-_dips([100, 300, 500])), rng),  # 3: unrelated
        ]
        spectra = np.vstack([r[0] for r in rows])
        errors = np.vstack([r[1] for r in rows])
        open_beam = np.array([False, False, True, False])
        found = find_layers(spectra, errors, open_beam)
        self.assertEqual(sorted(found), [1])
        self.assertEqual(found[1]["base"], 0)


class DeepestDipTests(unittest.TestCase):
    def test_a_dip_is_found_and_a_bump_is_not(self):
        variance = np.full(N, 1.0e-4)
        self.assertGreater(deepest_dip(-EXTRA, variance), 20.0)
        self.assertLess(deepest_dip(+EXTRA, variance), 1.0)

    def test_too_few_bins_gives_zero(self):
        self.assertEqual(deepest_dip(np.zeros(5), np.ones(5)), 0.0)


class CommandLineTests(unittest.TestCase):
    def test_known_elements_need_the_fit(self):
        with (
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit),
        ):
            main(
                [
                    "--segmentation",
                    "a.npz",
                    "--cnn-model",
                    "default",
                    "--known",
                    "Au",
                ]
            )
        self.assertIn("--known needs --fit", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
