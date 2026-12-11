"""Tests for finding a run's energy scale from its resonance dips."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.energy_calibration import (
    DEFAULT_SCALES,
    DEFAULT_USED_FLIGHT_PATH,
    element_templates,
    estimate_scale,
    flight_path,
    rescale,
    scale_profile,
    scales_for,
    trial_scales,
)

CENTRES = np.geomspace(1.0, 500.0, 1200)


def _dips(positions, depth=2.0, width=0.004):
    """A transmission with Lorentzian dips at the given energies."""
    optical = np.zeros_like(CENTRES)
    for e in positions:
        x = (np.log(CENTRES) - np.log(e)) / width
        optical += depth / (1.0 + x * x)
    return np.exp(-optical)


def _recorded(true, scale, level=0.8, noise=0.002, seed=0):
    """A spectrum recorded on an energy axis off by ``scale``, with noise."""
    rng = np.random.default_rng(seed)
    # a dip at true E is recorded at scale * E
    shifted = np.interp(np.log(CENTRES) - np.log(scale), np.log(CENTRES), true)
    spectrum = level * shifted + rng.normal(0.0, noise, CENTRES.size)
    return np.clip(spectrum, 1e-4, None), np.full(CENTRES.size, noise)


class RescaleTests(unittest.TestCase):
    def test_a_rescaled_spectrum_has_its_dips_back_in_place(self):
        # dips several bins wide, so that interpolating twice keeps them
        true = _dips([5.0, 60.0], width=0.03)
        recorded, _ = _recorded(true, 1.03, level=1.0, noise=0.0)
        back = rescale(recorded, CENTRES, 1.03)
        ok = np.isfinite(back)
        self.assertLess(np.abs(back[ok] - true[ok]).max(), 0.05)
        self.assertEqual(int(np.nanargmin(back)), int(np.argmin(true)))

    def test_energies_outside_the_range_are_nan(self):
        back = rescale(np.ones((2, CENTRES.size)), CENTRES, 1.05)
        self.assertEqual(back.shape, (2, CENTRES.size))
        self.assertTrue(np.isnan(back[0, -1]))
        self.assertTrue(np.isfinite(back[0, 0]))

    def test_the_flight_path_of_a_scale(self):
        self.assertAlmostEqual(flight_path(1.0), DEFAULT_USED_FLIGHT_PATH)
        # energies 3.7 % high mean a flight path 1.8 % shorter
        self.assertAlmostEqual(flight_path(1.0378, 23.43), 23.0, places=1)


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.templates = {
            "A": _dips([4.9, 60.3]),
            "B": _dips([5.19, 16.3, 30.6]),
            "C": _dips([1.46, 3.85, 9.07]),
        }

    def test_the_scale_is_found(self):
        for scale in (0.98, 1.0, 1.021, 1.037):
            with self.subTest(scale=scale):
                spectrum, error = _recorded(self.templates["A"], scale)
                estimate = estimate_scale(spectrum, error, CENTRES, self.templates)
                self.assertAlmostEqual(estimate.scale, scale, delta=0.001)

    def test_the_best_template_is_the_true_element(self):
        spectrum, error = _recorded(self.templates["B"], 1.02)
        profile, which = scale_profile(
            spectrum, error, CENTRES, self.templates, np.linspace(0.97, 1.07, 101)
        )
        self.assertEqual(which[int(np.argmin(profile))], "B")

    def test_the_sections_share_one_scale(self):
        a, ea = _recorded(self.templates["A"], 1.025, seed=1)
        c, ec = _recorded(self.templates["C"], 1.025, seed=2)
        flat = np.full(CENTRES.size, 0.9)
        estimate = estimate_scale(
            np.vstack([a, c, flat]),
            np.vstack([ea, ec, ea]),
            CENTRES,
            self.templates,
            skip=[False, False, True],
        )
        self.assertAlmostEqual(estimate.scale, 1.025, delta=0.001)
        self.assertEqual([s["section"] for s in estimate.sections], [0, 1])
        self.assertGreater(estimate.error, 0.0)

    def test_a_smooth_slope_does_not_move_the_scale(self):
        spectrum, error = _recorded(self.templates["A"], 1.03)
        spectrum = spectrum * (0.7 + 0.1 * np.log(CENTRES) / np.log(500.0))
        estimate = estimate_scale(spectrum, error, CENTRES, self.templates)
        self.assertAlmostEqual(estimate.scale, 1.03, delta=0.001)

    def test_nothing_to_fit_raises(self):
        with self.assertRaises(ValueError):
            estimate_scale(
                np.ones((1, CENTRES.size)),
                np.ones((1, CENTRES.size)),
                CENTRES,
                self.templates,
                skip=[True],
            )
        with self.assertRaises(ValueError):
            scale_profile(np.ones(CENTRES.size), np.ones(CENTRES.size), CENTRES, {})


class ScaleRangeTests(unittest.TestCase):
    def test_the_range_covers_the_flight_paths(self):
        scales = scales_for((23.0, 23.5), used=23.43)
        self.assertAlmostEqual(scales[0], (23.43 / 23.5) ** 2, places=6)
        self.assertGreaterEqual(scales[-1], (23.43 / 23.0) ** 2 - 2.5e-4)
        self.assertTrue(np.all(np.diff(scales) > 0))

    def test_by_default_the_scales_do_not_depend_on_the_flight_path(self):
        np.testing.assert_array_equal(trial_scales(23.43), DEFAULT_SCALES)
        np.testing.assert_array_equal(trial_scales(10.0), DEFAULT_SCALES)
        self.assertAlmostEqual(DEFAULT_SCALES[0], 0.94)
        self.assertAlmostEqual(DEFAULT_SCALES[-1], 1.06)

    def test_a_range_of_flight_paths_can_be_given(self):
        np.testing.assert_allclose(
            trial_scales(23.43, (23.0, 23.5)), scales_for((23.0, 23.5), used=23.43)
        )

    def test_a_narrow_range_keeps_out_a_false_match(self):
        # B's dips lined up with A's need a scale of 5.19 / 4.9 = 1.059,
        # far outside a plausible flight path
        spectrum, error = _recorded(_dips([5.19, 63.9]), 1.0)
        templates = {"A": _dips([4.9, 60.3])}
        wide = estimate_scale(
            spectrum, error, CENTRES, templates, scales=np.linspace(0.94, 1.08, 281)
        )
        narrow = estimate_scale(
            spectrum,
            error,
            CENTRES,
            templates,
            scales=scales_for((22.8, 23.7), used=23.43),
        )
        self.assertAlmostEqual(wide.scale, 5.19 / 4.9, delta=0.003)
        self.assertLess(narrow.scale, 1.06)


class TemplateTests(unittest.TestCase):
    def test_each_element_gets_several_thicknesses(self):
        from nrti_analysis.analysis.synthesize import SyntheticGenerator
        from tests.test_synthesize import _make_dictionary

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dictionary.npz"
            _make_dictionary(path)
            generator = SyntheticGenerator.from_dictionary(path)
        templates = element_templates(generator, ["Ag", "Au"], n_densities=3)
        self.assertEqual(sum(k.startswith("Ag@") for k in templates), 3)
        self.assertEqual(sum(k.startswith("Au@") for k in templates), 3)
        for value in templates.values():
            self.assertEqual(value.shape, generator.centres.shape)


if __name__ == "__main__":
    unittest.main()
