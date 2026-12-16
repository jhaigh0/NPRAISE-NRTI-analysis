"""Tests for finding a run's energy scale from its resonance dips."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.energy_calibration import (
    DEFAULT_SCALES,
    DEFAULT_USED_FLIGHT_PATH,
    describe_calibration,
    element_templates,
    estimate_scale,
    flight_path,
    recorded_energies,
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


# energies in meV, for the tests of the time offset
MEV = CENTRES * 1000.0
# E [meV] = _MASS * (L [m] / t [s]) ** 2
_MASS = 0.5 * 1.67492750056e-27 / 1.602176634e-22


def _dips_mev(positions, depth=2.0, width=0.004):
    """A transmission on :data:`MEV` with Lorentzian dips at the given energies."""
    optical = np.zeros_like(MEV)
    for e in positions:
        x = (np.log(MEV) - np.log(e)) / width
        optical += depth / (1.0 + x * x)
    return np.exp(-optical)


class TimeOffsetTests(unittest.TestCase):
    POSITIONS = np.array([4.9, 15.0, 60.3, 150.0, 400.0]) * 1000.0

    def test_without_an_offset_the_energies_are_scaled(self):
        np.testing.assert_allclose(recorded_energies(MEV, 1.02), 1.02 * MEV)

    def test_an_offset_moves_the_recorded_time_of_flight(self):
        used, true_length, offset = 23.43, 23.2, 1.0e-6
        true_time = true_length * np.sqrt(_MASS / MEV)
        expected = _MASS * (used / (true_time - offset)) ** 2
        found = recorded_energies(MEV, (used / true_length) ** 2, offset, used)
        np.testing.assert_allclose(found, expected, rtol=1e-10)
        # the fast neutrons move most
        ratio = found / MEV
        self.assertGreater(ratio[-1], ratio[0])

    def test_a_rescaled_spectrum_has_its_dips_back_in_place(self):
        scale, offset = 1.01, 1.5e-6
        recorded = _dips_mev(
            recorded_energies(self.POSITIONS, scale, offset, 23.43), width=0.02
        )
        back = rescale(recorded, MEV, scale, offset, 23.43)
        true = _dips_mev(self.POSITIONS, width=0.02)
        ok = np.isfinite(back)
        self.assertLess(np.abs(back[ok] - true[ok]).max(), 0.05)

    def _recorded(self, scale, offset, seed=0):
        rng = np.random.default_rng(seed)
        moved = recorded_energies(
            self.POSITIONS, scale, offset, DEFAULT_USED_FLIGHT_PATH
        )
        spectrum = 0.8 * _dips_mev(moved) + rng.normal(0.0, 0.002, MEV.size)
        return np.clip(spectrum, 1e-4, None), np.full(MEV.size, 0.002)

    def test_the_scale_and_the_offset_are_found(self):
        templates = {"A": _dips_mev(self.POSITIONS), "B": _dips_mev([5.19e3, 30.6e3])}
        for scale, offset in ((1.0, 0.0), (1.012, 1.0e-6), (0.99, -2.2e-6)):
            with self.subTest(scale=scale, offset=offset):
                spectrum, error = self._recorded(scale, offset)
                estimate = estimate_scale(
                    spectrum,
                    error,
                    MEV,
                    templates,
                    fit_time_offset=True,
                )
                self.assertAlmostEqual(estimate.scale, scale, delta=0.001)
                self.assertAlmostEqual(estimate.time_offset, offset, delta=0.15e-6)
                self.assertGreater(estimate.time_offset_error, 0.0)

    def test_a_dip_the_templates_fit_poorly_does_not_move_the_offset(self):
        # the deepest dip is twice as wide as the template's
        scale, offset = 1.005, 1.0e-6
        moved = recorded_energies(
            self.POSITIONS, scale, offset, DEFAULT_USED_FLIGHT_PATH
        )
        rng = np.random.default_rng(3)
        spectrum = 0.8 * _dips_mev(moved[:1], depth=6.0, width=0.008) * _dips_mev(
            moved[1:]
        ) + rng.normal(0.0, 0.002, MEV.size)
        error = np.full(MEV.size, 0.002)
        templates = {"A": _dips_mev(self.POSITIONS)}
        estimate = estimate_scale(
            np.clip(spectrum, 1e-4, None), error, MEV, templates, fit_time_offset=True
        )
        self.assertAlmostEqual(estimate.time_offset, offset, delta=0.2e-6)

    def test_dips_in_a_narrow_range_leave_the_offset_at_zero(self):
        positions = np.array([4.9e3, 6.0e3])
        moved = recorded_energies(positions, 1.01, 1.0e-6, DEFAULT_USED_FLIGHT_PATH)
        spectrum = np.clip(0.8 * _dips_mev(moved), 1e-4, None)
        estimate = estimate_scale(
            spectrum,
            np.full(MEV.size, 0.002),
            MEV,
            {"A": _dips_mev(positions)},
            fit_time_offset=True,
        )
        self.assertEqual(estimate.time_offset, 0.0)

    def test_without_offsets_only_the_scale_is_fitted(self):
        templates = {"A": _dips_mev(self.POSITIONS)}
        spectrum, error = self._recorded(1.012, 0.0)
        estimate = estimate_scale(spectrum, error, MEV, templates)
        self.assertEqual(estimate.time_offset, 0.0)
        self.assertEqual(estimate.time_offset_error, 0.0)
        self.assertAlmostEqual(estimate.scale, 1.012, delta=0.001)

    def test_a_known_offset_is_applied_and_only_the_scale_is_fitted(self):
        templates = {"A": _dips_mev(self.POSITIONS)}
        spectrum, error = self._recorded(1.012, 1.0e-6)
        known = estimate_scale(spectrum, error, MEV, templates, time_offset=1.0e-6)
        ignored = estimate_scale(spectrum, error, MEV, templates)
        self.assertEqual(known.time_offset, 1.0e-6)
        self.assertAlmostEqual(known.scale, 1.012, delta=0.001)
        # without the offset, the scale is pulled to make up for it
        self.assertGreater(abs(ignored.scale - 1.012), abs(known.scale - 1.012))

    def test_the_calibration_in_words(self):
        self.assertEqual(
            describe_calibration(1.0, 0.0, 23.43),
            "energies divided by 1.0000 (flight path 23.430 m)",
        )
        self.assertIn("+1.00 us", describe_calibration(1.0, 1.0e-6, 23.43))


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
