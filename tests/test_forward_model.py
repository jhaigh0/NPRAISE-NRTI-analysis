"""Tests for the forward model of a transmission measurement."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d

from nrti_analysis.analysis.fit_endf import _broaden_with_sigmas, _resolution_blocks
from nrti_analysis.analysis.forward_model import (
    doppler_broaden,
    instrument_resolution,
    log_step,
    resolve_transmission,
    transmission,
)

ENERGIES = np.geomspace(1.0, 500.0, 20000)


class LogStepTests(unittest.TestCase):
    def test_the_step_of_a_log_grid(self):
        self.assertAlmostEqual(
            log_step(ENERGIES), np.log(ENERGIES[1] / ENERGIES[0]), places=12
        )

    def test_a_linear_grid_raises(self):
        with self.assertRaises(ValueError):
            log_step(np.linspace(1.0, 500.0, 100))


class BroadeningBlockTests(unittest.TestCase):
    """The variable-width smoothing must not break at the block boundaries."""

    def test_a_dip_on_a_block_boundary_keeps_its_area(self):
        widths = instrument_resolution(ENERGIES)
        step = log_step(ENERGIES)
        starts = _resolution_blocks(widths / step)
        self.assertGreater(starts.size, 1)
        boundary = int(starts[1])
        values = np.ones_like(ENERGIES)
        values[boundary - 2 : boundary + 2] = 0.0
        broadened = _broaden_with_sigmas(values, widths, step)
        reference = gaussian_filter1d(values, widths[boundary] / step, mode="nearest")
        window = slice(boundary - 300, boundary + 300)
        self.assertAlmostEqual(
            float(np.sum(1.0 - broadened[window])),
            float(np.sum(1.0 - reference[window])),
            delta=0.05,
        )


class ResolutionTests(unittest.TestCase):
    def test_the_resolution_grows_with_the_energy(self):
        widths = instrument_resolution(ENERGIES)
        self.assertTrue(np.all(np.diff(widths) >= 0.0))

    def test_the_detector_adds_in_quadrature(self):
        bare = instrument_resolution(ENERGIES, detector_width=0.0)
        with_detector = instrument_resolution(ENERGIES, detector_width=0.01)
        np.testing.assert_allclose(with_detector**2 - bare**2, 1.0e-4, rtol=1.0e-9)

    def test_doppler_keeps_the_area_of_a_resonance(self):
        section = 1.0 + 1000.0 / (1.0 + ((ENERGIES - 60.0) / 0.01) ** 2)
        broadened = doppler_broaden(section, ENERGIES, 197.0, 293.6)
        self.assertLess(broadened.max(), section.max())
        weights = ENERGIES * log_step(ENERGIES)
        self.assertAlmostEqual(
            float(np.sum(broadened * weights)) / float(np.sum(section * weights)),
            1.0,
            places=3,
        )

    def test_doppler_does_nothing_at_zero_kelvin(self):
        section = np.linspace(1.0, 2.0, ENERGIES.size)
        np.testing.assert_array_equal(
            doppler_broaden(section, ENERGIES, 197.0, 0.0), section
        )


class TransmissionTests(unittest.TestCase):
    def setUp(self):
        self.section = 1.0e4 / (1.0 + ((ENERGIES - 60.0) / 0.05) ** 2)
        self.resolution = instrument_resolution(ENERGIES)
        self.centres = np.geomspace(1.1, 450.0, 300)

    def test_an_empty_sample_transmits_everything(self):
        result = transmission(
            np.zeros_like(ENERGIES), ENERGIES, self.resolution, self.centres
        )
        np.testing.assert_allclose(result, 1.0)

    def test_a_thin_sample_matches_the_smoothed_cross_section(self):
        density = 1.0e-7
        resolved = transmission(
            density * self.section, ENERGIES, self.resolution, self.centres
        )
        smoothed = _broaden_with_sigmas(
            self.section, self.resolution, log_step(ENERGIES)
        )
        expected = np.exp(-density * np.interp(self.centres, ENERGIES, smoothed))
        np.testing.assert_allclose(resolved, expected, atol=1.0e-6)

    def test_a_thick_dip_does_not_go_to_zero(self):
        # an optical depth of ten at the peak of a resonance much
        # narrower than the resolution: the smoothed cross-section puts
        # the dip at the bottom, but most of the neutrons in that bin
        # have energies where the sample is thin
        density = 1.0e-3
        resolved = transmission(
            density * self.section, ENERGIES, self.resolution, self.centres
        )
        smoothed = _broaden_with_sigmas(
            self.section, self.resolution, log_step(ENERGIES)
        )
        smoothed_first = np.exp(-density * np.interp(self.centres, ENERGIES, smoothed))
        self.assertGreater(resolved.min(), smoothed_first.min() + 0.05)

    def test_rows_are_resolved_independently(self):
        depths = np.stack([1.0e-5 * self.section, 1.0e-3 * self.section])
        together = resolve_transmission(
            np.exp(-depths), ENERGIES, self.resolution, self.centres
        )
        for row, depth in zip(together, depths):
            np.testing.assert_allclose(
                row, transmission(depth, ENERGIES, self.resolution, self.centres)
            )


if __name__ == "__main__":
    unittest.main()
