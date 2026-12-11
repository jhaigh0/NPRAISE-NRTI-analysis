"""Tests for the fixed fine grid the ENDF cross-sections are evaluated on."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from nrti_analysis.endf_data import templates as template_module
from nrti_analysis.endf_data.local_endf import find_database_root
from nrti_analysis.endf_data.templates import (
    FINE_LOG_STEP,
    FINE_MARGIN,
    build_fine_templates,
    fine_grid,
)

try:
    DATABASE_ROOT = find_database_root()
except FileNotFoundError:
    DATABASE_ROOT = None


def _centres(low_ev, high_ev, n):
    edges = np.geomspace(low_ev, high_ev, n + 1)
    return np.sqrt(edges[1:] * edges[:-1])


class FineGridTests(unittest.TestCase):
    def test_the_points_are_whole_steps_in_log_energy(self):
        grid = fine_grid(1.0, 500.0)
        steps = np.log(grid) / FINE_LOG_STEP
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-6)
        self.assertLessEqual(grid[0], 1.0)
        self.assertGreaterEqual(grid[-1], 500.0)

    def test_two_ranges_share_their_points(self):
        wide = fine_grid(0.5, 1000.0)
        narrow = fine_grid(2.0, 300.0)
        np.testing.assert_array_equal(np.intersect1d(wide, narrow), narrow)

    def test_a_bad_range_is_refused(self):
        with self.assertRaises(ValueError):
            fine_grid(10.0, 1.0)
        with self.assertRaises(ValueError):
            fine_grid(0.0, 1.0)


@unittest.skipIf(DATABASE_ROOT is None, "ENDF/B-VIII.0 database not available")
class BinningTests(unittest.TestCase):
    """Templates for two binnings of a run come from one evaluation."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)

    def _build(self, centres):
        return build_fine_templates(["Au"], centres, cache_dir=self.cache)

    def test_a_new_binning_reuses_the_cross_sections(self):
        fine = self._build(_centres(1.0, 500.0, 1246))
        calls = mock.Mock(wraps=template_module.natural_cross_section)
        with mock.patch.object(template_module, "natural_cross_section", calls):
            coarse = self._build(_centres(2.0, 300.0, 400))
        calls.assert_not_called()
        # the same points carry the same cross-section
        shared, a, b = np.intersect1d(
            fine.energies, coarse.energies, return_indices=True
        )
        self.assertGreater(shared.size, 1000)
        np.testing.assert_array_equal(
            fine["Au"].cross_section[a], coarse["Au"].cross_section[b]
        )

    def test_the_templates_cover_the_run_with_a_margin(self):
        centres = _centres(2.0, 300.0, 400)
        built = self._build(centres)
        self.assertLessEqual(built.energies[0], centres[0] / (1 + FINE_MARGIN))
        self.assertGreaterEqual(built.energies[-1], centres[-1] * (1 + FINE_MARGIN))
        np.testing.assert_array_equal(built.measurement_energies, centres)
        resonances = built["Au"].resonance_energies
        self.assertTrue(
            np.all(
                (resonances >= built.energies[0]) & (resonances <= built.energies[-1])
            )
        )
        self.assertIn(4.9, np.round(resonances, 1))

    def test_a_refinement_keeps_the_old_grid(self):
        centres = _centres(1.0, 10.0, 50)
        built = build_fine_templates(
            ["Au"], centres, refinement=4, cache_dir=self.cache
        )
        self.assertEqual(built.energies.size, 200)
        self.assertAlmostEqual(built.energies[0], centres[0])


@unittest.skipIf(DATABASE_ROOT is None, "ENDF/B-VIII.0 database not available")
class GridTemplatesTests(unittest.TestCase):
    """The fit's templates are made on the run's own bins."""

    def test_the_templates_follow_the_bins_and_are_built_once_per_grid(self):
        from nrti_analysis.analysis import energy_calibration
        from nrti_analysis.analysis.energy_calibration import GridTemplates

        edges = np.geomspace(1000.0, 500000.0, 301)  # meV
        templates_of = GridTemplates(["Au"])
        built = mock.Mock(wraps=energy_calibration.candidate_templates)
        with mock.patch.object(energy_calibration, "candidate_templates", built):
            templates, generator = templates_of(edges)
            templates_of(edges.copy())
        built.assert_called_once()
        self.assertTrue(templates)
        for transmission in templates.values():
            self.assertEqual(transmission.shape, (300,))
        # the bins' width is part of the resolution
        self.assertAlmostEqual(
            generator.config.rebin_width, np.log(edges[1] / edges[0]), places=9
        )

    def test_isotopes_share_the_grid_of_the_elements(self):
        centres = _centres(1.0, 500.0, 300)
        built = build_fine_templates(["Ag", "Ag-107", "Ag-109"], centres)
        self.assertEqual(list(built.templates), ["Ag"])
        self.assertEqual(sorted(built.isotope_templates), ["Ag-107", "Ag-109"])
        for template in built.isotope_templates.values():
            np.testing.assert_array_equal(template.energies, built.energies)
        # the natural element is its isotopes, weighted by their abundance
        natural = (
            0.51839 * built.isotope_templates["Ag-107"].cross_section
            + 0.48161 * built.isotope_templates["Ag-109"].cross_section
        )
        np.testing.assert_allclose(
            built.templates["Ag"].cross_section, natural, rtol=1e-3
        )

    def test_isotopes_can_be_candidates(self):
        from nrti_analysis.analysis.energy_calibration import candidate_templates

        edges = np.geomspace(1000.0, 500000.0, 301)
        templates, _ = candidate_templates(edges, ["Ag-107", "Ag-109"])
        self.assertEqual({key.split("@")[0] for key in templates}, {"Ag-107", "Ag-109"})

    def test_the_templates_have_the_runs_flight_path_and_instrument(self):
        from nrti_analysis.analysis.energy_calibration import GridTemplates
        from nrti_analysis.instrument import NGEM

        edges = np.geomspace(1000.0, 500000.0, 301)
        templates_of = GridTemplates(["Au"])
        _, generator = templates_of(edges, flight_path=22.0)
        self.assertEqual(generator.config.flight_path, 22.0)
        self.assertEqual(generator.config.detector_width, NGEM.detector_width)
        # another flight path is another resolution, so other templates
        _, other = templates_of(edges, flight_path=23.0)
        self.assertIsNot(other, generator)


if __name__ == "__main__":
    unittest.main()
