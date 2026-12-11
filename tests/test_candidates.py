"""Tests for choosing the candidate elements from a run's energy range."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.candidates import (
    TABLE_PATH,
    candidates_for,
    solid_elements,
    visible_elements,
)

EDGES = np.geomspace(0.1, 20000.0, 2442)
CENTRES = np.sqrt(EDGES[1:] * EDGES[:-1])


def _lorentzian(at, width, peak):
    return peak / (1.0 + ((CENTRES - at) / (width / 2.0)) ** 2)


class SyntheticTableTests(unittest.TestCase):
    """The test of whether an element can be seen, on a made-up table."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.table = Path(folder.name) / "table.npz"
        sections = {
            "Aa": 5.0 + _lorentzian(20.0, 0.5, 2000.0),  # a strong dip at 20 eV
            "Bb": np.full(CENTRES.size, 5.0),  # flat: scattering only
            "Cc": 5.0 + _lorentzian(5000.0, 2.0, 50.0),  # a weak dip at 5 keV
        }
        np.savez(
            self.table,
            symbols=np.array(list(sections)),
            edges=EDGES,
            cross_section=np.stack(list(sections.values())).astype(np.float32),
        )

    def test_a_dip_in_range_is_seen_and_a_flat_section_is_not(self):
        self.assertEqual(visible_elements(1.0, 500.0, table=self.table), ["Aa"])

    def test_the_range_decides(self):
        self.assertEqual(visible_elements(1000.0, 10000.0, table=self.table), ["Cc"])
        self.assertEqual(visible_elements(1.0, 10000.0, table=self.table), ["Aa", "Cc"])

    def test_the_bins_are_in_mev_and_clipped_to_the_table(self):
        x_bins = np.geomspace(1.0e3, 5.0e7, 400)  # 1 eV to 50 keV
        self.assertEqual(candidates_for(x_bins, table=self.table), ["Aa", "Cc"])

    def test_the_flux_decides_how_faint_a_dip_can_be(self):
        # Cc's dip at 5 keV is seen with a flat flux, but not when the run
        # has almost no neutrons there
        x_bins = np.geomspace(1.0e6, 1.0e7, 200)  # 1 to 10 keV, in meV
        centres = np.sqrt(x_bins[1:] * x_bins[:-1]) / 1000.0
        flat = np.ones(centres.size)
        starved = np.where(np.abs(centres - 5000.0) < 500.0, 1.0e-6, 1.0)
        self.assertEqual(candidates_for(x_bins, table=self.table, flux=flat), ["Cc"])
        self.assertEqual(candidates_for(x_bins, table=self.table, flux=starved), [])

    def test_a_flux_with_empty_bins_is_filled_in(self):
        x_bins = np.geomspace(1.0e6, 1.0e7, 200)
        flux = np.ones(199)
        flux[::7] = 0.0
        self.assertEqual(candidates_for(x_bins, table=self.table, flux=flux), ["Cc"])

    def test_a_range_outside_the_table_is_refused(self):
        with self.assertRaises(ValueError):
            visible_elements(1.0e5, 1.0e6, table=self.table)
        with self.assertRaises(ValueError):
            visible_elements(10.0, 1.0, table=self.table)


class ElementsTests(unittest.TestCase):
    def test_no_noble_gas_or_unstable_element_but_th_and_u(self):
        elements = solid_elements()
        for gone in ("He", "Ne", "Ar", "Kr", "Xe", "Rn", "Tc", "Pm", "Po", "Pa"):
            self.assertNotIn(gone, elements)
        for kept in ("H", "Cl", "Fe", "Bi", "Th", "U"):
            self.assertIn(kept, elements)


@unittest.skipUnless(TABLE_PATH.is_file(), "the table has not been built")
class ShippedTableTests(unittest.TestCase):
    """The shipped table gives the elements the nGEM range is known for."""

    def test_the_ngem_range(self):
        found = visible_elements(1.0, 500.0)
        for element in ("Au", "Ag", "In", "Gd", "Hf", "Zr", "Ta", "W", "Cu", "Mn"):
            self.assertIn(element, found)
        # seen through the wings of their keV resonances in a thick sample
        for element in ("Fe", "Ni", "Ti", "Cr"):
            self.assertIn(element, found)
        for element in ("H", "C", "O", "Pb"):
            self.assertNotIn(element, found)

    def test_a_wider_range_adds_elements(self):
        narrow = set(visible_elements(1.0, 500.0))
        wide = set(visible_elements(1.0, 10000.0))
        self.assertLess(narrow, wide)


if __name__ == "__main__":
    unittest.main()
