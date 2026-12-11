"""Tests for checking the isotopic composition of the elements a fit finds.

The isotopes are made up: two of "Ag", each with its own dips, and the
transmission is exp(-sum of density x cross-section), with no broadening.
"""

import unittest
from unittest import mock

import numpy as np

from nrti_analysis.analysis.element_search import search_elements
from nrti_analysis.analysis.isotopes import (
    IsotopeCheck,
    check_isotopes,
    check_sections,
)

EDGES = np.geomspace(1000.0, 500000.0, 801)  # meV
CENTRES = np.sqrt(EDGES[1:] * EDGES[:-1]) / 1000.0


def _dips(*energies, width=0.02, peak=3000.0):
    sigma = np.full(CENTRES.size, 5.0)
    for at in energies:
        sigma += peak / (1.0 + ((CENTRES - at) / (width * at)) ** 2)
    return sigma


CROSS_SECTIONS = {
    "Ag-107": _dips(16.3, 51.6, 202.0),
    "Ag-109": _dips(5.19, 30.6, 71.0, 134.0),
    "Ag-110": np.full(CENTRES.size, 5.0),  # no resonance in range
    "Ag-111": _dips(90.0, peak=0.05),  # a resonance too weak to measure
}
NATURAL = {"Ag-107": 0.52, "Ag-109": 0.48}


def transmission(names, densities):
    depth = sum(d * CROSS_SECTIONS[n] for n, d in zip(names, densities))
    return np.exp(-depth)


def seen(name):
    return name in CROSS_SECTIONS and np.ptp(CROSS_SECTIONS[name]) > 0


def natural_of(abundances):
    """natural_isotopes for "Ag" with these abundances; other elements have one."""
    return lambda element: (
        dict(abundances) if element == "Ag" else {f"{element}-1": 1.0}
    )


def element_templates():
    # the natural element at a few thicknesses, as the fit's templates are
    names = list(NATURAL)
    return {
        f"Ag@{n:.0e}": transmission(names, [NATURAL[k] * n for k in names])
        for n in (1e-4, 1e-3, 1e-2)
    }


def measured(shares, amount=2e-3, counts=20000.0, seed=0):
    names = list(shares)
    t = 0.95 * transmission(names, [shares[k] * amount for k in names])
    error = np.sqrt(t * (1.0 + t) / counts)
    return t + np.random.default_rng(seed).normal(0.0, error), error


class CheckTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch(
            "nrti_analysis.analysis.isotopes.natural_isotopes",
            natural_of(NATURAL),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.templates = element_templates()

    def _check(self, shares):
        t, error = measured(shares)
        found = search_elements(t, error, CENTRES, self.templates)
        self.assertEqual(found.elements, ["Ag"])
        return check_isotopes(
            t, error, CENTRES, found, self.templates, transmission, seen
        )["Ag"]

    def test_a_natural_sample_is_natural(self):
        check = self._check(NATURAL)
        self.assertTrue(check.is_natural)
        np.testing.assert_allclose(check.fractions, [0.52, 0.48], atol=0.02)
        np.testing.assert_allclose(check.natural, [0.52, 0.48])

    def test_an_enriched_sample_is_not_natural_and_its_shares_are_found(self):
        check = self._check({"Ag-107": 0.7, "Ag-109": 0.3})
        self.assertEqual(check.verdict, "not natural")
        np.testing.assert_allclose(check.fractions, [0.7, 0.3], atol=0.02)
        self.assertGreater(check.delta_chi2, check.threshold)

    def test_an_enriched_sample_halves_the_chi_squared(self):
        check = self._check({"Ag-107": 0.8, "Ag-109": 0.2})
        self.assertEqual(check.verdict, "not natural")
        self.assertLessEqual(check.chi2_isotopes, 0.5 * check.chi2_natural)

    def test_the_elements_that_padded_out_natural_silver_are_dropped(self):
        # "Zz" has a dip next to Ag-109's strongest, so the fit with
        # natural Ag takes it in to make up for the extra Ag-109
        templates = dict(self.templates)
        for n in (1e-4, 1e-3, 1e-2):
            templates[f"Zz@{n:.0e}"] = np.exp(-n * _dips(5.3))
        t, error = measured({"Ag-107": 0.2, "Ag-109": 0.8})
        found = search_elements(t, error, CENTRES, templates)
        self.assertIn("Zz", found.elements)
        check = check_isotopes(t, error, CENTRES, found, templates, transmission, seen)[
            "Ag"
        ]
        self.assertEqual(check.verdict, "not natural")
        np.testing.assert_allclose(check.fractions, [0.2, 0.8], atol=0.02)
        self.assertEqual(check.not_needed, ["Zz"])
        self.assertIn("Zz not needed", check.summary())

    def test_the_summary_names_the_shares_and_the_verdict(self):
        text = self._check({"Ag-107": 0.7, "Ag-109": 0.3}).summary()
        self.assertIn("isotopes of Ag: Ag-107 7", text)
        self.assertIn("not natural", text)
        self.assertEqual(self._check(NATURAL).summary(), "isotopes of Ag: natural")

    def test_isotopes_without_resonances_get_no_share(self):
        abundances = {"Ag-107": 0.5, "Ag-109": 0.4, "Ag-110": 0.05, "Ag-111": 0.05}
        with mock.patch(
            "nrti_analysis.analysis.isotopes.natural_isotopes",
            natural_of(abundances),
        ):
            t, error = measured(abundances)
            found = search_elements(t, error, CENTRES, self.templates)
            check = check_isotopes(
                t, error, CENTRES, found, self.templates, transmission, seen
            )["Ag"]
        self.assertEqual(check.isotopes, ["Ag-107", "Ag-109", "Ag-111"])
        self.assertEqual(check.not_measured, ["Ag-110"])
        self.assertAlmostEqual(sum(check.fractions), 1.0)

    def test_an_element_with_one_isotope_is_not_checked(self):
        with mock.patch(
            "nrti_analysis.analysis.isotopes.natural_isotopes",
            lambda element: {f"{element}-107": 1.0},
        ):
            t, error = measured(NATURAL)
            found = search_elements(t, error, CENTRES, self.templates)
            checks = check_isotopes(
                t, error, CENTRES, found, self.templates, transmission, seen
            )
        self.assertEqual(checks, {})

    def test_the_sections_of_a_segmentation_are_checked(self):
        natural, natural_error = measured(NATURAL, seed=1)
        enriched, enriched_error = measured({"Ag-107": 0.7, "Ag-109": 0.3}, seed=2)
        arrays = {
            "spectra_samples": np.vstack([natural, enriched]),
            "spectra_uncertainties": np.vstack([natural_error, enriched_error]),
            "open_beam": np.array([False, False]),
            "region_pixels": np.array([100, 100]),
            "x_bins": EDGES,
        }
        records = [
            {
                "region": i,
                "fit": search_elements(t, e, CENTRES, self.templates),
            }
            for i, (t, e) in enumerate(
                [(natural, natural_error), (enriched, enriched_error)]
            )
        ]
        checked = check_sections(arrays, records, self.templates, transmission, seen)
        self.assertTrue(checked[0]["isotopes"]["Ag"].is_natural)
        self.assertEqual(checked[1]["isotopes"]["Ag"].verdict, "not natural")
        self.assertNotIn("isotopes", records[0])  # the records given are left alone


class VerdictTests(unittest.TestCase):
    """The three verdicts, from the chi-squared of the two models."""

    def _check(self, natural, isotopes, threshold=25.0):
        return IsotopeCheck(
            element="Ag",
            isotopes=["Ag-107", "Ag-109"],
            fractions=[0.6, 0.4],
            natural=[0.52, 0.48],
            chi2_natural=natural,
            chi2_isotopes=isotopes,
            threshold=threshold,
        )

    def test_a_small_improvement_is_natural(self):
        self.assertEqual(self._check(1000.0, 990.0).verdict, "natural")

    def test_a_significant_improvement_that_leaves_most_of_the_misfit_is_unclear(
        self,
    ):
        check = self._check(3000.0, 2100.0)
        self.assertEqual(check.verdict, "unclear")
        self.assertIn("unclear", check.summary())
        self.assertNotIn("not natural", check.summary())

    def test_a_significant_improvement_that_halves_the_misfit_is_not_natural(self):
        self.assertEqual(self._check(3000.0, 1400.0).verdict, "not natural")

    def test_the_plain_values_have_the_verdict(self):
        values = self._check(3000.0, 1000.0).to_dict()
        self.assertEqual(values["verdict"], "not natural")
        self.assertIsNone(values["refit"])


if __name__ == "__main__":
    unittest.main()
