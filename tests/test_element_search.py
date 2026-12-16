"""Tests for the greedy search of a spectrum's elements."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.element_search import (
    SearchResult,
    baseline_columns,
    search_elements,
    search_sections,
    segmentation_centres,
)

EDGES = np.geomspace(1000.0, 500000.0, 1201)  # meV, like a segmentation's x_bins
CENTRES = segmentation_centres(EDGES)  # eV

# made-up elements, each with its own dips (eV)
DIPS = {
    "Aa": [4.3, 10.4, 35.9],
    "Bb": [7.1, 44.9, 120.0],
    "Cc": [2.6, 18.8, 250.0],
    "Dd": [1.5, 63.0],
}


def _transmission(positions, depth=1.0, width=0.004):
    """A transmission with Lorentzian dips (in ln E) at the given energies."""
    optical = np.zeros_like(CENTRES)
    for e in positions:
        x = (np.log(CENTRES) - np.log(e)) / width
        optical += depth / (1.0 + x * x)
    return np.exp(-optical)


def _templates(thicknesses=(0.3, 1.0, 3.0)):
    """Templates of every made-up element at a few thicknesses."""
    return {
        f"{name}@{t:g}": _transmission(dips, depth=t)
        for name, dips in DIPS.items()
        for t in thicknesses
    }


def _measured(parts, level=0.8, slope=-0.05, noise=0.003, seed=0, width=0.004):
    """A noisy spectrum of the given elements, ``{name: depth}``, with a smooth trend."""
    rng = np.random.default_rng(seed)
    spectrum = level * CENTRES**slope
    for name, depth in parts.items():
        spectrum = spectrum * _transmission(DIPS[name], depth=depth, width=width)
    error = np.full(CENTRES.size, noise)
    return spectrum + rng.normal(0.0, noise, CENTRES.size), error


class SearchTests(unittest.TestCase):
    """Tests for search_elements."""

    def test_a_single_element_is_found(self):
        spectrum, error = _measured({"Bb": 0.8})
        result = search_elements(spectrum, error, CENTRES, _templates())
        self.assertEqual(result.elements, ["Bb"])
        self.assertEqual(result.tentative, [])
        self.assertLess(result.reduced_chi2_end, 1.5)

    def test_both_elements_of_a_mixture_are_found(self):
        spectrum, error = _measured({"Aa": 1.5, "Cc": 0.4})
        result = search_elements(spectrum, error, CENTRES, _templates())
        self.assertEqual(sorted(result.elements), ["Aa", "Cc"])
        # the stronger one is found first
        self.assertEqual(result.steps[0].element, "Aa")
        self.assertGreater(result.steps[0].delta_chi2, result.steps[1].delta_chi2)

    def test_a_spectrum_without_dips_finds_nothing(self):
        spectrum, error = _measured({}, slope=-0.3)
        result = search_elements(spectrum, error, CENTRES, _templates())
        self.assertEqual(result.steps, [])
        self.assertEqual(result.summary(), "none")

    def test_the_level_and_a_smooth_trend_do_not_matter(self):
        templates = _templates()
        first = search_elements(
            *_measured({"Dd": 1.0}, level=0.5, slope=0.0), CENTRES, templates
        )
        second = search_elements(
            *_measured({"Dd": 1.0}, level=1.3, slope=-0.4), CENTRES, templates
        )
        self.assertEqual(first.elements, ["Dd"])
        self.assertEqual(second.elements, ["Dd"])

    def test_an_element_is_used_once_whatever_its_thicknesses(self):
        spectrum, error = _measured({"Aa": 2.0})
        result = search_elements(
            spectrum, error, CENTRES, _templates((0.1, 0.3, 1.0, 3.0, 10.0))
        )
        self.assertEqual([s.element for s in result.steps].count("Aa"), 1)

    def test_the_amount_grows_with_the_thickness(self):
        templates = {k: v for k, v in _templates((1.0,)).items()}
        thin = search_elements(*_measured({"Bb": 0.5}), CENTRES, templates)
        thick = search_elements(*_measured({"Bb": 1.5}), CENTRES, templates)
        self.assertAlmostEqual(thin.steps[0].amount, 0.5, delta=0.05)
        self.assertAlmostEqual(thick.steps[0].amount, 1.5, delta=0.1)

    def test_a_weak_element_below_the_noise_is_not_found(self):
        spectrum, error = _measured({"Aa": 1.0, "Cc": 0.002})
        result = search_elements(spectrum, error, CENTRES, _templates())
        self.assertEqual(result.elements, ["Aa"])

    def test_a_poorly_fitted_strong_element_flags_its_leftovers_as_tentative(self):
        # the measured dips are wider than the templates', so the fit of Aa
        # stays poor; Ee has a dip on the shoulder of one of Aa's, and is
        # picked up to patch the mismatch
        templates = _templates()
        shoulder = _transmission([10.4 * 1.012], depth=1.0)
        templates.update({f"Ee@{t:g}": shoulder**t for t in (0.3, 1.0, 3.0)})
        spectrum, error = _measured({"Aa": 3.0}, noise=0.0005, width=0.006)
        result = search_elements(spectrum, error, CENTRES, templates)
        self.assertEqual(result.steps[0].element, "Aa")
        self.assertFalse(result.steps[0].tentative)
        self.assertGreater(result.reduced_chi2_end, 3.0)
        self.assertTrue(len(result.steps) > 1, "the mismatch should pull in something")
        self.assertTrue(all(s.tentative for s in result.steps[1:]))
        self.assertEqual(result.elements, ["Aa"])

    def test_black_bins_are_left_out(self):
        spectrum, error = _measured({"Aa": 30.0})
        result = search_elements(
            spectrum, error, CENTRES, _templates((3.0, 10.0, 30.0))
        )
        self.assertEqual(result.steps[0].element, "Aa")
        self.assertLess(result.n_bins, CENTRES.size)

    def test_the_result_is_plain_json(self):
        spectrum, error = _measured({"Aa": 1.0, "Bb": 0.5})
        result = search_elements(spectrum, error, CENTRES, _templates())
        values = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(sorted(values["elements"]), ["Aa", "Bb"])
        self.assertIn("delta_chi2", values["steps"][0])

    def test_mismatched_shapes_raise(self):
        spectrum, error = _measured({"Aa": 1.0})
        with self.assertRaises(ValueError):
            search_elements(spectrum[:-1], error, CENTRES, _templates())
        with self.assertRaises(ValueError):
            search_elements(spectrum, error, CENTRES, {"Aa@1": np.ones(5)})
        with self.assertRaises(ValueError):
            search_elements(spectrum, error, CENTRES, {})

    def test_too_few_usable_bins_raise(self):
        spectrum, error = _measured({"Aa": 1.0})
        with self.assertRaises(ValueError):
            search_elements(
                np.full_like(spectrum, np.nan), error, CENTRES, _templates()
            )

    def test_the_baseline_has_five_smooth_terms(self):
        columns = baseline_columns(CENTRES)
        self.assertEqual(columns.shape, (CENTRES.size, 5))
        self.assertTrue(np.all(np.isfinite(columns)))


class FloorTests(unittest.TestCase):
    """A share of the beam that misses the sample keeps its dips off zero."""

    def _partly_covered(self, share, depth=100.0):
        # a thick sample, with flat-bottomed dips, covering the section only
        # in part
        # the rest of the section sees the open beam, transmission 1
        spectrum, error = _measured({"Aa": depth})
        return (1 - share) * spectrum + share, error

    def test_the_floor_is_found(self):
        spectrum, error = self._partly_covered(0.1)
        result = search_elements(spectrum, error, CENTRES, _templates(), floor=True)
        self.assertEqual(result.elements, ["Aa"])
        self.assertAlmostEqual(result.floor, 0.1, delta=0.005)
        self.assertLess(result.reduced_chi2_end, 1.5)

    def test_without_the_floor_the_dips_are_misfitted(self):
        spectrum, error = self._partly_covered(0.1)
        plain = search_elements(spectrum, error, CENTRES, _templates(), floor=False)
        floored = search_elements(spectrum, error, CENTRES, _templates(), floor=True)
        self.assertGreater(plain.reduced_chi2_end, 5 * floored.reduced_chi2_end)

    def test_a_fully_covered_section_has_no_floor(self):
        spectrum, error = self._partly_covered(0.0)
        result = search_elements(spectrum, error, CENTRES, _templates(), floor=True)
        self.assertEqual(result.floor, 0.0)
        self.assertEqual(result.elements, ["Aa"])

    def test_a_pointed_dip_gets_no_floor(self):
        # too thin to saturate: its depth is the template's to explain
        spectrum, error = self._partly_covered(0.1, depth=3.0)
        result = search_elements(spectrum, error, CENTRES, _templates(), floor=True)
        self.assertEqual(result.floor, 0.0)

    def test_a_spectrum_without_dips_has_no_floor(self):
        spectrum, error = _measured({})
        result = search_elements(spectrum, error, CENTRES, _templates(), floor=True)
        self.assertEqual(result.steps, [])
        self.assertEqual(result.floor, 0.0)


class KnownElementTests(unittest.TestCase):
    """Tests for search_elements with elements known to be in the sample."""

    def test_a_known_element_comes_first_and_the_search_finds_the_rest(self):
        spectrum, error = _measured({"Aa": 1.5, "Cc": 0.4})
        result = search_elements(spectrum, error, CENTRES, _templates(), known=["Cc"])
        self.assertEqual([s.element for s in result.steps], ["Cc", "Aa"])
        self.assertEqual(result.known, ["Cc"])
        self.assertEqual(result.found, ["Aa"])
        self.assertTrue(result.summary().startswith("known Cc("))

    def test_a_known_element_that_is_not_there_has_no_significance(self):
        spectrum, error = _measured({"Aa": 1.0})
        result = search_elements(spectrum, error, CENTRES, _templates(), known=["Bb"])
        significance = {s.element: s.significance for s in result.steps}
        self.assertEqual(result.found, ["Aa"])
        self.assertLess(significance["Bb"], 5.0)
        self.assertGreater(significance["Aa"], 50.0)
        self.assertEqual(result.not_seen, ["Bb"])
        self.assertIn("Bb(", result.summary())
        self.assertIn("not seen", result.summary())

    def test_known_elements_are_not_counted_in_max_elements(self):
        spectrum, error = _measured({"Aa": 1.5, "Cc": 0.4})
        result = search_elements(
            spectrum, error, CENTRES, _templates(), known=["Aa"], max_elements=1
        )
        self.assertEqual(result.elements, ["Aa", "Cc"])

    def test_a_known_isotope_leaves_its_element_out_of_the_search(self):
        templates = _templates()
        templates["Aa-7@1"] = _transmission(DIPS["Aa"][:2])
        spectrum, error = _measured({"Aa": 1.0})
        result = search_elements(spectrum, error, CENTRES, templates, known=["Aa-7"])
        self.assertEqual(result.known, ["Aa-7"])
        self.assertNotIn("Aa", result.elements)

    def test_a_known_element_without_templates_raises(self):
        spectrum, error = _measured({"Aa": 1.0})
        with self.assertRaisesRegex(ValueError, "tested Ee"):
            search_elements(spectrum, error, CENTRES, _templates(), known=["Ee"])

    def test_the_result_names_the_known_elements(self):
        spectrum, error = _measured({"Aa": 1.0})
        result = search_elements(spectrum, error, CENTRES, _templates(), known=["Aa"])
        plain = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(plain["known"], ["Aa"])
        self.assertTrue(plain["steps"][0]["known"])


class TestedElementTests(unittest.TestCase):
    """Tests for search_elements with elements to test."""

    def test_an_element_that_is_there_is_seen_and_one_that_is_not_is_not(self):
        spectrum, error = _measured({"Aa": 1.0, "Cc": 0.4})
        result = search_elements(
            spectrum, error, CENTRES, _templates(), test=["Bb", "Cc"], search=False
        )
        significance = {t.element: t.significance for t in result.tested}
        self.assertEqual(result.steps, [])
        self.assertEqual(result.seen, ["Cc"])
        self.assertLess(significance["Bb"], 5.0)
        self.assertIn("tested Bb(", result.summary())
        self.assertNotIn("none", result.summary())

    def test_a_weak_element_below_the_threshold_still_gets_a_significance(self):
        spectrum, error = _measured({"Aa": 1.0, "Cc": 0.006})
        result = search_elements(spectrum, error, CENTRES, _templates(), test=["Cc"])
        self.assertEqual(result.found, ["Aa"])
        self.assertGreater(result.tested[0].significance, 1.0)
        self.assertEqual(result.seen, [])
        self.assertFalse(result.tested[0].in_fit)

    def test_an_element_already_in_the_fit_keeps_its_significance(self):
        spectrum, error = _measured({"Aa": 1.0})
        result = search_elements(spectrum, error, CENTRES, _templates(), test=["Aa"])
        self.assertTrue(result.tested[0].in_fit)
        self.assertEqual(result.tested[0].significance, result.steps[0].significance)

    def test_known_and_tested_elements_without_the_search(self):
        spectrum, error = _measured({"Aa": 1.0, "Cc": 0.4})
        result = search_elements(
            spectrum,
            error,
            CENTRES,
            _templates(),
            known=["Aa"],
            test=["Dd"],
            search=False,
        )
        self.assertEqual(result.elements, ["Aa"])
        self.assertEqual(result.seen, [])
        self.assertTrue(result.summary().startswith("known Aa("))
        self.assertNotIn("nothing else", result.summary())

    def test_the_tested_elements_are_plain_json(self):
        spectrum, error = _measured({"Aa": 1.0})
        result = search_elements(spectrum, error, CENTRES, _templates(), test=["Bb"])
        plain = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(plain["tested"][0]["element"], "Bb")
        self.assertEqual(plain["seen"], [])


class SearchSectionsTests(unittest.TestCase):
    """Tests for search_sections on a saved segmentation."""

    def _save(self, folder, scale=1.0):
        spectra, errors = [], []
        for parts in ({}, {"Aa": 1.0}, {"Bb": 0.8, "Dd": 0.6}):
            spectrum, error = _measured(parts, seed=len(spectra))
            # recorded on an axis off by ``scale``: a dip at E is recorded at scale * E
            spectrum = np.interp(
                np.log(CENTRES) - np.log(scale), np.log(CENTRES), spectrum
            )
            spectra.append(spectrum)
            errors.append(error)
        path = Path(folder) / "regions.npz"
        np.savez(
            path,
            spectra_samples=np.vstack(spectra),
            spectra_uncertainties=np.vstack(errors),
            open_beam=np.array([True, False, False]),
            region_pixels=np.array([500, 120, 80]),
            x_bins=EDGES,
        )
        return path

    def test_each_section_is_searched_and_the_open_beam_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            records = search_sections(self._save(folder), _templates())
        self.assertNotIn("fit", records[0])
        self.assertEqual(records[1]["fit"].elements, ["Aa"])
        self.assertEqual(sorted(records[2]["fit"].elements), ["Bb", "Dd"])
        self.assertIsInstance(records[1]["fit"], SearchResult)

    def test_only_the_sections_asked_for_are_searched(self):
        with tempfile.TemporaryDirectory() as folder:
            records = search_sections(self._save(folder), _templates(), sections=[2])
        self.assertNotIn("fit", records[1])
        self.assertEqual(sorted(records[2]["fit"].elements), ["Bb", "Dd"])

    def test_a_section_that_does_not_exist_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self._save(folder)
            with self.assertRaisesRegex(ValueError, "no section 3"):
                search_sections(path, _templates(), sections=[3])

    def test_a_time_offset_is_moved_back(self):
        from nrti_analysis.analysis.energy_calibration import (
            DEFAULT_USED_FLIGHT_PATH,
            recorded_energies,
        )

        offset = 2.0e-6
        spectrum, error = _measured({"Bb": 0.8, "Cc": 0.6})
        moved = (
            recorded_energies(1000.0 * CENTRES, 1.0, offset, DEFAULT_USED_FLIGHT_PATH)
            / 1000.0
        )
        ok = np.isfinite(moved)
        recorded = np.interp(np.log(CENTRES), np.log(moved[ok]), spectrum[ok])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.npz"
            np.savez(
                path,
                spectra_samples=recorded[None, :],
                spectra_uncertainties=error[None, :],
                open_beam=np.array([False]),
                region_pixels=np.array([100]),
                x_bins=EDGES,
            )
            ignored = search_sections(path, _templates())[0]["fit"]
            back = search_sections(path, _templates(), time_offset=offset)[0]["fit"]
        self.assertEqual(sorted(back.elements), ["Bb", "Cc"])
        self.assertLess(back.reduced_chi2_end, 0.5 * ignored.reduced_chi2_end)

    def test_a_shifted_energy_axis_is_moved_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self._save(folder, scale=1.03)
            shifted = search_sections(path, _templates())
            moved = search_sections(path, _templates(), energy_scale=1.03)
        self.assertEqual(moved[1]["fit"].elements, ["Aa"])
        self.assertLess(
            moved[1]["fit"].reduced_chi2_end, shifted[1]["fit"].reduced_chi2_end
        )


if __name__ == "__main__":
    unittest.main()
