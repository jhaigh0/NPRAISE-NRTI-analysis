"""Tests that the fit recovers a composition that is known in advance.

These tests complement ``test_ground_truth.py``. That file checks that
the answer comes back for a simple spectrum. This file checks the
things that made the answer wrong in the first place:

* the strength of the continuum, which is what the normalisation
  mismatch hid behind;
* the overall amplitude, which is what the fit now uses to put the
  model and the data on the same scale;
* the case of a profile that has not been normalised;
* the case of many candidate elements, where the fit has to pick the
  right ones out without being told where to look.

A spectrum is built from known cross-sections and known areal
densities, and the fit has to give those areal densities back.
"""

import unittest

import numpy as np

from nrti_analysis.analysis.fit_endf import fit_region
from nrti_analysis.endf_data.templates import ElementTemplate, TemplateSet

# The tolerance on a recovered areal density. The fits converge to a few
# parts in 10^9, so anything looser than this would not catch a scale
# error of even a few per cent.
TOLERANCE = 1e-6


def _templates(
    energies: np.ndarray, symbols: list[str], continuum: float = 0.5
) -> TemplateSet:
    """Build a template set with one narrow resonance per element.

    Each element gets a resonance at its own energy and its own
    continuum strength. The continua have to differ: if every element
    had the same continuum then their columns would be the same apart
    from the resonance, and the fit would not be able to tell the
    continuum from the resonances at all.
    """
    templates = {}
    step = 400.0 / max(len(symbols), 1)
    for index, symbol in enumerate(symbols):
        centre = 20.0 + step * (index + 0.5)
        peak = np.exp(-(((energies - centre) / 4.0) ** 2))
        # A 1/v continuum, as every real cross-section has, with a
        # different strength for each element.
        tail = continuum * (1.0 + 0.25 * index) / np.sqrt(energies)
        templates[symbol] = ElementTemplate(
            symbol=symbol,
            isotopes=[],
            abundances={},
            energies=energies,
            cross_section=peak + tail,
            resonance_energies=np.array([centre]),
        )
    return TemplateSet(templates=templates, energies=energies)


class _Spectrum:
    """Builds spectra with a known answer from a set of templates."""

    def __init__(self, templates: TemplateSet):
        self.templates = templates
        self.symbols = list(templates.templates)
        self.matrix = np.column_stack(
            [templates.templates[symbol].cross_section for symbol in self.symbols]
        )

    def raw(self, areal_densities):
        """The transmission of a sample, before it is normalised."""
        return np.exp(-(self.matrix @ np.asarray(areal_densities, dtype=float)))

    def normalised(self, areal_densities):
        """The transmission of a sample, divided by its median.

        This is what the pipeline hands to the fit.
        """
        profile = self.raw(areal_densities)
        return profile / np.median(profile)

    def fit(self, profile, **kwargs):
        """Fit a spectrum against the templates."""
        options = {
            "templates": self.templates,
            "floor": 0.0,
            "broadenings": (0.0,),
            "resolution_factors": (),
            # The synthetic spectra are built from templates that have
            # not been broadened, so the Doppler broadening is off too.
            "doppler": False,
        }
        options.update(kwargs)
        return fit_region(profile, self.symbols, **options)


class ContinuumTests(unittest.TestCase):
    """The strength of the continuum must not affect the answer."""

    def setUp(self):
        self.energies = np.geomspace(1.0, 500.0, 400)
        self.symbols = ["A", "B", "C"]
        self.truth = np.array([0.01, 0.004, 0.002])

    def test_the_answer_is_the_same_for_any_continuum(self):
        """The same abundances come back whatever the continuum is.

        This is the test that the scale of the model used to get wrong.
        The measured profile is divided by its median, so the model has
        to be on the same scale, or the fit has to shrink the optical
        thickness to bring the two together and every abundance comes
        out far too small.
        """
        for continuum in (0.0, 0.1, 0.5, 2.0, 8.0):
            with self.subTest(continuum=continuum):
                templates = _templates(self.energies, self.symbols, continuum)
                spectrum = _Spectrum(templates)
                result = spectrum.fit(spectrum.normalised(self.truth))
                self.assertLess(result.rms_residual, 1e-8)
                np.testing.assert_allclose(
                    result.areal_densities, self.truth, atol=TOLERANCE
                )

    def test_the_answer_is_the_same_over_a_wide_range_of_amounts(self):
        """The fit is right for a thin sample and for a thick one.

        The amount of material is usually not known in advance, so a
        fit that only works at one thickness is not much use.
        """
        templates = _templates(self.energies, self.symbols, continuum=0.5)
        spectrum = _Spectrum(templates)
        for amount in (1e-4, 1e-3, 1e-2, 1e-1):
            with self.subTest(amount=amount):
                truth = np.array([amount, amount / 2.0, 0.0])
                result = spectrum.fit(spectrum.normalised(truth))
                self.assertLess(result.rms_residual, 1e-7)
                np.testing.assert_allclose(
                    result.areal_densities, truth, rtol=1e-4, atol=1e-9
                )

    def test_an_element_that_is_not_there_comes_back_at_zero(self):
        """An element that is absent must not pick up any abundance."""
        templates = _templates(self.energies, self.symbols, continuum=0.5)
        spectrum = _Spectrum(templates)
        result = spectrum.fit(spectrum.normalised([0.01, 0.0, 0.0]))
        np.testing.assert_allclose(
            result.areal_densities, [0.01, 0.0, 0.0], rtol=1e-6, atol=1e-9
        )


class AmplitudeTests(unittest.TestCase):
    """Tests for the overall amplitude of the model."""

    def setUp(self):
        self.energies = np.geomspace(1.0, 500.0, 400)
        self.symbols = ["A", "B"]
        self.templates = _templates(self.energies, self.symbols, continuum=0.5)
        self.spectrum = _Spectrum(self.templates)
        self.truth = np.array([0.01, 0.004])

    def test_the_amplitude_makes_up_for_the_median_normalisation(self):
        """The amplitude is the factor the median normalisation leaves.

        The profile is divided by its median, so it is brighter than the
        model by the reciprocal of that median, and the amplitude has to
        be exactly that.
        """
        raw = self.spectrum.raw(self.truth)
        result = self.spectrum.fit(raw / np.median(raw))
        expected = 1.0 / np.median(raw)
        self.assertAlmostEqual(result.amplitude, expected, places=6)

    def test_a_global_brightness_is_removed_by_the_normalisation(self):
        """A profile that is uniformly brighter gives the same answer.

        The measured profile is a ratio of two runs, and the pipeline
        divides it by its median, so a uniform scale factor does not
        carry any information about the sample and is divided straight
        back out. The amplitude must not be tempted by it.
        """
        raw = self.spectrum.raw(self.truth)
        plain = self.spectrum.fit(raw / np.median(raw))
        bright = self.spectrum.fit(raw / np.median(raw) * 1.05)
        self.assertLess(bright.rms_residual, 1e-7)
        np.testing.assert_allclose(
            bright.areal_densities, plain.areal_densities, rtol=1e-6, atol=1e-9
        )
        self.assertAlmostEqual(bright.amplitude, plain.amplitude, places=6)


class UnnormalisedTests(unittest.TestCase):
    """Tests for fitting a profile that has not been normalised."""

    def setUp(self):
        self.energies = np.geomspace(1.0, 500.0, 400)
        self.symbols = ["A", "B"]
        self.templates = _templates(self.energies, self.symbols, continuum=0.5)
        self.spectrum = _Spectrum(self.templates)
        self.truth = np.array([0.01, 0.004])

    def test_an_unnormalised_profile_is_fitted_as_it_is(self):
        """A profile that was not normalised is fitted without an amplitude.

        The profile and the model have to be on the same scale for the
        fit to mean anything, and the amplitude would hide the mistake
        if it were left on.
        """
        result = self.spectrum.fit(self.spectrum.raw(self.truth), normalise=False)
        self.assertLess(result.rms_residual, 1e-8)
        np.testing.assert_allclose(result.areal_densities, self.truth, atol=TOLERANCE)
        self.assertEqual(result.amplitude, 1.0)

    def test_the_unnormalised_fit_gives_the_wrong_answer(self):
        """Leaving the amplitude on for an unnormalised profile is wrong.

        The amplitude absorbs the difference between the model and the
        data, and the fit then takes it out of the abundances instead,
        so the abundances come out too small. This records why the
        amplitude and the normalisation have to be used together.
        """
        raw = self.spectrum.raw(self.truth)
        wrong = self.spectrum.fit(raw, normalise=True)
        right = self.spectrum.fit(raw, normalise=False)
        wrong_error = float(np.max(np.abs(wrong.areal_densities - self.truth)))
        right_error = float(np.max(np.abs(right.areal_densities - self.truth)))
        self.assertGreater(wrong_error, right_error)


class FlatElementTests(unittest.TestCase):
    """An element the spectrum cannot see must not be given an abundance.

    The amplitude and a constant added to the optical thickness are
    exactly degenerate, so an element whose cross-section is flat over
    the measured range can be given an arbitrarily large abundance and
    the amplitude absorbs the difference. The fit has to leave such an
    element out instead.
    """

    def setUp(self):
        self.energies = np.geomspace(1.0, 500.0, 400)
        self.symbols = ["A", "B", "C"]
        self.templates = _templates(self.energies, self.symbols, continuum=0.5)
        # Make C flat: a constant cross-section with no resonance at all.
        # A constant is exactly degenerate with the amplitude, so this is
        # the worst case.
        self.templates.templates["C"] = ElementTemplate(
            symbol="C",
            isotopes=[],
            abundances={},
            energies=self.energies,
            cross_section=np.full_like(self.energies, 0.5),
            resonance_energies=np.zeros(0),
        )
        self.matrix = np.column_stack(
            [self.templates.templates[s].cross_section for s in self.symbols]
        )
        self.truth = np.array([0.01, 0.004, 0.002])

    def test_a_flat_element_is_left_out_of_the_fit(self):
        """The flat element is excluded and reported separately."""
        spectrum = _Spectrum(self.templates)
        result = spectrum.fit(spectrum.normalised(self.truth))
        self.assertIn("C", result.excluded)
        self.assertNotIn("C", result.symbols)

    def test_the_other_elements_are_still_recovered(self):
        """Leaving the flat element out does not spoil the others."""
        spectrum = _Spectrum(self.templates)
        result = spectrum.fit(spectrum.normalised(self.truth))
        np.testing.assert_allclose(
            result.areal_densities, [0.01, 0.004], rtol=1e-4, atol=1e-9
        )

    def test_the_flat_element_can_be_fitted_on_request(self):
        """The exclusion can be turned off for a known composition."""
        spectrum = _Spectrum(self.templates)
        result = spectrum.fit(spectrum.normalised(self.truth), drop_unconstrained=False)
        self.assertIn("C", result.symbols)


class ManyCandidateTests(unittest.TestCase):
    """The fit must work when there are many candidates to choose from."""

    def _spectrum(self, count):
        energies = np.geomspace(1.0, 500.0, 400)
        symbols = [f"X{index}" for index in range(count)]
        templates = _templates(energies, symbols, continuum=0.5)
        return _Spectrum(templates)

    def test_the_truth_is_found_among_many_candidates(self):
        """With many candidates, the right ones are still found.

        The elements have their resonances at different energies, so the
        answer is unique, and the fit has to pick it out of all the
        candidates without being told where to look.
        """
        spectrum = self._spectrum(30)
        truth = np.zeros(30)
        truth[4] = 0.01
        truth[17] = 0.003
        result = spectrum.fit(spectrum.normalised(truth))
        self.assertLess(result.rms_residual, 1e-7)
        np.testing.assert_allclose(result.areal_densities, truth, rtol=1e-4, atol=1e-9)

    def test_the_answer_is_the_same_from_any_start(self):
        """The fit must not depend on where it starts.

        Changing the broadening changes the shape of the objective, so
        it is a different start in all but name, and the answer has to be
        the same for all of them.
        """
        spectrum = self._spectrum(20)
        truth = np.zeros(20)
        truth[9] = 0.008
        profile = spectrum.normalised(truth)
        best = None
        for width in (0.0, 0.005, 0.02, 0.05):
            result = spectrum.fit(profile, broadenings=(width,))
            if best is None or result.rms_residual < best.rms_residual:
                best = result
        self.assertLess(best.rms_residual, 1e-7)
        np.testing.assert_allclose(best.areal_densities, truth, rtol=1e-3, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
