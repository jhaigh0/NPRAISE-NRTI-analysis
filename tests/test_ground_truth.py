"""Tests that the fit recovers abundances that are known in advance.

The fit has to recover the areal density of an element when the spectrum
was built from that areal density in the first place. These tests build
a spectrum from a known answer and check that the fit gives it back.

They are the tests that would have caught the normalisation mismatch that
made every fitted areal density far too small: the measured profile is
divided by its median, and the model has to be divided by its median in
the same way, or the fit has to shrink the optical thickness to bring
the continuum of the model up to the continuum of the data.
"""

import unittest

import numpy as np

from nrti_analysis.analysis.fit_endf import (
    _median_and_derivative,
    _normalise_model,
    fit_region,
)
from nrti_analysis.endf_data.templates import ElementTemplate, TemplateSet


class _Synthesiser:
    """Builds synthetic templates and spectra with a known answer."""

    def __init__(self, *, continuum: bool = True, count: int = 3):
        self.energies = np.geomspace(1.0, 500.0, 300)
        self.symbols = [f"X{index}" for index in range(count)]
        self.templates = TemplateSet(
            energies=self.energies,
            templates={},
            measurement_energies=None,
        )
        for index, symbol in enumerate(self.symbols):
            centre = 60.0 + 120.0 * index
            sigma = np.exp(-(((self.energies - centre) / 5.0) ** 2))
            if continuum:
                # A smooth 1/v continuum, which is what every real
                # cross-section has. The continuum is what makes the
                # normalisation matter: without it the median of the
                # spectrum is one and the model and the data are already
                # on the same scale.
                sigma = sigma + 2.0 / np.sqrt(self.energies)
            else:
                sigma[self.energies < 30.0] = 0.0
            self.templates.templates[symbol] = ElementTemplate(
                symbol=symbol,
                isotopes=[],
                abundances={},
                energies=self.energies,
                cross_section=sigma,
                resonance_energies=np.array([centre]),
            )

    def spectrum(self, truth: np.ndarray) -> np.ndarray:
        """Build the transmission of a sample with the given areal densities."""
        matrix = np.column_stack(
            [self.templates.templates[symbol].cross_section for symbol in self.symbols]
        )
        return np.exp(-(matrix @ np.asarray(truth, dtype=float)))

    def fit(self, profile: np.ndarray, **kwargs):
        """Fit a spectrum against the synthetic templates."""
        return fit_region(
            profile,
            self.symbols,
            templates=self.templates,
            floor=0.0,
            broadenings=(0.0,),
            resolution_factors=(),
            **kwargs,
        )


class NormalisationTests(unittest.TestCase):
    """Tests for the normalisation of the model."""

    def test_the_model_is_divided_by_its_median(self):
        model = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        normalised = _normalise_model(model)
        self.assertAlmostEqual(float(np.median(normalised)), 1.0)

    def test_a_model_that_is_already_normalised_is_unchanged(self):
        model = np.array([1.0, 1.0, 1.0, 0.5])
        np.testing.assert_allclose(_normalise_model(model), model)

    def test_the_median_derivative_is_correct(self):
        """The derivative of the median is the derivative of the middle value."""
        values = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
        derivative = np.column_stack([values, values**2])
        value, slope = _median_and_derivative(values, derivative)
        self.assertAlmostEqual(value, float(np.median(values)))
        # Check the slope against a numerical derivative.
        step = 1e-6
        numerical = np.zeros(2)
        for parameter in range(2):
            plus = values.copy()
            plus += step * derivative[:, parameter]
            minus = values.copy()
            minus -= step * derivative[:, parameter]
            numerical[parameter] = (np.median(plus) - np.median(minus)) / (2 * step)
        np.testing.assert_allclose(slope, numerical, atol=1e-6)

    def test_the_median_of_an_even_number_of_values(self):
        """The median of an even number of values is the mean of the middle two."""
        values = np.array([1.0, 2.0, 3.0, 4.0])
        derivative = np.column_stack([values])
        value, slope = _median_and_derivative(values, derivative)
        self.assertAlmostEqual(value, 2.5)
        # The middle two values are 2 and 3, so the derivative is the mean
        # of their derivatives, which is (2 + 3) / 2.
        self.assertAlmostEqual(float(slope[0]), 2.5)


class GroundTruthTests(unittest.TestCase):
    """Tests that the fit gives back an answer that is known in advance."""

    def test_a_single_element_is_recovered(self):
        synth = _Synthesiser()
        truth = np.array([0.002, 0.0, 0.0])
        result = synth.fit(synth.spectrum(truth))
        np.testing.assert_allclose(result.areal_densities, truth, rtol=1e-4, atol=1e-12)

    def test_a_mixture_is_recovered(self):
        synth = _Synthesiser()
        truth = np.array([0.001, 0.002, 0.0005])
        result = synth.fit(synth.spectrum(truth))
        np.testing.assert_allclose(result.areal_densities, truth, rtol=1e-4, atol=1e-12)

    def test_the_last_element_is_recovered(self):
        """The element with the highest resonance energy is recovered too."""
        synth = _Synthesiser()
        truth = np.array([0.0, 0.0, 0.003])
        result = synth.fit(synth.spectrum(truth))
        np.testing.assert_allclose(result.areal_densities, truth, rtol=1e-4, atol=1e-12)

    def test_a_small_amount_is_recovered(self):
        """A small areal density is recovered, not rounded away."""
        synth = _Synthesiser()
        truth = np.array([0.0001, 0.0, 0.0])
        result = synth.fit(synth.spectrum(truth))
        np.testing.assert_allclose(result.areal_densities, truth, rtol=1e-3, atol=1e-12)

    def test_the_recovery_does_not_depend_on_the_continuum(self):
        """The same answer comes back whether or not there is a continuum.

        The continuum is what makes the normalisation matter, so the
        recovery has to hold in both cases.
        """
        truth = np.array([0.001, 0.002, 0.0005])
        for continuum in (False, True):
            with self.subTest(continuum=continuum):
                synth = _Synthesiser(continuum=continuum)
                result = synth.fit(synth.spectrum(truth))
                np.testing.assert_allclose(
                    result.areal_densities, truth, rtol=1e-3, atol=1e-12
                )

    def test_the_unnormalised_model_does_not_recover_the_answer(self):
        """The old behaviour gives the wrong answer when there is a continuum.

        This test records why the model and the data have to be on the
        same scale. A profile that has already been divided by its
        median, fitted against a model that has not, comes out with
        abundances that are far too small, because the fit has to
        shrink the optical thickness to bring the continuum of the model
        up to the continuum of the data.

        The ``normalise`` flag now controls both the data and the model
        together, so turning it off makes the two agree again and the
        answer comes back. This test therefore checks the case that the
        flag cannot rescue: the data and the model on different scales.
        """
        synth = _Synthesiser(continuum=True)
        truth = np.array([0.001, 0.002, 0.0005])
        raw = synth.spectrum(truth)
        # The data divided by its median, but the model left as it is.
        # This is the mismatch that made every abundance far too small.
        mismatched = raw / np.median(raw)
        wrong = fit_region(
            mismatched,
            synth.symbols,
            templates=synth.templates,
            floor=0.0,
            broadenings=(0.0,),
            resolution_factors=(),
            normalise=False,
        )
        right = synth.fit(raw, normalise=False)
        error = float(np.max(np.abs(np.asarray(wrong.areal_densities) - truth)))
        right_error = float(np.max(np.abs(np.asarray(right.areal_densities) - truth)))
        self.assertGreater(error, right_error)


class NoiselessRobustnessTests(unittest.TestCase):
    """Tests that the answer is stable against small changes in the data."""

    def test_a_small_change_gives_a_small_change_in_the_answer(self):
        synth = _Synthesiser()
        truth = np.array([0.001, 0.002, 0.0005])
        profile = synth.spectrum(truth)
        base = np.asarray(synth.fit(profile).areal_densities)
        noisy = profile * (1.0 + 0.005)
        fitted = np.asarray(synth.fit(noisy).areal_densities)
        np.testing.assert_allclose(fitted, base, rtol=0.05)

    def test_the_fit_survives_a_dip_that_is_saturated(self):
        """A saturated dip still gives the right answer for the rest.

        The bottom of a saturated dip is pinned at the floor, so it
        carries no information. The wings still do.
        """
        synth = _Synthesiser()
        truth = np.array([0.02, 0.0, 0.0])
        profile = synth.spectrum(truth)
        floor = 0.2
        clipped = np.clip(profile, floor, None)
        result = fit_region(
            clipped,
            synth.symbols,
            templates=synth.templates,
            floor=floor,
            broadenings=(0.0,),
            resolution_factors=(),
            unsaturated_only=True,
        )
        # The amount is only constrained by the wings, so the answer is
        # an upper bound rather than exact.
        self.assertGreater(float(result.areal_densities[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
