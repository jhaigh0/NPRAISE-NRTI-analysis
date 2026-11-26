"""Tests for the synthetic spectrum generator."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_manipulation.dictionary import Dictionary, DictionaryEntry
from data_manipulation.synthesize import (
    DEFAULT_CORRECTION_WINDOW,
    SynthesisConfig,
    SynthesisResult,
    SyntheticGenerator,
    _best_fit_density,
    _running_median,
    main,
)


def _make_dictionary(path: Path, symbols=("Ag", "Au")) -> None:
    """Write a small dictionary of measured spectra to test with."""
    edges = np.logspace(3.0, 5.7, 64)
    centres = np.sqrt(edges[:-1] * edges[1:])
    entries = []
    for index, symbol in enumerate(symbols):
        # a dip in the middle of the range, so the profile is not flat
        profile = np.ones_like(centres)
        profile[20:26] -= 0.3
        entries.append(
            DictionaryEntry(
                name=f"{symbol}/{symbol}",
                profile=profile,
                isotopes=[symbol],
                is_background=False,
                n_samples=1,
                source="test",
            )
        )
        entries.append(
            DictionaryEntry(
                name=f"{symbol}/background",
                profile=np.full_like(centres, 0.2),
                isotopes=[],
                is_background=True,
                n_samples=1,
                source="test",
            )
        )
    dictionary = Dictionary(entries=entries, x_bins=edges)
    dictionary.save(path)


class SynthesisConfigTests(unittest.TestCase):
    """Tests for the configuration of the generator."""

    def test_the_defaults_are_valid(self):
        SynthesisConfig().validate()

    def test_an_empty_range_raises(self):
        config = SynthesisConfig(density_range=(1.0e-3, 1.0e-5))
        with self.assertRaises(ValueError):
            config.validate()

    def test_an_equal_range_is_allowed(self):
        SynthesisConfig(count_range=(100.0, 100.0)).validate()

    def test_a_negative_range_raises(self):
        config = SynthesisConfig(count_range=(-1.0, 100.0))
        with self.assertRaises(ValueError):
            config.validate()

    def test_a_negative_detector_width_raises(self):
        config = SynthesisConfig(detector_width=-0.01)
        with self.assertRaises(ValueError):
            config.validate()

    def test_a_zero_refinement_raises(self):
        config = SynthesisConfig(refinement=0)
        with self.assertRaises(ValueError):
            config.validate()


class RunningMedianTests(unittest.TestCase):
    """Tests for the running median."""

    def test_a_flat_series_is_unchanged(self):
        values = np.ones(50)
        np.testing.assert_allclose(_running_median(values, 11), values)

    def test_a_spike_is_removed(self):
        values = np.ones(50)
        values[25] = 100.0
        smoothed = _running_median(values, 11)
        self.assertLess(smoothed[25], 2.0)

    def test_the_length_is_unchanged(self):
        values = np.random.default_rng(0).normal(size=37)
        self.assertEqual(_running_median(values, 7).shape, values.shape)


class BestFitDensityTests(unittest.TestCase):
    """Tests for the fit of the areal density."""

    def test_the_density_is_recovered(self):
        model = np.linspace(0.0, 10.0, 100)
        density = 2.0e-3
        measured = np.exp(-density * model)
        fitted = _best_fit_density(measured, model)
        self.assertIsNotNone(fitted)
        self.assertAlmostEqual(fitted, density, delta=1.0e-4)

    def test_a_flat_measurement_gives_a_small_density(self):
        model = np.linspace(0.0, 10.0, 100)
        fitted = _best_fit_density(np.ones(100), model)
        self.assertIsNotNone(fitted)
        self.assertLess(fitted, 1.0e-5)


class SyntheticGeneratorTests(unittest.TestCase):
    """Tests for the generator itself."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dictionary_path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(cls.dictionary_path)
        cls.generator = SyntheticGenerator.from_dictionary(cls.dictionary_path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_the_brightness_comes_from_the_measurement(self):
        self.assertIn("Ag", self.generator.brightness)
        self.assertIn("Au", self.generator.brightness)
        self.assertAlmostEqual(self.generator.brightness["Ag"], 1.0, places=6)

    def test_the_background_is_not_an_element(self):
        self.assertNotIn("background", self.generator.brightness)

    def test_the_grid_matches_the_dictionary(self):
        dictionary = Dictionary.load(self.dictionary_path)
        np.testing.assert_allclose(self.generator.edges, dictionary.x_bins)
        self.assertEqual(self.generator.centres.size, len(dictionary.x_bins) - 1)

    def test_the_cross_section_has_the_right_shape(self):
        cross_section = self.generator.cross_section("Ag")
        self.assertEqual(cross_section.shape, self.generator.centres.shape)
        self.assertTrue(np.all(cross_section >= 0.0))

    def test_an_unknown_element_raises(self):
        with self.assertRaises(ValueError):
            self.generator.cross_section("Xx")

    def test_the_generated_spectra_have_the_right_shape(self):
        result = self.generator.generate("Ag", n_samples=7, seed=0)
        self.assertIsInstance(result, SynthesisResult)
        self.assertEqual(result.spectra.shape, (7, self.generator.centres.size))
        self.assertEqual(result.densities.shape, (7,))
        self.assertEqual(result.counts.shape, (7,))
        self.assertEqual(result.brightness.shape, (7,))

    def test_the_spectra_are_not_negative(self):
        result = self.generator.generate("Ag", n_samples=20, seed=0)
        self.assertTrue(np.all(result.spectra >= 0.0))

    def test_the_same_seed_gives_the_same_spectra(self):
        first = self.generator.generate("Ag", n_samples=10, seed=3)
        second = self.generator.generate("Ag", n_samples=10, seed=3)
        np.testing.assert_array_equal(first.spectra, second.spectra)

    def test_a_different_seed_gives_different_spectra(self):
        first = self.generator.generate("Ag", n_samples=10, seed=3)
        second = self.generator.generate("Ag", n_samples=10, seed=4)
        self.assertFalse(np.array_equal(first.spectra, second.spectra))

    def test_the_densities_are_in_the_configured_range(self):
        config = SynthesisConfig(density_range=(1.0e-4, 1.0e-3))
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path, config=config
        )
        result = generator.generate("Ag", n_samples=50, seed=0)
        self.assertTrue(np.all(result.densities >= 1.0e-4))
        self.assertTrue(np.all(result.densities <= 1.0e-3))

    def test_a_fixed_density_is_used_for_every_spectrum(self):
        result = self.generator.generate("Ag", n_samples=5, seed=0, density=2.0e-4)
        np.testing.assert_allclose(result.densities, 2.0e-4)

    def test_the_transmission_law_holds(self):
        # with a very high count level the noise is negligible, so the
        # spectrum is the transmission law
        config = SynthesisConfig(count_range=(1.0e9, 1.0e9))
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path, config=config
        )
        result = generator.generate("Ag", n_samples=1, seed=0, density=1.0e-3)
        cross_section = generator.cross_section("Ag")
        # the brightness of the measured spectrum is one, so the only
        # factor left is the brightness multiplier of the sample
        expected = result.brightness[0] * np.exp(-1.0e-3 * cross_section)
        np.testing.assert_allclose(result.spectra[0], expected, rtol=1.0e-3)

    def test_the_brightness_multiplier_is_applied(self):
        config = SynthesisConfig(
            count_range=(1.0e9, 1.0e9), brightness_range=(2.0, 2.0)
        )
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path, config=config
        )
        result = generator.generate("Ag", n_samples=1, seed=0, density=1.0e-3)
        cross_section = generator.cross_section("Ag")
        expected = 2.0 * np.exp(-1.0e-3 * cross_section)
        np.testing.assert_allclose(result.spectra[0], expected, rtol=1.0e-3)

    def test_a_thicker_sample_has_deeper_dips(self):
        thin = self.generator.generate("Ag", n_samples=1, seed=0, density=1.0e-5)
        thick = self.generator.generate("Ag", n_samples=1, seed=0, density=1.0e-2)
        self.assertLess(thick.spectra[0].min(), thin.spectra[0].min())

    def test_zero_samples_raises(self):
        with self.assertRaises(ValueError):
            self.generator.generate("Ag", n_samples=0)

    def test_an_unmeasured_element_raises(self):
        with self.assertRaises(ValueError):
            self.generator.generate("Xx", n_samples=5)

    def test_the_mixture_is_between_its_parts(self):
        result = self.generator.generate_mixture(
            ["Ag", "Au"], [0.5, 0.5], n_samples=5, seed=0
        )
        self.assertEqual(result.spectra.shape, (5, self.generator.centres.size))
        self.assertEqual(result.symbol, "Ag+Au")

    def test_the_mixture_of_one_element_is_that_element(self):
        mixed = self.generator.generate_mixture(["Ag"], [1.0], n_samples=1, seed=0)
        single = self.generator.generate("Ag", n_samples=1, seed=0)
        np.testing.assert_allclose(mixed.spectra, single.spectra, rtol=1.0e-9)

    def test_mismatched_mixture_lengths_raise(self):
        with self.assertRaises(ValueError):
            self.generator.generate_mixture(["Ag", "Au"], [1.0], n_samples=5)

    def test_a_negative_mixture_fraction_raises(self):
        with self.assertRaises(ValueError):
            self.generator.generate_mixture(["Ag", "Au"], [1.0, -0.5], n_samples=5)

    def test_an_empty_mixture_raises(self):
        with self.assertRaises(ValueError):
            self.generator.generate_mixture([], [], n_samples=5)

    def test_the_correction_is_off_by_default(self):
        self.assertIsNone(SynthesisConfig().correction_window)

    def test_the_correction_changes_the_cross_section(self):
        plain = SyntheticGenerator.from_dictionary(self.dictionary_path)
        corrected = SyntheticGenerator.from_dictionary(
            self.dictionary_path,
            config=SynthesisConfig(correction_window=DEFAULT_CORRECTION_WINDOW),
        )
        plain_section = plain.cross_section("Ag")
        corrected_section = corrected.cross_section("Ag")
        self.assertFalse(np.allclose(plain_section, corrected_section))

    def test_the_correction_keeps_the_cross_section_positive(self):
        corrected = SyntheticGenerator.from_dictionary(
            self.dictionary_path,
            config=SynthesisConfig(correction_window=DEFAULT_CORRECTION_WINDOW),
        )
        self.assertTrue(np.all(corrected.cross_section("Ag") >= 0.0))


class CommandLineTests(unittest.TestCase):
    """Tests for the command line interface."""

    def test_the_files_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            dictionary_path = Path(tmp) / "dictionary.npz"
            _make_dictionary(dictionary_path)
            output = Path(tmp) / "out"
            code = main(
                [
                    "--dictionary",
                    str(dictionary_path),
                    "--output-dir",
                    str(output),
                    "--n-samples",
                    "5",
                ]
            )
            self.assertEqual(code, 0)
            written = sorted(output.glob("*.npz"))
            self.assertEqual(len(written), 2)
            with np.load(written[0], allow_pickle=True) as data:
                self.assertIn("spectra_samples", data)
                self.assertIn("x_bins", data)
                self.assertEqual(data["spectra_samples"].shape[0], 5)

    def test_a_missing_dictionary_returns_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = main(
                [
                    "--dictionary",
                    str(Path(tmp) / "missing.npz"),
                    "--output-dir",
                    str(Path(tmp) / "out"),
                ]
            )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
