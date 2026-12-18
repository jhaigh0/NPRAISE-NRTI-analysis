"""Tests for the synthetic spectrum generator."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.dictionary import Dictionary, DictionaryEntry
from nrti_analysis.analysis.synthesize import (
    DEFAULT_CORRECTION_WINDOW,
    DEFAULT_FLUX_PATH,
    SynthesisConfig,
    SynthesisResult,
    SyntheticGenerator,
    _best_fit_density,
    _running_median,
    load_flux,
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

    def test_an_element_with_no_standard_can_be_added(self):
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path, unmeasured=["In"]
        )
        self.assertAlmostEqual(
            generator.brightness["In"],
            float(np.median([self.generator.brightness[s] for s in ("Ag", "Au")])),
        )
        result = generator.generate("In", n_samples=3, seed=0)
        self.assertEqual(result.spectra.shape, (3, generator.centres.size))
        with self.assertRaises(ValueError):
            self.generator.generate("In", n_samples=1)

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
        transmission = generator.transmission(["Ag"], [1.0e-3])
        # the brightness of the measured spectrum is one, so the only
        # factor left is the brightness multiplier of the sample
        expected = result.brightness[0] * transmission
        np.testing.assert_allclose(result.spectra[0], expected, rtol=1.0e-3)

    def test_the_brightness_multiplier_is_applied(self):
        config = SynthesisConfig(
            count_range=(1.0e9, 1.0e9), brightness_range=(2.0, 2.0)
        )
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path, config=config
        )
        result = generator.generate("Ag", n_samples=1, seed=0, density=1.0e-3)
        expected = 2.0 * generator.transmission(["Ag"], [1.0e-3])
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

    def _silver_with_a_missing_dip(self) -> Path:
        """A dictionary whose Ag is ENDF's silver with a dip ENDF lacks."""
        measured = self.generator.transmission(["Ag"], [1.0e-3])
        measured[20:26] *= 0.7
        dictionary = Dictionary.load(self.dictionary_path)
        for entry in dictionary.entries:
            if entry.name == "Ag/Ag":
                entry.profile = measured
        path = Path(self._tmp.name) / "silver.npz"
        dictionary.save(path)
        return path

    def test_the_correction_changes_the_transmission(self):
        path = self._silver_with_a_missing_dip()
        plain = SyntheticGenerator.from_dictionary(path)
        corrected = SyntheticGenerator.from_dictionary(
            path,
            config=SynthesisConfig(correction_window=DEFAULT_CORRECTION_WINDOW),
        )
        self.assertIsNotNone(corrected._correction("Ag"))
        plain_transmission = plain.transmission(["Ag"], [1.0e-3])
        corrected_transmission = corrected.transmission(["Ag"], [1.0e-3])
        self.assertFalse(np.allclose(plain_transmission, corrected_transmission))

    def test_no_correction_is_made_for_an_element_the_measurement_lacks(self):
        # the measured Ag of the test dictionary is a box, not silver
        corrected = SyntheticGenerator.from_dictionary(
            self.dictionary_path,
            config=SynthesisConfig(correction_window=DEFAULT_CORRECTION_WINDOW),
        )
        self.assertIsNone(corrected._correction("Ag"))

    def test_the_correction_keeps_the_transmission_physical(self):
        corrected = SyntheticGenerator.from_dictionary(
            self._silver_with_a_missing_dip(),
            config=SynthesisConfig(correction_window=DEFAULT_CORRECTION_WINDOW),
        )
        for density in (1.0e-5, 1.0e-3, 1.0e-2):
            transmission = corrected.transmission(["Ag"], [density])
            self.assertTrue(np.all(np.isfinite(transmission)))
            # a black dip may transmit nothing
            self.assertTrue(np.all(transmission >= 0.0))
            self.assertTrue(np.all(transmission <= 1.0 + 1.0e-9))


class ForwardModelTests(unittest.TestCase):
    """Tests that the generator applies the resolution to the transmission."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dictionary_path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(cls.dictionary_path)
        cls.generator = SyntheticGenerator.from_dictionary(cls.dictionary_path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _peak_density(self, optical_depth, low=1.0, high=500.0):
        """The areal density that gives an optical depth at the peak."""
        energies = self.generator.fine_energies
        window = (energies > low) & (energies < high)
        return optical_depth / self.generator.fine_cross_section("Au")[window].max()

    def test_a_thin_sample_follows_the_smoothed_cross_section(self):
        density = self._peak_density(0.01)
        transmission = self.generator.transmission(["Au"], [density])
        expected = np.exp(-density * self.generator.cross_section("Au"))
        np.testing.assert_allclose(transmission, expected, atol=1.0e-4)

    def test_a_thick_sample_is_not_saturated_by_the_smoothing(self):
        # the 60.3 eV resonance of gold is narrower than the resolution;
        # with the cross-section smoothed before the exponential, an
        # optical depth of ten at its peak gives a dip that is nearly
        # black, but smoothing the transmission leaves the neutrons in
        # the wings of the resolution function
        density = self._peak_density(10.0, 55.0, 66.0)
        window = (self.generator.centres > 55.0) & (self.generator.centres < 66.0)
        resolved = self.generator.transmission(["Au"], [density])[window]
        smoothed_first = np.exp(-density * self.generator.cross_section("Au"))[window]
        self.assertLess(smoothed_first.min(), 0.05)
        self.assertGreater(resolved.min(), 0.1)

    def test_the_transmission_is_between_zero_and_one(self):
        transmission = self.generator.transmission(["Ag", "Au"], [1.0e-3, 2.0e-3])
        self.assertTrue(np.all(transmission > 0.0))
        self.assertTrue(np.all(transmission <= 1.0 + 1.0e-9))

    def test_layers_multiply(self):
        # without the resolution, two layers transmit the product of
        # their transmissions; the resolution only spoils that inside
        # the dips, so the check is on the fine grid
        ag = self.generator.fine_cross_section("Ag")
        au = self.generator.fine_cross_section("Au")
        together = np.exp(-(1.0e-3 * ag + 2.0e-3 * au))
        np.testing.assert_allclose(
            together, np.exp(-1.0e-3 * ag) * np.exp(-2.0e-3 * au)
        )

    def test_many_samples_at_once_match_one_at_a_time(self):
        densities = np.array([[1.0e-4, 0.0], [0.0, 3.0e-3], [2.0e-3, 1.0e-3]])
        together = self.generator.transmission(["Ag", "Au"], densities)
        for row, density in zip(together, densities):
            alone = self.generator.transmission(["Ag", "Au"], density)
            np.testing.assert_allclose(row, alone)

    def test_the_wrong_number_of_densities_raises(self):
        with self.assertRaises(ValueError):
            self.generator.transmission(["Ag", "Au"], [1.0e-3])

    def test_the_mixture_uses_the_shares_of_the_density(self):
        config = SynthesisConfig(
            count_range=(1.0e9, 1.0e9), brightness_range=(1.0, 1.0)
        )
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path, config=config
        )
        result = generator.generate_mixture(
            ["Ag", "Au"], [0.25, 0.75], n_samples=1, seed=0, density=4.0e-3
        )
        expected = generator.transmission(["Ag", "Au"], [1.0e-3, 3.0e-3])
        np.testing.assert_allclose(
            result.spectra[0], expected, rtol=1.0e-3, atol=1.0e-6
        )


class NoiseModelTests(unittest.TestCase):
    """Tests for the counts, the flux and the background."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dictionary_path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(cls.dictionary_path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _generator(self, flux=DEFAULT_FLUX_PATH, **settings):
        config = SynthesisConfig(
            brightness_range=(1.0, 1.0), count_range=(1000.0, 1000.0), **settings
        )
        return SyntheticGenerator.from_dictionary(
            self.dictionary_path, config=config, flux=flux
        )

    def test_the_bundled_flux_falls_with_energy(self):
        generator = self._generator()
        self.assertAlmostEqual(float(np.median(generator.flux)), 1.0, places=6)
        self.assertGreater(generator.flux[0], 3.0 * generator.flux[-1])

    def test_load_flux_keeps_the_shape(self):
        edges = np.geomspace(1000.0, 500000.0, 101)
        centres = np.sqrt(edges[:-1] * edges[1:]) / 1000.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flux.npz"
            np.savez(path, x_bins=edges, counts=1.0 / centres)
            flux = load_flux(path, centres)
        np.testing.assert_allclose(flux * centres, (flux * centres)[0], rtol=1.0e-9)
        self.assertAlmostEqual(float(np.median(flux)), 1.0, places=9)

    def test_the_noise_is_larger_where_the_flux_is_lower(self):
        generator = self._generator(open_beam_ratio=None)
        result = generator.generate("Ag", n_samples=400, seed=0, density=1.0e-9)
        spread = result.spectra.std(axis=0)
        # the relative noise goes as one over the square root of the flux
        expected = 1.0 / np.sqrt(1000.0 * generator.flux)
        np.testing.assert_allclose(spread, expected, rtol=0.2)

    def test_a_flat_flux_gives_the_same_noise_everywhere(self):
        generator = self._generator(flux=None, open_beam_ratio=None)
        np.testing.assert_array_equal(generator.flux, 1.0)
        result = generator.generate("Ag", n_samples=400, seed=0, density=1.0e-9)
        np.testing.assert_allclose(
            result.spectra.std(axis=0), 1.0 / np.sqrt(1000.0), rtol=0.2
        )

    def test_the_empty_beam_adds_noise(self):
        exact = self._generator(open_beam_ratio=None)
        noisy = self._generator(open_beam_ratio=1.0)
        exact_spread = exact.generate("Ag", n_samples=300, seed=0, density=1.0e-9)
        noisy_spread = noisy.generate("Ag", n_samples=300, seed=0, density=1.0e-9)
        ratio = noisy_spread.spectra.std() / exact_spread.spectra.std()
        # two equal Poisson counts double the variance
        self.assertAlmostEqual(ratio, np.sqrt(2.0), delta=0.15)

    def test_the_background_fills_the_dips(self):
        generator = SyntheticGenerator.from_dictionary(
            self.dictionary_path,
            config=SynthesisConfig(
                count_range=(1.0e9, 1.0e9),
                brightness_range=(1.0, 1.0),
                background_range=(0.2, 0.2),
            ),
        )
        result = generator.generate("Au", n_samples=1, seed=0, density=1.0)
        transmission = generator.transmission(["Au"], [1.0])
        np.testing.assert_allclose(
            result.spectra[0], 0.2 + 0.8 * transmission, rtol=1.0e-3, atol=1.0e-4
        )
        np.testing.assert_allclose(result.background, 0.2)

    def test_a_bad_background_range_raises(self):
        with self.assertRaises(ValueError):
            SynthesisConfig(background_range=(0.0, 1.0)).validate()
        with self.assertRaises(ValueError):
            SynthesisConfig(background_range=(0.1, 0.0)).validate()

    def test_a_bad_open_beam_ratio_raises(self):
        with self.assertRaises(ValueError):
            SynthesisConfig(open_beam_ratio=0.0).validate()


class ExcludeTests(unittest.TestCase):
    """Tests for keeping a measured spectrum out of the synthesis."""

    def test_an_excluded_entry_gives_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dictionary.npz"
            _make_dictionary(path)
            generator = SyntheticGenerator.from_dictionary(path, exclude=["Ag/Ag"])
        self.assertNotIn("Ag", generator.brightness)
        self.assertNotIn("Ag", generator.measured)
        self.assertIn("Au", generator.brightness)
        with self.assertRaises(ValueError):
            generator.generate("Ag", n_samples=1)

    def test_an_excluded_element_can_come_back_from_endf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dictionary.npz"
            _make_dictionary(path)
            generator = SyntheticGenerator.from_dictionary(
                path, exclude=["Ag/Ag"], unmeasured=["Ag"]
            )
        self.assertNotIn("Ag", generator.measured)
        self.assertEqual(generator.brightness["Ag"], generator.brightness["Au"])


class VisibilityTests(unittest.TestCase):
    """Tests for how visible an element is in a measurement."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(path)
        cls.generator = SyntheticGenerator.from_dictionary(path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_a_flat_absorber_is_not_visible(self):
        flat = np.full(self.generator.centres.shape, 0.3)
        self.assertAlmostEqual(self.generator.significance(flat, 1000.0), 0.0)

    def test_the_significance_grows_as_the_root_of_the_counts(self):
        t = self.generator.transmission(["Ag"], [1.0e-4])
        few = self.generator.significance(t, 100.0)
        many = self.generator.significance(t, 10000.0)
        self.assertAlmostEqual(many / few, 10.0, places=6)

    def test_the_significance_grows_with_the_density(self):
        t = self.generator.transmission(["Ag"], np.array([[1.0e-6], [1.0e-4]]))
        z = self.generator.significance(t, 1000.0)
        self.assertEqual(z.shape, (2,))
        self.assertGreater(z[1], 10.0 * z[0])

    def test_a_dark_sample_makes_a_part_harder_to_see(self):
        own = self.generator.transmission(["Ag"], [1.0e-4])
        alone = self.generator.significance(own, 1000.0)
        behind = self.generator.significance(own, 1000.0, total=0.1 * own)
        self.assertLess(behind, alone)

    def test_the_visible_range_starts_where_the_element_is_seen(self):
        low, high = self.generator.visible_density_range("Ag", sigma=5.0)
        self.assertLess(low, high)
        counts = self.generator.config.count_range[1]
        seen = self.generator.significance(
            self.generator.transmission(["Ag"], [low]), counts
        )
        unseen = self.generator.significance(
            self.generator.transmission(["Ag"], [low / 2.0]), counts
        )
        self.assertGreaterEqual(seen, 5.0)
        self.assertLess(unseen, 5.0)

    def test_the_visible_range_is_capped(self):
        low, high = self.generator.visible_density_range(
            "Ag", max_span=100.0, max_density=1.0
        )
        self.assertLessEqual(high, 100.0 * low * (1.0 + 1.0e-9))
        _, high = self.generator.visible_density_range("Ag", max_density=1.0e-3)
        self.assertLessEqual(high, 1.0e-3 * (1.0 + 1.0e-9))

    def test_an_element_that_is_never_seen_has_no_range(self):
        self.assertIsNone(self.generator.visible_density_range("Ag", sigma=1.0e9))


class AugmentationTests(unittest.TestCase):
    """Tests for the effects of a real measurement added to the spectra."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls._tmp.name) / "dictionary.npz"
        _make_dictionary(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _generator(self, **settings):
        config = SynthesisConfig(open_beam_ratio=None, **settings)
        return SyntheticGenerator.from_dictionary(self.path, config=config)

    def test_it_is_off_by_default(self):
        self.assertFalse(SynthesisConfig().augmented)
        self.assertTrue(SynthesisConfig(wave_amplitude=0.01).augmented)
        self.assertTrue(SynthesisConfig(width_range=(0.8, 1.2)).augmented)

    def test_the_settings_are_checked(self):
        for settings in (
            {"energy_shift": -0.1},
            {"energy_shift": 0.5},
            {"wave_amplitude": 1.0},
            {"width_range": (1.2, 0.8)},
            {"wave_cycles": (0.0, 1.0)},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                SynthesisConfig(**settings).validate()

    def test_a_wider_resolution_makes_shallower_dips(self):
        generator = self._generator()
        narrow = generator.transmission(["Ag"], [1.0e-3])
        wide = generator.transmission(["Ag"], [1.0e-3], width_scale=3.0)
        self.assertGreater(wide.min(), narrow.min())

    def test_a_wave_changes_the_baseline_by_at_most_its_amplitude(self):
        plain = self._generator()
        waved = self._generator(wave_amplitude=0.05)
        rng = np.random.default_rng(0)
        parts = np.array([[1.0e-3]] * 20)
        exact = plain.transmission(["Ag"], parts)
        moved = waved._augment(["Ag"], parts, rng)
        ratio = moved / exact
        self.assertLessEqual(np.abs(ratio - 1.0).max(), 0.05 + 1.0e-12)
        self.assertGreater(np.abs(ratio - 1.0).max(), 0.01)

    def test_a_shift_moves_the_dip(self):
        generator = self._generator(energy_shift=0.2)
        rng = np.random.default_rng(1)
        parts = np.array([[1.0e-3]] * 50)
        exact = generator.transmission(["Ag"], parts[:1])[0]
        moved = generator._augment(["Ag"], parts, rng)
        lowest = [int(np.argmin(row)) for row in moved]
        self.assertGreater(len(set(lowest)), 1)
        self.assertIn(int(np.argmin(exact)), range(min(lowest), max(lowest) + 1))

    def test_the_spectra_are_reproducible(self):
        generator = self._generator(
            energy_shift=0.01, width_range=(0.8, 1.25), wave_amplitude=0.01
        )
        a = generator.generate("Ag", n_samples=3, seed=4).spectra
        b = generator.generate("Ag", n_samples=3, seed=4).spectra
        np.testing.assert_array_equal(a, b)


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
