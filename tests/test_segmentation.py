"""Tests for finding the regions of an imaging run with distinct spectra."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

from nrti_analysis.analysis.fit_abundances import _load_spectra
from nrti_analysis.analysis.segmentation import (
    BOUNDARY,
    DARK,
    RegionSpectrum,
    SegmentationConfig,
    absorb_small_regions,
    as_image,
    beam_mask,
    compare_spectra,
    compare_thickness,
    find_mixtures,
    group_sections,
    has_dips,
    lies_between,
    majority_filter,
    map_pixels,
    mixture_fit,
    open_level,
    penumbra_mask,
    pixel_separation,
    pseudo_counts,
    save_segmentation,
    section_map,
    segment,
    segment_normalised,
    signal_directions,
    sum_region,
    whitened_residuals,
)

SIZE = 48
N_BINS = 240
BINS = np.arange(N_BINS)


def _dips(centres, depth, width=2.5):
    """A transmission with Gaussian dips at the given bins."""
    optical_depth = sum(
        depth * np.exp(-0.5 * ((BINS - c) / width) ** 2) for c in centres
    )
    return np.exp(-optical_depth)


MATERIAL_A = 0.95 * _dips([30, 90, 170], 2.0)
MATERIAL_B = 0.93 * _dips([55, 130, 200], 1.5)
OPEN = np.ones(N_BINS)


def _scene(rng, counts=50.0, blur=0.0):
    """A synthetic sample/empty pair with three areas and a dark border.

    The beam is a square in the middle. Inside it there is open beam, a
    rectangle of material A and a smaller square of material B.

    Returns:
        The sample and empty counts (rows, cols, bins), and the coverage of
        each area (open, A, B) as images.
    """
    rows, cols = np.mgrid[:SIZE, :SIZE]
    beam = (rows >= 6) & (rows < 42) & (cols >= 6) & (cols < 42)
    a = ((rows >= 10) & (rows < 38) & (cols >= 10) & (cols < 24)).astype(float)
    b = ((rows >= 14) & (rows < 26) & (cols >= 28) & (cols < 38)).astype(float)
    if blur:
        a = ndimage.gaussian_filter(a, blur)
        b = ndimage.gaussian_filter(b, blur)
    open_ = np.clip(1.0 - a - b, 0.0, 1.0)
    flux = np.where(beam, counts, 0.3)[..., None] * np.linspace(2.0, 0.5, N_BINS)
    transmission = (
        open_[..., None] * OPEN + a[..., None] * MATERIAL_A + b[..., None] * MATERIAL_B
    )
    empty = rng.poisson(flux).astype(float)
    sample = rng.poisson(flux * transmission).astype(float)
    return sample, empty, (open_ * beam, a * beam, b * beam), beam


def _overlap(found, truth):
    """Intersection over union of two masks."""
    return np.sum(found & truth) / max(np.sum(found | truth), 1)


class BuildingBlockTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_the_beam_is_found_from_the_empty_run(self):
        _, empty, _, beam = _scene(self.rng)
        self.assertGreater(_overlap(beam_mask(empty), beam), 0.98)

    def test_the_residuals_of_one_material_are_unit_noise(self):
        flux = np.full((400, N_BINS), 30.0)
        empty = self.rng.poisson(flux).astype(float)
        sample = self.rng.poisson(flux * MATERIAL_A).astype(float)
        transmission = sample.sum(0) / empty.sum(0)
        z = whitened_residuals(sample, empty, transmission)
        self.assertAlmostEqual(float(np.mean(z)), 0.0, delta=0.02)
        self.assertAlmostEqual(float(np.var(z)), 1.0, delta=0.05)

    def test_one_material_has_no_signal_direction(self):
        flux = np.full((SIZE, SIZE, N_BINS), 30.0)
        empty = self.rng.poisson(flux).astype(float)
        sample = self.rng.poisson(flux * MATERIAL_A).astype(float)
        beam = np.ones((SIZE, SIZE), dtype=bool)
        transmission = sample[beam].sum(0) / empty[beam].sum(0)
        directions, eigenvalues, edge = signal_directions(
            sample, empty, beam, transmission, 3
        )
        self.assertEqual(directions.shape[0], 0)
        self.assertLess(eigenvalues[0], edge)

    def test_two_materials_give_a_signal_direction(self):
        sample, empty, _, _ = _scene(self.rng)
        beam = beam_mask(empty)
        transmission = sample[beam].sum(0) / empty[beam].sum(0)
        directions, _, _ = signal_directions(sample, empty, beam, transmission, 3)
        self.assertGreaterEqual(directions.shape[0], 1)

    def test_the_same_material_compares_as_the_same(self):
        flux = np.full((2, N_BINS), 3000.0)
        empty = self.rng.poisson(flux).astype(float)
        sample = self.rng.poisson(flux * MATERIAL_A).astype(float)
        chi2, dof = compare_spectra(sample[0], empty[0], sample[1], empty[1])
        self.assertEqual(dof, N_BINS)
        self.assertLess(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))

    def _level_pair(self):
        flux = np.full(N_BINS, 3000.0)
        return (
            self.rng.poisson(flux * MATERIAL_A).astype(float),
            self.rng.poisson(flux).astype(float),
            self.rng.poisson(0.9 * flux * MATERIAL_A).astype(float),
            self.rng.poisson(flux).astype(float),
        )

    def test_a_difference_in_level_is_a_difference(self):
        # a broadly absorbing layer lowers the level of the whole spectrum
        chi2, dof = compare_spectra(*self._level_pair())
        self.assertGreater(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))

    def test_a_difference_in_level_can_be_ignored(self):
        chi2, dof = compare_spectra(*self._level_pair(), allow_scale=True)
        self.assertEqual(dof, N_BINS - 1)
        self.assertLess(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))

    def test_a_broad_absorber_is_found_in_single_pixels(self):
        # a 5 % broadband drop, as from the 1/v tail of Gd, is invisible
        # when each pixel's level is divided out but clear when it is kept
        flux = np.full((SIZE, SIZE, N_BINS), 50.0)
        transmission = np.ones((SIZE, SIZE, N_BINS))
        transmission[:, : SIZE // 2] *= 0.95
        empty = self.rng.poisson(flux).astype(float)
        sample = self.rng.poisson(flux * transmission).astype(float)
        beam = np.ones((SIZE, SIZE), dtype=bool)
        common = sample[beam].sum(0) / empty[beam].sum(0)
        kept, _, _ = signal_directions(sample, empty, beam, common, 1)
        divided, _, _ = signal_directions(
            sample, empty, beam, common, 1, pixel_scale=True
        )
        self.assertEqual(kept.shape[0], 1)
        self.assertEqual(divided.shape[0], 0)

    def test_different_materials_compare_as_different(self):
        flux = np.full(N_BINS, 3000.0)
        empty = self.rng.poisson(flux).astype(float)
        chi2, _dof = compare_spectra(
            self.rng.poisson(flux * MATERIAL_A).astype(float),
            empty,
            self.rng.poisson(flux * MATERIAL_B).astype(float),
            self.rng.poisson(flux).astype(float),
        )
        self.assertGreater(chi2, 10.0)

    def test_an_edge_is_explained_as_a_mixture(self):
        flux = np.full(N_BINS, 5000.0)

        def counts(t):
            return self.rng.poisson(flux * t).astype(float), self.rng.poisson(
                flux
            ).astype(float)

        edge = counts(0.4 * MATERIAL_A + 0.6 * OPEN)
        chi2, weights = mixture_fit(edge, [counts(MATERIAL_A), counts(OPEN)])
        self.assertLess(chi2, 1.2)
        self.assertAlmostEqual(weights[0], 0.4, delta=0.05)

    def test_a_material_is_not_explained_by_its_own_edge(self):
        flux = np.full(N_BINS, 5000.0)

        def counts(t):
            return self.rng.poisson(flux * t).astype(float), self.rng.poisson(
                flux
            ).astype(float)

        edge = counts(0.4 * MATERIAL_A + 0.6 * OPEN)
        chi2, _ = mixture_fit(counts(MATERIAL_A), [edge, counts(OPEN)])
        self.assertGreater(chi2, 2.0)

    def test_a_different_material_is_not_a_mixture(self):
        flux = np.full(N_BINS, 5000.0)

        def counts(t):
            return self.rng.poisson(flux * t).astype(float), self.rng.poisson(
                flux
            ).astype(float)

        chi2, _ = mixture_fit(counts(MATERIAL_B), [counts(MATERIAL_A), counts(OPEN)])
        self.assertGreater(chi2, 2.0)

    def _pair(self, ta, tb, flux=5000.0):
        flux = np.full(N_BINS, flux)
        return (
            self.rng.poisson(flux * ta).astype(float),
            self.rng.poisson(flux).astype(float),
            self.rng.poisson(flux * tb).astype(float),
            self.rng.poisson(flux).astype(float),
        )

    def test_a_thicker_layer_is_the_same_material(self):
        chi2, dof = compare_thickness(*self._pair(MATERIAL_A**1.6, MATERIAL_A))
        self.assertLess(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))
        chi2, _ = compare_spectra(*self._pair(MATERIAL_A**1.6, MATERIAL_A))
        self.assertGreater(chi2, 2.0)

    def test_open_beam_is_not_a_thin_material(self):
        chi2, _ = compare_thickness(*self._pair(OPEN, MATERIAL_A))
        self.assertGreater(chi2, 2.0)

    def test_an_extra_broad_absorber_is_not_a_change_of_thickness(self):
        chi2, _ = compare_thickness(
            *self._pair(0.97 * MATERIAL_A, MATERIAL_A, flux=20000.0)
        )
        self.assertGreater(chi2, 2.0)

    def test_a_different_material_is_not_a_change_of_thickness(self):
        chi2, _ = compare_thickness(*self._pair(MATERIAL_B, MATERIAL_A))
        self.assertGreater(chi2, 2.0)

    def test_a_rim_with_more_background_is_the_same_material(self):
        # The rim of a foil sees a little of the blurred open beam, which
        # fills in its black resonances.
        rim = (MATERIAL_A + 0.08 * OPEN) / 1.08
        pair = self._pair(rim, MATERIAL_A, flux=20000.0)
        chi2, dof = compare_thickness(*pair)
        self.assertGreater(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))
        chi2, dof = compare_thickness(*pair, reference=OPEN)
        self.assertLess(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))

    def test_a_hole_is_not_background(self):
        hole = 0.6 * MATERIAL_A + 0.4 * OPEN
        chi2, _ = compare_thickness(
            *self._pair(hole, MATERIAL_A, flux=20000.0), reference=OPEN
        )
        self.assertGreater(chi2, 2.0)

    def test_background_does_not_hide_a_broad_absorber(self):
        pair = self._pair(0.97 * MATERIAL_A, MATERIAL_A, flux=20000.0)
        self.assertGreater(compare_thickness(*pair, reference=OPEN)[0], 2.0)

    def test_the_thickness_test_allows_for_the_exposure(self):
        # A sample run half as long as the empty run.
        flux = np.full(N_BINS, 5000.0)
        thick = self.rng.poisson(0.5 * flux * MATERIAL_A**1.6).astype(float)
        thin = self.rng.poisson(0.5 * flux * MATERIAL_A).astype(float)
        empty_a = self.rng.poisson(flux).astype(float)
        empty_b = self.rng.poisson(flux).astype(float)
        self.assertGreater(compare_thickness(thick, empty_a, thin, empty_b)[0], 2.0)
        chi2, dof = compare_thickness(thick, empty_a, thin, empty_b, exposure=0.5)
        self.assertLess(chi2, 1.0 + 5.0 * np.sqrt(2.0 / dof))

    def test_the_open_level_is_that_of_the_brightest_region(self):
        sample = np.array([[[0.5, 0.5], [1.0, 1.0]]])
        empty = np.ones((1, 2, 2))
        labels = np.array([[0, 1]])
        mask = np.ones((1, 2), dtype=bool)
        np.testing.assert_allclose(open_level(sample, empty, labels, mask), [1.0, 1.0])
        np.testing.assert_allclose(
            open_level(sample, empty, labels, mask, 0.5), [2.0, 2.0]
        )

    def test_a_strip_between_two_regions_lies_between_them(self):
        a = np.zeros((30, 30), dtype=bool)
        b = np.zeros((30, 30), dtype=bool)
        a[:, :12] = True
        b[:, 15:] = True
        strip = ~(a | b)
        self.assertTrue(lies_between(strip, a, b, 3.0))

    def test_a_large_region_does_not_lie_between_two_others(self):
        a = np.zeros((40, 40), dtype=bool)
        b = np.zeros((40, 40), dtype=bool)
        a[:, :5] = True
        b[:, 35:] = True
        middle = ~(a | b)
        self.assertFalse(lies_between(middle, a, b, 3.0))

    def test_the_penumbra_is_the_dim_edge_of_the_beam(self):
        flux = np.full((20, 20), 100.0)
        flux[:, :2] = 30.0
        empty = flux[..., None] * np.ones(5)
        beam = np.ones((20, 20), dtype=bool)
        penumbra = penumbra_mask(empty, beam, 0.5)
        self.assertTrue(np.all(penumbra[:, :2]))
        self.assertFalse(np.any(penumbra[:, 2:]))
        self.assertFalse(np.any(penumbra_mask(empty, beam, 0.0)))

    def test_summing_a_region_divides_the_sums(self):
        sample = np.array([[[1.0, 4.0], [3.0, 0.0]]])
        empty = np.array([[[2.0, 4.0], [2.0, 4.0]]])
        region = np.array([[True, True]])
        spectrum = sum_region(sample, empty, region)
        np.testing.assert_allclose(spectrum.transmission, [1.0, 0.5])
        np.testing.assert_allclose(
            spectrum.uncertainty,
            [1.0 * np.sqrt(1 / 4 + 1 / 4), 0.5 * np.sqrt(1 / 4 + 1 / 8)],
        )
        self.assertEqual(spectrum.n_pixels, 2)
        halved = sum_region(sample, empty, region, exposure=0.5)
        np.testing.assert_allclose(halved.transmission, [2.0, 1.0])

    def test_open_beam_has_no_dips_even_with_bumps_and_a_slope(self):
        flux = np.full(N_BINS, 20000.0)
        bumpy = (1.0 + 0.05 * (1.0 - _dips([90], 2.0))) * np.linspace(1.0, 0.9, N_BINS)
        for transmission in (OPEN, 0.9 * OPEN, bumpy):
            sample = self.rng.poisson(flux * transmission).astype(float)
            empty = self.rng.poisson(flux).astype(float)
            self.assertFalse(has_dips(sample, empty, 5.0))

    def test_a_material_has_dips(self):
        flux = np.full(N_BINS, 50.0 * 300)
        for transmission in (MATERIAL_A, MATERIAL_B, 1.0 - 0.1 * (1.0 - MATERIAL_A)):
            sample = self.rng.poisson(flux * transmission).astype(float)
            empty = self.rng.poisson(flux).astype(float)
            self.assertTrue(has_dips(sample, empty, 5.0))

    def test_the_majority_filter_removes_a_lone_pixel(self):
        labels = np.zeros((9, 9), dtype=int)
        labels[4, 4] = 1
        mask = np.ones((9, 9), dtype=bool)
        self.assertTrue(np.all(majority_filter(labels, mask, 3) == 0))

    def test_the_majority_filter_leaves_the_dark_area_alone(self):
        labels = np.full((9, 9), DARK)
        labels[2:7, 2:7] = 0
        mask = labels != DARK
        filtered = majority_filter(labels, mask, 3)
        self.assertTrue(np.all(filtered[~mask] == DARK))

    def test_small_regions_go_to_their_neighbour(self):
        labels = np.zeros((20, 20), dtype=int)
        labels[:, 10:] = 1
        labels[5:7, 2:4] = 2
        mask = np.ones((20, 20), dtype=bool)
        absorbed = absorb_small_regions(labels, mask, min_pixels=10)
        self.assertNotIn(2, absorbed)
        self.assertTrue(np.all(absorbed[5:7, 2:4] == 0))

    def test_counts_one_row_per_pixel_are_arranged_as_an_image(self):
        counts = np.arange(16 * 3, dtype=float).reshape(16, 3)
        image = as_image(counts)
        self.assertEqual(image.shape, (4, 4, 3))
        np.testing.assert_array_equal(image[1, 2], counts[6])

    def test_a_non_square_detector_needs_its_shape(self):
        with self.assertRaises(ValueError):
            as_image(np.zeros((12, 3)))
        self.assertEqual(as_image(np.zeros((12, 3)), (3, 4)).shape, (3, 4, 3))

    def test_bad_settings_raise(self):
        with self.assertRaises(ValueError):
            SegmentationConfig(pool=0)
        with self.assertRaises(ValueError):
            SegmentationConfig(erosion=-1)


class SegmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.sample, cls.empty, cls.truth, cls.beam = _scene(rng, blur=0.8)
        cls.result = segment(cls.sample, cls.empty)

    def _match(self, truth):
        """The found region that best matches a true area, and the overlap.

        A region holds the pixels mostly covered by its material, so it is
        compared with the pixels more than half covered. Whether the summed
        core is pure is tested separately.
        """
        pure = truth > 0.5
        overlaps = [
            _overlap(self.result.labels == r, pure)
            for r in range(self.result.n_regions)
        ]
        best = int(np.argmax(overlaps))
        return best, overlaps[best]

    def test_three_regions_are_found(self):
        self.assertEqual(self.result.n_regions, 3)

    def test_each_area_is_matched_by_its_own_region(self):
        matches = [self._match(area) for area in self.truth]
        self.assertEqual(len({region for region, _ in matches}), 3)
        # The boundary rings are wider than the blur, because the scores
        # are smoothed, so the regions are smaller than the areas.
        for _, overlap in matches:
            self.assertGreater(overlap, 0.55)

    def test_the_dark_area_is_labelled_dark(self):
        self.assertTrue(np.all(self.result.labels[~self.beam] == DARK))

    def test_the_open_beam_is_flagged(self):
        region, _ = self._match(self.truth[0])
        self.assertTrue(self.result.open_beam[region])
        for material in self.truth[1:]:
            self.assertFalse(self.result.open_beam[self._match(material)[0]])

    def test_the_spectra_are_the_materials(self):
        for area, expected in zip(self.truth, (OPEN, MATERIAL_A, MATERIAL_B)):
            spectrum = self.result.spectra[self._match(area)[0]]
            residual = (spectrum.transmission - expected) / spectrum.uncertainty
            self.assertLess(float(np.mean(residual**2)), 1.5)

    def test_the_cores_are_inside_the_pure_areas(self):
        for area in self.truth:
            region, _ = self._match(area)
            core = self.result.cores[region]
            self.assertGreater(np.mean(area[core] > 0.95), 0.97)

    def test_the_blurred_edges_are_boundaries(self):
        self.assertTrue(np.any(self.result.labels == BOUNDARY))
        mixed = (self.truth[1] > 0.2) & (self.truth[1] < 0.8)
        self.assertGreater(np.mean(self.result.labels[mixed] == BOUNDARY), 0.5)

    def test_the_section_map_is_sharper_than_the_regions(self):
        result = self.result
        self.assertEqual(len(result.sections), 3)
        np.testing.assert_allclose(
            np.nansum(result.fractions, -1)[self.beam], 1.0, atol=1e-3
        )
        labelled = 0
        for area in self.truth:
            region, _ = self._match(area)
            pure = area > 0.95
            self.assertGreater(np.mean(result.section_labels[pure] == region), 0.9)
            labelled += np.sum(result.section_labels[pure] == region)
        # The map labels more pixels than the regions, which leave wide
        # boundaries.
        regions = sum(np.sum(result.labels == r) for r in range(result.n_regions))
        self.assertGreater(labelled, regions)

    def test_the_result_can_be_given_to_fit_abundances(self):
        x_bins = np.geomspace(1000.0, 500000.0, N_BINS + 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.npz"
            save_segmentation(path, self.result, x_bins)
            spectra, loaded_bins, _ = _load_spectra(path)
            with np.load(path) as data:
                self.assertEqual(data["labels"].shape, (SIZE, SIZE))
                self.assertEqual(data["spectra_uncertainties"].shape, spectra.shape)
                self.assertEqual(data["fractions"].shape, (SIZE, SIZE, 3))
                self.assertEqual(data["section_labels"].shape, (SIZE, SIZE))
                self.assertEqual(sorted(data["section_of_region"]), [0, 1, 2])
                self.assertEqual(data["mixture_of_region"].shape, (3, 3))
        self.assertEqual(spectra.shape, (3, N_BINS))
        np.testing.assert_allclose(loaded_bins, x_bins)


class WorkspaceTests(unittest.TestCase):
    def test_a_workspace_is_arranged_by_detector_id(self):
        from mantid.simpleapi import CreateWorkspace, LoadInstrument

        from nrti_analysis.analysis.segmentation import workspace_counts

        n = 128 * 128
        values = np.repeat(np.arange(n, dtype=float), 2)
        ws = CreateWorkspace(
            DataX=np.tile([1.0, 2.0, 3.0], n),
            DataY=values,
            NSpec=n,
            UnitX="Energy",
            OutputWorkspace="segmentation_layout",
        )
        LoadInstrument(Workspace=ws, InstrumentName="NGEM", RewriteSpectraMap=True)
        image, shape, x_bins = workspace_counts(ws)
        self.assertEqual(shape, (128, 128))
        np.testing.assert_allclose(x_bins, [1.0, 2.0, 3.0])
        grid = as_image(image, shape)
        self.assertEqual(grid[0, 0, 0], 0.0)
        self.assertEqual(grid[1, 0, 0], 128.0)
        self.assertEqual(grid[5, 7, 1], 5 * 128 + 7)


def _spectrum(rng, transmission, flux):
    empty = rng.poisson(np.full(N_BINS, flux)).astype(float)
    sample = rng.poisson(flux * transmission).astype(float)
    return RegionSpectrum(
        sample / np.maximum(empty, 1), np.zeros(N_BINS), sample, empty, 100
    )


class PixelMapTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_a_mix_of_two_regions_is_reported(self):
        spectra = [
            _spectrum(self.rng, OPEN, 50000.0),
            _spectrum(self.rng, MATERIAL_A, 50000.0),
            _spectrum(self.rng, 0.7 * MATERIAL_A + 0.3 * OPEN, 50000.0),
            _spectrum(self.rng, MATERIAL_B, 50000.0),
        ]
        mixtures = find_mixtures(spectra, 5.0)
        self.assertEqual([m[0] for m in mixtures], [2])
        weights = dict(zip(mixtures[0][1], mixtures[0][2]))
        self.assertAlmostEqual(weights[1], 0.7, delta=0.03)
        self.assertAlmostEqual(weights[0], 0.3, delta=0.03)

    def test_a_different_level_is_not_a_mix(self):
        spectra = [
            _spectrum(self.rng, OPEN, 50000.0),
            _spectrum(self.rng, MATERIAL_A, 50000.0),
            _spectrum(self.rng, 0.9 * MATERIAL_A, 50000.0),
        ]
        self.assertEqual(find_mixtures(spectra, 5.0), [])

    def test_spectra_a_pixel_cannot_tell_apart_are_grouped(self):
        spectra = [
            _spectrum(self.rng, OPEN, 50000.0),
            _spectrum(self.rng, MATERIAL_A, 50000.0),
            _spectrum(self.rng, 0.98 * MATERIAL_A + 0.02, 50000.0),
        ]
        typical = np.full(N_BINS, 50.0)
        self.assertGreater(pixel_separation(spectra[0], spectra[1], typical), 10.0)
        self.assertLess(pixel_separation(spectra[1], spectra[2], typical), 3.0)
        groups = group_sections(spectra, [0, 1, 2], typical, 10.0)
        self.assertEqual(sorted(map(sorted, groups)), [[0], [1, 2]])

    def _pixels(self, truth, flux=400.0):
        """Single pixels, one per row of ``truth``, as (1, pixels, bins) counts."""
        empty = self.rng.poisson(np.full((1,) + truth.shape, flux)).astype(float)
        sample = self.rng.poisson(flux * truth[None]).astype(float)
        return sample, empty, np.ones((1, len(truth)), dtype=bool)

    def test_the_shares_of_an_edge_are_recovered(self):
        shares = np.linspace(0.0, 1.0, 11)
        truth = shares[:, None] * MATERIAL_A + (1 - shares[:, None]) * OPEN
        sample, empty, mask = self._pixels(truth)
        bases = [_spectrum(self.rng, OPEN, 1e6), _spectrum(self.rng, MATERIAL_A, 1e6)]
        fractions, errors, chi2 = map_pixels(sample, empty, bases, mask, binning=1)
        np.testing.assert_allclose(fractions[0].sum(-1), 1.0, atol=1e-9)
        # Pixels near either end may be given that section alone.
        middle = slice(2, 9)
        pulls = (fractions[0, middle, 1] - shares[middle]) / errors[0, middle, 1]
        self.assertLess(float(np.max(np.abs(pulls))), 4.0)
        self.assertLess(float(np.max(errors[0, :, 1])), 0.1)
        self.assertLess(float(np.nanmean(chi2)), 1.3)

    def test_a_section_that_is_a_mix_keeps_its_pixels(self):
        mixed = 0.6 * MATERIAL_A + 0.4 * MATERIAL_B
        truth = np.array([MATERIAL_A, MATERIAL_B] + [mixed] * 20)
        sample, empty, mask = self._pixels(truth)
        bases = [
            _spectrum(self.rng, MATERIAL_A, 1e6),
            _spectrum(self.rng, MATERIAL_B, 1e6),
            _spectrum(self.rng, mixed, 1e6),
        ]
        fractions, _, _ = map_pixels(sample, empty, bases, mask, binning=1)
        labels = section_map(fractions, [0, 1, 2], mask, 0.75)
        self.assertEqual(list(labels[0, :2]), [0, 1])
        self.assertGreater(np.mean(labels[0, 2:] == 2), 0.9)

    def test_the_section_map_labels_the_dominant_section(self):
        fractions = np.array([[[0.9, 0.1], [0.5, 0.5], [0.0, 1.0], [np.nan, np.nan]]])
        beam = np.array([[True, True, True, False]])
        labels = section_map(fractions, [3, 7], beam, 0.75)
        np.testing.assert_array_equal(labels, [[3, BOUNDARY, 7, DARK]])


class ExposureTests(unittest.TestCase):
    def test_a_shorter_sample_run_gives_the_same_regions_and_spectra(self):
        rng = np.random.default_rng(1)
        sample, empty, truth, _ = _scene(rng, counts=100.0, blur=0.8)
        sample = rng.binomial(sample.astype(int), 0.5).astype(float)
        result = segment(sample, empty, exposure=0.5)
        self.assertEqual(result.n_regions, 3)
        pure_open = truth[0] > 0.5
        open_region = int(
            np.argmax([np.sum(result.labels[pure_open] == r) for r in range(3)])
        )
        self.assertTrue(result.open_beam[open_region])
        spectrum = result.spectra[open_region]
        self.assertAlmostEqual(float(np.mean(spectrum.transmission)), 1.0, delta=0.02)

    def test_the_exposure_must_be_positive(self):
        sample, empty, _, _ = _scene(np.random.default_rng(0))
        with self.assertRaises(ValueError):
            segment(sample, empty, exposure=0.0)


def _normalised_scene(rng, halo=False, black=False):
    """The scene of :func:`_scene` as a normalised map: T and its error.

    Outside the beam the map is 0 with a 0 error, as in the reduced nGEM
    files. With ``halo``, a ring around the beam gets 1/50 of the flux and
    a low, falling transmission, like the dim edge of a real map. With
    ``black``, material A has a resonance that absorbs everything.
    """
    rows, cols = np.mgrid[:SIZE, :SIZE]
    beam = (rows >= 6) & (rows < 42) & (cols >= 6) & (cols < 42)
    a = (rows >= 10) & (rows < 38) & (cols >= 10) & (cols < 24)
    b = (rows >= 14) & (rows < 26) & (cols >= 28) & (cols < 38)
    material_a = MATERIAL_A * (_dips([60], 50.0) if black else 1.0)
    truth = np.where(a[..., None], material_a, np.where(b[..., None], MATERIAL_B, OPEN))
    flux = np.where(beam, 200.0, 0.0)[..., None] * np.linspace(2.0, 0.5, N_BINS)
    ring = np.zeros_like(beam)
    if halo:
        ring = ((rows >= 2) & (rows < 46) & (cols >= 2) & (cols < 46)) & ~beam
        flux[ring] = 4.0 * np.linspace(2.0, 0.5, N_BINS)
        truth[ring] = np.linspace(0.05, 0.4, N_BINS)
    lit = flux > 0
    error = np.zeros_like(flux)
    error[lit] = np.sqrt(truth[lit] * (1.0 + truth[lit]) / flux[lit])
    transmission = np.where(lit, truth + rng.normal(size=flux.shape) * error, 0.0)
    return transmission, error, truth, beam, ring, (a, b)


class NormalisedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.t, cls.e, cls.truth, cls.beam, _, (cls.a, cls.b) = _normalised_scene(rng)
        cls.sample, cls.empty = pseudo_counts(cls.t, cls.e)

    def test_the_counts_give_back_the_transmission(self):
        inside = self.empty > 0
        np.testing.assert_allclose(
            self.sample[inside] / self.empty[inside], np.clip(self.t[inside], 0, None)
        )

    def test_the_counts_give_back_the_uncertainty(self):
        inside = (self.empty > 0) & (self.t > 0.2)
        implied = np.sqrt(
            self.t * (1 + self.t) / np.where(self.empty > 0, self.empty, 1)
        )
        ratio = np.median(implied[inside] / self.e[inside])
        self.assertAlmostEqual(ratio, 1.0, delta=0.1)

    def test_pixels_with_no_error_get_no_counts(self):
        self.assertTrue(np.all(self.empty[~self.beam] == 0))
        self.assertTrue(np.all(self.empty[self.beam] > 0))

    def test_a_dim_halo_is_outside_the_beam(self):
        t, e, _, beam, ring, _ = _normalised_scene(np.random.default_rng(4), halo=True)
        _, empty = pseudo_counts(t, e)
        self.assertTrue(np.all(empty[ring] == 0))
        self.assertTrue(np.all(empty[beam] > 0))

    def test_a_black_resonance_keeps_its_counts(self):
        t, e, _, _, _, (a, _) = _normalised_scene(np.random.default_rng(5), black=True)
        sample, empty = pseudo_counts(t, e)
        # the empty counts at the black bin are those of its neighbours,
        # not the nothing that T = 0 alone would give
        self.assertTrue(np.all(empty[a][:, 60] > 0.5 * empty[a][:, 50]))
        self.assertLess(float(np.median(sample[a][:, 60] / empty[a][:, 60])), 0.01)

    def test_the_regions_are_found(self):
        result = segment_normalised(self.t, self.e)
        self.assertEqual(result.n_regions, 3)
        self.assertTrue(np.all(result.labels[~self.beam] == DARK))
        for area, expected in ((self.a, MATERIAL_A), (self.b, MATERIAL_B)):
            region = np.bincount(result.labels[area & (result.labels >= 0)]).argmax()
            self.assertFalse(result.open_beam[region])
            spectrum = result.spectra[region]
            residual = (spectrum.transmission - expected) / spectrum.uncertainty
            self.assertLess(float(np.mean(residual**2)), 1.5)

    def test_mismatched_shapes_raise(self):
        with self.assertRaises(ValueError):
            pseudo_counts(np.ones((4, 10)), np.ones((4, 9)))
        with self.assertRaises(ValueError):
            pseudo_counts(np.zeros((4, 10)), np.zeros((4, 10)))


class OneMaterialTests(unittest.TestCase):
    def test_a_uniform_sample_is_one_region(self):
        rng = np.random.default_rng(2)
        rows, cols = np.mgrid[:SIZE, :SIZE]
        beam = (rows >= 6) & (rows < 42) & (cols >= 6) & (cols < 42)
        flux = np.where(beam, 50.0, 0.3)[..., None] * np.ones(N_BINS)
        empty = rng.poisson(flux).astype(float)
        sample = rng.poisson(flux * MATERIAL_A).astype(float)
        result = segment(sample, empty)
        self.assertEqual(result.n_directions, 0)
        self.assertEqual(result.n_regions, 1)
        self.assertFalse(result.open_beam[0])


if __name__ == "__main__":
    unittest.main()
