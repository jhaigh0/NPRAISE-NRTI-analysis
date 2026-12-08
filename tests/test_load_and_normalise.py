"""Tests for the Mantid helpers that sum, average and divide spectra."""

import unittest

import numpy as np
from mantid.simpleapi import CreateWorkspace

from nrti_analysis.loading.load_and_normalise import (
    average_spectrum,
    combine_conversions,
    sum_then_divide,
)

N_SPECTRA = 50
N_BINS = 30
EDGES = np.arange(N_BINS + 1, dtype=float)


def _counts_workspace(counts):
    """A histogram workspace of counts, with Poisson errors."""
    counts = np.asarray(counts, dtype=float)
    return CreateWorkspace(
        DataX=np.tile(EDGES, counts.shape[0]),
        DataY=counts.ravel(),
        DataE=np.sqrt(counts).ravel(),
        NSpec=counts.shape[0],
        UnitX="TOF",
        StoreInADS=False,
    )


class SumThenDivideTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.empty = rng.poisson(8.0, size=(N_SPECTRA, N_BINS)).astype(float)
        self.sample = rng.poisson(4.0, size=(N_SPECTRA, N_BINS)).astype(float)

    def test_it_is_the_ratio_of_the_sums(self):
        result = sum_then_divide(
            _counts_workspace(self.sample), _counts_workspace(self.empty), "ratio"
        )
        self.assertEqual(result.getNumberHistograms(), 1)
        np.testing.assert_allclose(
            result.readY(0), self.sample.sum(axis=0) / self.empty.sum(axis=0)
        )

    def test_the_errors_of_both_runs_are_propagated(self):
        result = sum_then_divide(
            _counts_workspace(self.sample), _counts_workspace(self.empty), "ratio"
        )
        sample = self.sample.sum(axis=0)
        empty = self.empty.sum(axis=0)
        expected = (sample / empty) * np.sqrt(1.0 / sample + 1.0 / empty)
        np.testing.assert_allclose(result.readE(0), expected, rtol=1.0e-10)

    def test_it_is_not_biased_like_the_mean_of_ratios(self):
        # with few counts per pixel the mean of the per-pixel ratios is
        # biased high, but the ratio of the sums is not
        rng = np.random.default_rng(1)
        empty = rng.poisson(5.0, size=(4000, N_BINS)).astype(float)
        sample = rng.poisson(2.5, size=(4000, N_BINS)).astype(float)
        result = sum_then_divide(
            _counts_workspace(sample), _counts_workspace(empty), "ratio"
        )
        self.assertAlmostEqual(float(np.mean(result.readY(0))), 0.5, delta=0.01)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = sample / empty
        ratios = ratios[np.isfinite(ratios)]
        self.assertGreater(float(np.mean(ratios)), 0.55)


class AverageSpectrumTests(unittest.TestCase):
    def test_the_mean_and_its_standard_error(self):
        rng = np.random.default_rng(2)
        counts = rng.poisson(20.0, size=(N_SPECTRA, N_BINS)).astype(float)
        values, errors = average_spectrum(_counts_workspace(counts))
        np.testing.assert_allclose(values, counts.mean(axis=0))
        np.testing.assert_allclose(errors, np.sqrt(counts.sum(axis=0)) / N_SPECTRA)

    def test_a_single_spectrum_is_returned_as_it_is(self):
        counts = np.arange(1.0, N_BINS + 1.0)[None, :]
        values, errors = average_spectrum(_counts_workspace(counts))
        np.testing.assert_allclose(values, counts[0])
        np.testing.assert_allclose(errors, np.sqrt(counts[0]))


class CombineConversionsTests(unittest.TestCase):
    def test_the_errors_do_not_average_down(self):
        values = [np.full(5, 1.0), np.full(5, 3.0)]
        errors = [np.full(5, 0.1), np.full(5, 0.1)]
        combined, uncertainty = combine_conversions(values, errors)
        np.testing.assert_allclose(combined, 2.0)
        np.testing.assert_allclose(uncertainty, 0.1)


if __name__ == "__main__":
    unittest.main()
