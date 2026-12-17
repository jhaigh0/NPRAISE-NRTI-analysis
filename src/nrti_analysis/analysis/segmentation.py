"""Find the regions of an image whose transmission spectra are distinct.

A run is a pair: a sample run and an empty run, each
with a spectrum of counts for every pixel. The detector sees three kinds
of area:

* the dark area outside the beam, where there are almost no counts,
* open beam, where the transmission is flat,
* the sample, which may be made of several materials, each with its own
  resonance pattern.

This module finds those areas and sums the counts of each one, so that
each region's transmission can be handed to the identification step
(the CNN or the fit, see :class:`nrti_analysis.NRTIAnalysis`).

The method
----------
1. **Beam.** The beam footprint is found from the empty run alone, by an
   Otsu threshold on the log of each pixel's integrated counts. Pixels
   outside it are labelled :data:`DARK`.
2. **Noise model.** For a given transmission :math:`T`, a pixel's sample
   counts out of the total :math:`n = S + O` in a bin are binomial, with
   :math:`p = T / (1 + T)`. The flux drops out. Each pixel's residual
   from the transmission of the whole beam is whitened with this model, so
   pure noise has unit variance. A pixel's broadband level is kept.
3. **Signal directions.** The whitened residuals of pooled pixels
   (``pool x pool`` blocks) are decomposed with an SVD. Directions whose
   eigenvalue is above the Marchenko-Pastur edge (the largest eigenvalue
   pure noise can give) are real structure.
4. **Scores.** Every full-resolution pixel's whitened residual is
   projected onto those few directions. This sums the evidence of hundreds
   of bins into a handful of numbers per pixel. The score maps are then
   smoothed by a small Gaussian, which uses the fact that neighbouring
   pixels are likely to be the same material.
   Before this, the penumbra of the beam, where the empty run has less
   than a fifth of the typical flux, is set aside as a boundary: there the
   background is a large share of the counts, so the spectrum is not that
   of a material.
5. **Clusters.** A Gaussian mixture is fitted to the smoothed scores, with
   the number of clusters chosen by BIC. Each label is replaced by the
   majority in its neighbourhood, and clusters too small to analyse are
   given to their nearest neighbour.
6. **Merging.** The summed spectra of every pair of regions are compared
   with a chi-squared test. Regions whose spectra are statistically the
   same, or the same material at a different thickness, are merged,
   closest pair first. The thickness test allows for the detector's
   diffuse background, which fills in black resonances where the flux is
   low. Two regions survive only if their summed spectra differ by more
   than the noise allows.
7. **Spectra.** Each region is eroded by a pixel, so that pixels blurred
   across a boundary do not mix the spectra. The counts of each run are
   then summed over the region and divided, which gives an unbiased
   transmission and its uncertainty. A region whose spectrum has no
   resonance dips is flagged as open beam, and is not to be identified.

Example::

    result = segment(sample_counts, empty_counts, shape=(128, 128))
    save_segmentation("regions.npz", result, x_bins)

or, from the command line::

    nrti-segment --sample sample.nxs --empty empty.nxs --output regions.npz \\
        --plot regions.png

The saved file holds ``spectra_samples`` and ``x_bins``, so it can be
given straight to ``nrti-classify --segmentation``.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
from sklearn.mixture import GaussianMixture

from nrti_analysis.instrument import (
    Instrument,
    flight_path_of,
    get_instrument,
    instrument_of,
)

#: The label of a pixel outside the beam.
DARK = -1

#: The label of a pixel in a boundary region, whose spectrum is a mixture
#: of its neighbours' (the blurred edge of a foil, or the edge of the beam).
BOUNDARY = -2

_TINY = 1.0e-12


@dataclass
class SegmentationConfig:
    r"""The settings of :func:`segment`.

    Attributes:
        energy_binning: The number of adjacent energy bins combined while
            looking for the regions. The resonances are several bins wide,
            so combining a few raises the counts per bin without losing
            them. The final spectra are at the full resolution.
        pool: The side of the square blocks of pixels pooled to find the
            signal directions. Larger blocks lift weaker differences above
            the noise but need regions at least that large.
        smoothing: The width (standard deviation, in pixels) of the
            Gaussian that smooths the score maps before clustering.
        max_clusters: The largest number of clusters tried.
        majority_size: The side of the window of the majority filter that
            cleans the labels. 1 turns it off.
        erosion: The number of pixels removed from the edge of each region
            before its spectrum is summed. 0 turns it off.
        min_region_pixels: Regions smaller than this are given to their
            nearest neighbouring region.
        merge_sigma: Two regions are merged when the chi-squared per
            degree of freedom of the difference between their spectra is
            less than :math:`1 + \sigma \sqrt{2 / \nu}`, with :math:`\sigma`
            this value and :math:`\nu` the degrees of freedom.
        open_beam_sigma: How many standard deviations below its running
            median a bin must fall to count as a dip (:func:`has_dips`). A
            region with no dips is open beam.
        find_boundaries: Whether to look for regions whose spectra are
            mixtures of other regions, and label them :data:`BOUNDARY`.
        boundary_sigma: The same threshold, for the test that a region is
            a mixture.
        boundary_width: A boundary is a strip whose pixels are nearly all
            within this many pixels of the two regions it mixes.
        merge_thickness: Whether to merge regions that are the same
            material at different thicknesses.
        merge_background: Whether that test also allows one of the two to
            carry more background (see :func:`compare_thickness`).
        penumbra_fraction: Pixels whose empty-run counts are less than this
            fraction of the beam's median are the penumbra, and are
            labelled :data:`BOUNDARY`. 0 turns it off.
        pixel_scale: Whether to divide out each pixel's broadband level
            before looking for differences. Turn it on only if the beam
            profile changed between the sample and empty runs.
        max_background: The largest fraction of background allowed by the
            merge test (see :func:`compare_thickness`). A region that is
            another plus up to this share of open beam is merged with it,
            so this is also the share of fine holes below which a holed
            foil counts as the same section as the whole foil.
        pixel_map: Whether to map every pixel to the sections at full
            resolution (:func:`map_pixels`).
        section_threshold: The smallest share of one section for a pixel
            of the section map to be labelled with it.
        min_pixel_separation: Sections whose spectra are less than this
            many standard deviations apart in a typical pixel are mapped
            as one. A pixel's share is uncertain by roughly one over the
            separation, so 10 gives shares good to about 0.1.
        mix_penalty: How much better in chi-squared a pixel must fit as a
            mix of two sections than as one section alone.
        random_state: The seed of the Gaussian mixture.
    """

    energy_binning: int = 5
    pool: int = 3
    smoothing: float = 1.0
    max_clusters: int = 8
    majority_size: int = 3
    erosion: int = 1
    min_region_pixels: int = 20
    merge_sigma: float = 5.0
    open_beam_sigma: float = 5.0
    find_boundaries: bool = True
    boundary_sigma: float = 5.0
    boundary_width: float = 3.0
    merge_thickness: bool = True
    merge_background: bool = True
    penumbra_fraction: float = 0.2
    pixel_scale: bool = False
    max_background: float = 0.15
    pixel_map: bool = True
    section_threshold: float = 0.75
    min_pixel_separation: float = 10.0
    mix_penalty: float = 9.0
    random_state: int = 0

    def __post_init__(self):
        for name in ("energy_binning", "pool", "max_clusters", "majority_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        for name in ("erosion", "min_region_pixels"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative.")
        if self.smoothing < 0:
            raise ValueError("smoothing must not be negative.")
        if not 0 < self.section_threshold <= 1:
            raise ValueError("section_threshold must be in (0, 1].")
        if self.max_background < 0 or self.mix_penalty < 0:
            raise ValueError("max_background and mix_penalty must not be negative.")


@dataclass
class RegionSpectrum:
    """The summed spectrum of one region.

    Attributes:
        transmission: The ratio of the summed sample counts to the summed
            empty counts, per bin.
        uncertainty: The standard error of the transmission, from the
            Poisson errors of both runs.
        sample: The summed sample counts.
        empty: The summed empty counts.
        n_pixels: The number of pixels summed, after erosion.
    """

    transmission: np.ndarray
    uncertainty: np.ndarray
    sample: np.ndarray
    empty: np.ndarray
    n_pixels: int


@dataclass
class Segmentation:
    """The result of :func:`segment`.

    Attributes:
        labels: The region of each pixel, as an image. Regions are numbered
            from 0, largest first; :data:`DARK` marks the pixels outside
            the beam.
        beam: The pixels inside the beam.
        cores: The eroded mask of each region, the pixels whose counts
            were summed.
        spectra: The summed spectrum of each region.
        open_beam: Whether each region's spectrum has no resonance dips
            (:func:`has_dips`): open beam, or an even absorber such as a
            holder. There is nothing in it to identify.
        directions: The spectral directions found above the noise, on the
            combined energy bins.
        eigenvalues: The eigenvalues of the pooled, whitened residuals, as
            multiples of the noise variance.
        noise_edge: The largest eigenvalue that noise alone gives.
        scores: The smoothed score maps used for clustering.
        merges: The pairs of clusters merged, with their chi-squared per
            degree of freedom.
        boundaries: The clusters found to be mixtures of others, with the
            clusters they mix and the chi-squared per degree of freedom.
            The cluster numbers are those before renumbering.
        mixtures: The regions whose spectra are consistent with a mix of
            other regions (:func:`find_mixtures`), as (region, the regions
            it mixes, their weights, chi-squared per degree of freedom).
            They are still sections in their own right.
        sections: The spectra each pixel is fitted with, each named by the
            largest region of its group.
        section_groups: The regions behind each of them: every region,
            with those a single pixel cannot tell apart grouped
            (:func:`group_sections`).
        fractions: The share of each of ``sections`` in every pixel,
            (rows, cols, sections), NaN outside the beam; None when the
            pixels were not mapped.
        fraction_uncertainties: Their standard errors.
        pixel_chi2: The chi-squared per degree of freedom of each pixel's
            fit. Well above one where a pixel holds something that is none
            of the sections, nor a mix of two.
        section_labels: Each pixel labelled with the region that covers
            most of it, at full resolution: :data:`BOUNDARY` where no
            section covers enough of it. Every region is a section; within
            a group, the region labels decide (:func:`split_groups`).
    """

    labels: np.ndarray
    beam: np.ndarray
    cores: list[np.ndarray]
    spectra: list[RegionSpectrum]
    open_beam: list[bool]
    directions: np.ndarray
    eigenvalues: np.ndarray
    noise_edge: float
    scores: np.ndarray
    merges: list[tuple[int, int, float]] = field(default_factory=list)
    boundaries: list[tuple[int, tuple[int, ...], float]] = field(default_factory=list)
    mixtures: list[tuple[int, tuple[int, ...], tuple[float, ...], float]] = field(
        default_factory=list
    )
    sections: list[int] = field(default_factory=list)
    section_groups: list[list[int]] = field(default_factory=list)
    fractions: np.ndarray | None = None
    fraction_uncertainties: np.ndarray | None = None
    pixel_chi2: np.ndarray | None = None
    section_labels: np.ndarray | None = None

    @property
    def n_regions(self) -> int:
        return len(self.spectra)

    @property
    def n_directions(self) -> int:
        return int(self.directions.shape[0])


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def as_image(counts: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Arrange counts of shape (pixels, bins) as an image (rows, cols, bins).

    Args:
        counts: The counts, either already an image or one row per pixel
            in row-major order.
        shape: The rows and columns of the detector. A square detector is
            assumed when it is not given.

    Returns:
        The counts as a float image.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.ndim == 3:
        return counts
    if counts.ndim != 2:
        raise ValueError(
            "The counts must have shape (pixels, bins) or (rows, cols, bins)."
        )
    if shape is None:
        side = math.isqrt(counts.shape[0])
        if side * side != counts.shape[0]:
            raise ValueError(
                f"{counts.shape[0]} pixels is not a square detector; give the shape."
            )
        shape = (side, side)
    if shape[0] * shape[1] != counts.shape[0]:
        raise ValueError(f"The shape {shape} does not match {counts.shape[0]} pixels.")
    return counts.reshape(shape[0], shape[1], counts.shape[1])


def combine_bins(counts: np.ndarray, factor: int) -> np.ndarray:
    """Sum groups of ``factor`` adjacent bins along the last axis.

    Bins left over at the end are dropped.
    """
    if factor == 1:
        return counts
    n = counts.shape[-1] // factor * factor
    return counts[..., :n].reshape(*counts.shape[:-1], -1, factor).sum(-1)


def beam_mask(empty: np.ndarray) -> np.ndarray:
    """The pixels inside the beam, found from the empty run alone.

    The integrated counts of the pixels are bimodal: the beam and the
    dark area around it differ by a factor of about a hundred. The log of
    the counts is split with Otsu's threshold, the largest connected area
    is kept and any holes in it are filled.

    Args:
        empty: The empty-run counts, as an image (rows, cols, bins).

    Returns:
        A boolean image of the beam.
    """
    integrated = empty.sum(-1)
    log_counts = np.log10(np.maximum(integrated, 1.0))
    if np.ptp(log_counts) == 0:
        return np.ones(integrated.shape, dtype=bool)
    mask = log_counts > threshold_otsu(log_counts)
    components, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, components, index=np.arange(1, n + 1))
        mask = components == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(mask)


def penumbra_mask(empty: np.ndarray, beam: np.ndarray, fraction: float) -> np.ndarray:
    """The pixels at the edge of the beam, where the direct flux is low.

    A pixel is in the penumbra when its integrated empty-run counts are
    less than ``fraction`` of the median of the beam. There the direct beam
    is partly cut off, so the roughly constant background is a larger
    share of the counts and the dips are shallower. Those pixels have a
    spectrum of their own that is not a material.
    """
    if fraction <= 0:
        return np.zeros(beam.shape, dtype=bool)
    integrated = empty.sum(-1)
    return beam & (integrated < fraction * np.median(integrated[beam]))


def global_transmission(
    sample: np.ndarray, empty: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """The transmission of the masked pixels taken together."""
    return (sample[mask].sum(0) + _TINY) / (empty[mask].sum(0) + _TINY)


def open_level(
    sample: np.ndarray,
    empty: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    exposure: float = 1.0,
) -> np.ndarray:
    """A flat spectrum at the level of the most transparent region.

    This is the spectrum of the background that fills in the black
    resonances at the rim of a foil: the tail of the blur of the nearby open
    beam. Its level is the median transmission of the brightest region, so
    an error in the exposure does not matter.
    """
    level = 0.0
    for value in np.unique(labels[mask]):
        region = mask & (labels == value)
        summed_empty = empty[region].sum(0)
        used = summed_empty > 0
        if used.any():
            ratio = sample[region].sum(0)[used] / (exposure * summed_empty[used])
            level = max(level, float(np.median(ratio)))
    return np.full(sample.shape[-1], level if level > 0 else 1.0)


def whitened_residuals(
    sample: np.ndarray,
    empty: np.ndarray,
    transmission: np.ndarray,
    pixel_scale: bool = False,
) -> np.ndarray:
    """The residuals of each pixel from one transmission, in units of noise.

    The model is that every pixel has the transmission ``transmission``.
    Given the total counts ``n = S + O`` of a bin, the sample counts are
    then binomial with ``p = T / (1 + T)``, so the flux, which differs from
    pixel to pixel, drops out. The residual ``(S - np) / sqrt(np(1 - p))``
    has unit variance when the model holds. A bin with no counts has a
    residual of zero.

    The transmission includes the overall level of the run pair (the two
    runs never have quite the same number of neutrons), which is the same
    for every pixel. A pixel's own broadband level is kept as signal: a
    material that absorbs across the whole spectrum, like the 1/v tail of
    Gd, differs mostly in level, and that is by far its strongest
    signature. ``pixel_scale`` divides each pixel's level out instead,
    which is only wanted if the beam profile changed between the runs.

    Args:
        sample: The sample counts, shape (..., bins).
        empty: The empty counts, the same shape.
        transmission: The common transmission, shape (bins,).
        pixel_scale: Whether to fit each pixel's overall level.

    Returns:
        The whitened residuals, the same shape as the counts.
    """
    if pixel_scale:
        expected_empty = empty @ transmission
        scale = np.where(
            expected_empty > 0, sample.sum(-1) / np.maximum(expected_empty, _TINY), 0.0
        )
        ratio = scale[..., None] * transmission
    else:
        ratio = np.broadcast_to(transmission, sample.shape)
    p = ratio / (1.0 + ratio)
    n = sample + empty
    variance = n * p * (1.0 - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (sample - n * p) / np.sqrt(variance)
    return np.where(variance > 0, z, 0.0)


def pool_pixels(image: np.ndarray, size: int) -> np.ndarray:
    """Sum the counts of square blocks of ``size x size`` pixels.

    Rows and columns left over at the edges are dropped.
    """
    if size == 1:
        return image
    rows = image.shape[0] // size * size
    cols = image.shape[1] // size * size
    trimmed = image[:rows, :cols]
    return trimmed.reshape(rows // size, size, cols // size, size, -1).sum((1, 3))


def marchenko_pastur_edge(n_samples: int, n_features: int) -> float:
    """The largest eigenvalue of the covariance of unit-variance noise."""
    return float((1.0 + np.sqrt(n_features / n_samples)) ** 2)


def signal_directions(
    sample: np.ndarray,
    empty: np.ndarray,
    beam: np.ndarray,
    transmission: np.ndarray,
    pool: int,
    pixel_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """The spectral directions in which the pixels differ by more than noise.

    The pixels are pooled into blocks, whitened, and decomposed with an
    SVD. A block is used only when all of its pixels are in the beam. The
    directions whose eigenvalue, as a multiple of the residual variance, is
    above the Marchenko-Pastur edge are returned.

    Args:
        sample: The sample counts, as an image.
        empty: The empty counts, as an image.
        beam: The beam mask.
        transmission: The common transmission used for whitening.
        pool: The side of the blocks.
        pixel_scale: Whether to divide out each block's overall level; see
            :func:`whitened_residuals`.

    Returns:
        The directions (one per row), all the eigenvalues, and the edge.
        The eigenvalues are in units of the noise variance, which the
        whitening makes one.
    """
    pooled_sample = pool_pixels(sample, pool)
    pooled_empty = pool_pixels(empty, pool)
    full_blocks = (
        pool_pixels(beam[..., None].astype(float), pool)[..., 0] == pool * pool
    )
    residuals = whitened_residuals(
        pooled_sample[full_blocks], pooled_empty[full_blocks], transmission, pixel_scale
    )
    used = (pooled_sample[full_blocks] + pooled_empty[full_blocks]).min(0) > 0
    residuals = residuals[:, used]
    n_samples, n_features = residuals.shape
    if n_samples < 2 or n_features < 2:
        return np.zeros((0, transmission.size)), np.zeros(0), np.inf
    _, singular, vt = np.linalg.svd(residuals, full_matrices=False)
    eigenvalues = singular**2 / n_samples
    edge = marchenko_pastur_edge(n_samples, n_features)
    n_signal = int(np.sum(eigenvalues > edge))
    directions = np.zeros((n_signal, transmission.size))
    directions[:, used] = vt[:n_signal]
    return directions, eigenvalues, edge


def smooth_within(image: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that only averages over the pixels in ``mask``.

    This is normalised convolution, so the edge of the mask is not pulled
    towards zero by the pixels outside it.
    """
    if sigma == 0:
        return np.where(mask[..., None], image, 0.0)
    weight = ndimage.gaussian_filter(mask.astype(float), sigma)
    smoothed = np.empty_like(image)
    for k in range(image.shape[-1]):
        values = ndimage.gaussian_filter(np.where(mask, image[..., k], 0.0), sigma)
        smoothed[..., k] = np.where(mask, values / np.maximum(weight, _TINY), 0.0)
    return smoothed


def cluster(features: np.ndarray, max_clusters: int, random_state: int) -> np.ndarray:
    """Cluster feature vectors with a Gaussian mixture, choosing the number by BIC."""
    if features.shape[1] == 0 or features.shape[0] < 2:
        return np.zeros(features.shape[0], dtype=int)
    best, best_bic = None, np.inf
    for n in range(1, min(max_clusters, features.shape[0]) + 1):
        with warnings.catch_warnings():
            # scikit-learn warns about a KMeans memory leak with MKL on
            # Windows; it does not affect the result.
            warnings.filterwarnings(
                "ignore", message="KMeans is known to have a memory leak"
            )
            model = GaussianMixture(n, random_state=random_state, n_init=3).fit(
                features
            )
        bic = model.bic(features)
        if bic < best_bic:
            best, best_bic = model, bic
    return best.predict(features)


def majority_filter(labels: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    """Replace each label in ``mask`` by the most common one around it."""
    if size <= 1:
        return labels
    present = np.unique(labels[mask])
    votes = np.stack(
        [
            ndimage.uniform_filter(((labels == value) & mask).astype(float), size)
            for value in present
        ],
        axis=-1,
    )
    filtered = labels.copy()
    filtered[mask] = present[np.argmax(votes, axis=-1)][mask]
    return filtered


def absorb_small_regions(
    labels: np.ndarray, mask: np.ndarray, min_pixels: int
) -> np.ndarray:
    """Give the pixels of regions smaller than ``min_pixels`` to their nearest large region."""
    values, counts = np.unique(labels[mask], return_counts=True)
    large = values[counts >= min_pixels]
    if large.size == 0 or large.size == values.size:
        return labels
    keep = mask & np.isin(labels, large)
    _, (rows, cols) = ndimage.distance_transform_edt(~keep, return_indices=True)
    absorbed = labels.copy()
    absorbed[mask] = labels[rows, cols][mask]
    return absorbed


def renumber(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Number the regions 0, 1, ... by size, largest first."""
    values, counts = np.unique(labels[mask], return_counts=True)
    order = values[np.argsort(-counts, kind="stable")]
    renumbered = np.full(labels.shape, DARK, dtype=int)
    for new, old in enumerate(order):
        renumbered[mask & (labels == old)] = new
    return renumbered


def region_core(region: np.ndarray, erosion: int) -> np.ndarray:
    """The region less ``erosion`` pixels at its edge, or the region if that empties it."""
    if erosion == 0:
        return region
    core = ndimage.binary_erosion(region, iterations=erosion)
    return core if core.any() else region


def sum_region(
    sample: np.ndarray, empty: np.ndarray, region: np.ndarray, exposure: float = 1.0
) -> RegionSpectrum:
    """Sum both runs over a region and divide, with Poisson errors.

    This is the numpy equivalent of
    :func:`nrti_analysis.loading.load_and_normalise.sum_then_divide`: the ratio of
    the summed counts, not the mean of the per-pixel ratios. The ratio is
    divided by ``exposure``, the exposure of the sample run relative to the
    empty run.
    """
    summed_sample = sample[region].sum(0)
    summed_empty = empty[region].sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        transmission = np.where(
            summed_empty > 0, summed_sample / (exposure * summed_empty), 0.0
        )
        relative = np.sqrt(
            np.where(summed_sample > 0, 1.0 / summed_sample, 0.0)
            + np.where(summed_empty > 0, 1.0 / summed_empty, 0.0)
        )
    return RegionSpectrum(
        transmission=transmission,
        uncertainty=transmission * relative,
        sample=summed_sample,
        empty=summed_empty,
        n_pixels=int(region.sum()),
    )


def compare_spectra(
    sample_a: np.ndarray,
    empty_a: np.ndarray,
    sample_b: np.ndarray,
    empty_b: np.ndarray,
    allow_scale: bool = False,
) -> tuple[float, int]:
    """Chi-squared per degree of freedom of the difference of two spectra.

    The hypothesis is that both regions have the same transmission. Both
    come from the same pair of runs, so a difference in overall level is a
    real difference; ``allow_scale`` ignores it. The variance of each ratio is taken from
    the common transmission, ``T(1 + T) / O``, which is accurate at low
    counts where the observed counts are not.

    Args:
        sample_a, empty_a: The summed counts of the first region.
        sample_b, empty_b: The summed counts of the second region.
        allow_scale: Whether the spectra may differ by an overall factor.

    Returns:
        The chi-squared per degree of freedom and the degrees of freedom.
    """
    used = (empty_a > 0) & (empty_b > 0)
    if used.sum() < 2:
        return 0.0, 0
    sa, oa, sb, ob = sample_a[used], empty_a[used], sample_b[used], empty_b[used]
    factor = (
        (sa.sum() / oa.sum()) / max(sb.sum() / ob.sum(), _TINY) if allow_scale else 1.0
    )
    dof = int(used.sum()) - (1 if allow_scale else 0)
    ta, tb = sa / oa, factor * sb / ob
    common = np.maximum((sa + factor * sb) / (oa + ob), _TINY)
    variance = common * (1.0 + common) * (1.0 / oa + factor / ob)
    chi2 = np.sum((ta - tb) ** 2 / variance)
    return float(chi2 / dof), dof


#: The range of thickness ratios for which two regions count as the same
#: material at different thicknesses.
THICKNESS_RATIOS = np.geomspace(1.0 / 3.0, 3.0, 61)


def background_fractions(largest: float) -> np.ndarray:
    """The fractions of background tried by :func:`compare_thickness`."""
    if largest <= 0:
        return np.zeros(1)
    return np.concatenate([[0.0], np.geomspace(min(1.0e-3, largest), largest, 30)])


def compare_thickness(
    sample_a: np.ndarray,
    empty_a: np.ndarray,
    sample_b: np.ndarray,
    empty_b: np.ndarray,
    reference: np.ndarray | None = None,
    exposure: float = 1.0,
    max_background: float = 0.15,
) -> tuple[float, int]:
    """Chi-squared per degree of freedom for the same material at another thickness.

    By the Beer-Lambert law, the same material ``k`` times as thick has the
    transmission ``T ** k``. The hypothesis is ``T_a = T_b ** k``, with
    ``k`` between a third and three. There is no free level: ``T ** k``
    already scales the absorption between the resonances, and a free level
    would let any broadly absorbing layer (such as Gd) pass as a change of
    thickness. Open beam is never the same as a material under it, because
    a dip stays a dip at any of those thicknesses.

    With ``reference``, region ``a`` may also carry more background than
    ``b``. The rim of a foil sees a long-range blur of the open beam next
    to it (the halo of the beam and of the detector), which is a larger
    share of the counts where the flux is low. A fraction ``beta`` of a
    background with the spectrum ``reference`` gives
    ``(T + beta * reference) / (1 + beta)``: the black resonances fill in,
    while the level between them, where ``T`` is close to ``reference``,
    hardly moves. ``beta`` is fitted between 0 and ``max_background``.
    The same model describes a foil with fine holes in it, so that is also
    the share of holes below which the two count as the same. The test is
    one-sided, so call it both ways round.

    Args:
        sample_a, empty_a: The summed counts of the first region.
        sample_b, empty_b: The summed counts of the second region.
        reference: The spectrum of the background, as a transmission
            (:func:`open_level`). None leaves the background out.
        exposure: The exposure of the sample run relative to the empty
            run, so that ``S / (exposure * O)`` is the transmission.

    Returns:
        The smallest chi-squared per degree of freedom over the
        thicknesses (and backgrounds), and the degrees of freedom.
    """
    used = (empty_a > 0) & (empty_b > 0) & (sample_b > 0)
    if reference is not None:
        used &= np.isfinite(reference)
    if used.sum() < 4:
        return 0.0, 0
    sa, oa, sb, ob = sample_a[used], empty_a[used], sample_b[used], empty_b[used]
    ta, tb = sa / (exposure * oa), sb / (exposure * ob)
    var_b = tb / (exposure * ob) + tb**2 / ob
    if reference is None:
        betas, background = np.zeros((1, 1)), np.zeros_like(ta)
    else:
        betas, background = (
            background_fractions(max_background)[:, None],
            reference[used],
        )
    best = np.inf
    for k in THICKNESS_RATIOS:
        thick = tb**k
        slope = k * tb ** (k - 1.0)
        model = (thick + betas * background) / (1.0 + betas)
        variance = (
            model / (exposure * oa)
            + model**2 / oa
            + (slope / (1.0 + betas)) ** 2 * var_b
        )
        chi2 = np.sum((ta - model) ** 2 / np.maximum(variance, _TINY), axis=1)
        best = min(best, float(chi2.min()))
    dof = int(used.sum()) - (1 if reference is None else 2)
    return float(best / dof), dof


def has_dips(
    sample: np.ndarray,
    empty: np.ndarray,
    sigma: float,
    exposure: float = 1.0,
    binning: int = 5,
    window: int = 31,
) -> bool:
    """Whether a region's transmission has any resonance dips.

    A region with none has nothing to identify: it is open beam, or a layer
    that absorbs evenly across the spectrum (a holder). That is not the
    same as a constant: open beam next to a foil picks up neutrons that the
    foil scatters at its resonances, which shows as bumps, and a broad
    absorber slopes. So the transmission is compared with a running median
    of itself, which follows slow changes but not a dip a few bins wide,
    and a region has dips when a bin falls more than ``sigma`` standard
    deviations below it. Bumps are ignored.

    Args:
        sample, empty: The summed counts of the region.
        sigma: The threshold, in standard deviations.
        exposure: The exposure of the sample run relative to the empty run.
        binning: The number of adjacent bins combined first, about the
            width of a resolved resonance.
        window: The width of the running median, in combined bins.
    """
    s, o = combine_bins(sample, binning), combine_bins(empty, binning)
    used = o > 0
    if used.sum() < 3:
        return False
    s, o = s[used], o[used]
    t = s / (exposure * o)
    baseline = ndimage.median_filter(t, size=min(window, t.size), mode="nearest")
    m = np.maximum(baseline, _TINY)
    z = (t - baseline) / np.sqrt(m / (exposure * o) + m * m / o)
    return bool(np.any(z < -sigma))


def merge_threshold(dof: int, sigma: float) -> float:
    """The chi-squared per degree of freedom below which two spectra are the same."""
    return 1.0 + sigma * np.sqrt(2.0 / max(dof, 1))


def merge_similar_regions(
    sample: np.ndarray,
    empty: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    erosion: int,
    sigma: float,
    thickness: bool = False,
    reference: np.ndarray | None = None,
    exposure: float = 1.0,
    max_background: float = 0.15,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Merge regions whose summed spectra are statistically the same.

    The most similar pair is merged first and the spectra are summed
    again, until every remaining pair differs by more than the threshold.
    The regions do not have to touch: two separate pieces of the same
    material are merged too. With ``thickness``, two regions are also the
    same when one is the other at a different thickness
    (:func:`compare_thickness`), so that a foil whose thickness varies
    stays one region, and with ``reference`` as well when one carries more
    background than the other, as the edge of the beam does.

    Returns:
        The merged labels and the merges made, as (kept, absorbed,
        chi-squared per degree of freedom).
    """
    labels = labels.copy()
    merges: list[tuple[int, int, float]] = []
    while True:
        values = [int(v) for v in np.unique(labels[mask])]
        if len(values) < 2:
            return labels, merges
        sums = {}
        for value in values:
            core = region_core(mask & (labels == value), erosion)
            sums[value] = (sample[core].sum(0), empty[core].sum(0))
        best = None
        for i, a in enumerate(values):
            for b in values[i + 1 :]:
                chi2, dof = compare_spectra(*sums[a], *sums[b])
                if thickness:
                    chi2, dof = min(
                        (chi2, dof),
                        compare_thickness(
                            *sums[a], *sums[b], reference, exposure, max_background
                        ),
                        compare_thickness(
                            *sums[b], *sums[a], reference, exposure, max_background
                        ),
                    )
                if chi2 < merge_threshold(dof, sigma) and (
                    best is None or chi2 < best[2]
                ):
                    best = (a, b, chi2)
        if best is None:
            return labels, merges
        labels[mask & (labels == best[1])] = best[0]
        merges.append(best)


def mixture_fit(
    target: tuple[np.ndarray, np.ndarray],
    bases: list[tuple[np.ndarray, np.ndarray]],
    constant: bool = True,
) -> tuple[float, np.ndarray]:
    """How well a spectrum is explained as a non-negative mix of others.

    A pixel that straddles the edge between two materials sees the flux
    through both, so its transmission is ``f T_a + (1 - f) T_b``. A pixel at
    the edge of the beam, where the direct flux is low, has a larger share
    of the roughly constant background, which mixes its transmission with a
    constant. The model is therefore ``sum_k w_k T_k + c`` with every
    weight non-negative. The weights are not made to sum to one, which
    allows for small differences in brightness.

    The variance includes the noise of the bases as well as the target's,
    since a small region used as a basis is itself noisy.

    Args:
        target: The summed sample and empty counts of the region tested.
        bases: The summed sample and empty counts of the candidate parts.
        constant: Whether to include the constant. Open beam is itself
            nearly constant, so the constant can stand in for an open-beam
            basis and hide that it contributes.

    Returns:
        The chi-squared per degree of freedom of the best fit and the
        weights (the bases' then the constant's, which is 0 without it).
    """
    from scipy.optimize import nnls

    sample, empty = target
    used = empty > 0
    for basis_sample, basis_empty in bases:
        used &= basis_empty > 0
    n_params = len(bases) + 1
    if used.sum() <= n_params:
        return np.inf, np.zeros(n_params)
    s, o = sample[used], empty[used]
    t = s / o
    base_t = [bs[used] / bo[used] for bs, bo in bases]
    base_var = [
        np.maximum(bt, _TINY) * (1.0 + bt) / bo[used]
        for bt, (_, bo) in zip(base_t, bases)
    ]
    design = np.column_stack(base_t + [np.full(t.size, 1.0 if constant else 0.0)])
    if not constant:
        n_params -= 1
    model = t
    weights = None
    for _ in range(2):
        common = np.maximum(model, _TINY)
        variance = common * (1.0 + common) / o
        if weights is not None:
            # the second pass adds the noise of the bases, weighted by the first fit
            variance = variance + sum(w * w * v for w, v in zip(weights[:-1], base_var))
        scale = 1.0 / np.sqrt(variance)
        weights, _norm = nnls(design * scale[:, None], t * scale)
        model = design @ weights
    chi2 = np.sum((t - model) ** 2 / variance)
    dof = int(used.sum()) - n_params
    return float(chi2 / dof), weights


def _n_parts(
    weights: np.ndarray,
    bases: list[tuple[np.ndarray, np.ndarray]],
    minimum: float = 0.05,
) -> int:
    """The number of regions in a mixture fit that contribute at least ``minimum`` of it.

    The constant is not counted: a region that is another region times a
    factor plus a constant may be a thinner layer, or a region with more
    background, and is not a boundary between two regions.
    """
    levels = [s.sum() / max(o.sum(), _TINY) for s, o in bases] + [1.0]
    contributions = np.asarray(weights) * np.asarray(levels)
    total = contributions.sum()
    if total <= 0:
        return 0
    return int(np.sum(contributions[:-1] >= minimum * total))


def lies_between(
    region: np.ndarray, a: np.ndarray, b: np.ndarray, width: float
) -> bool:
    """Whether a region is a thin strip next to two others.

    A boundary is where two regions meet, so it is narrow and borders both
    of them: nearly all of its pixels (90 %) are within ``width`` pixels of
    one or the other, and some are near each. A large region in its own
    right fails this even when its spectrum happens to look like a mixture,
    as a thin layer of a weak absorber does.
    """
    if not (region.any() and a.any() and b.any()):
        return False
    near_a = ndimage.distance_transform_edt(~a)[region] <= width
    near_b = ndimage.distance_transform_edt(~b)[region] <= width
    return bool(near_a.any() and near_b.any() and np.mean(near_a | near_b) >= 0.9)


def find_boundaries(
    sums: dict[int, tuple[np.ndarray, np.ndarray]],
    sigma: float,
    labels: np.ndarray | None = None,
    width: float = 3.0,
) -> list[tuple[int, tuple[int, ...], float]]:
    """Find the regions whose spectra are mixtures of two other regions.

    Each remaining region is fitted as a mix of every pair of the other
    remaining regions plus a constant, and is a boundary only if both
    regions of the pair contribute and, when ``labels`` is given, it lies
    between them (:func:`lies_between`). The region
    explained best is marked as a boundary and removed from the candidates,
    and the search is repeated until no region is explained within the
    threshold. Removing the best-explained region first matters: the edge
    of a foil is explained by the foil and the open beam, but the foil is
    not explained by its edge, because mixing can only make dips
    shallower.

    Args:
        sums: The summed sample and empty counts of each region.
        sigma: The threshold, as for merging.
        labels: The label image, for the spatial test. Without it only the
            spectra are tested.
        width: The width, in pixels, of the spatial test.

    Returns:
        The boundaries found, as (region, the regions it mixes,
        chi-squared per degree of freedom), in the order found.
    """
    remaining = sorted(sums)
    found = []
    while len(remaining) > 1:
        best = None
        for region in remaining:
            others = [r for r in remaining if r != region]
            combos = [(a, b) for i, a in enumerate(others) for b in others[i + 1 :]]
            for combo in combos:
                bases = [sums[c] for c in combo]
                # One region alone, with or without a constant, is not a
                # boundary between two regions. The fit without the constant
                # is tried too, because the constant can take the place of
                # open beam.
                fits = [
                    mixture_fit(sums[region], bases, constant)
                    for constant in (True, False)
                ]
                fits = [(c, w) for c, w in fits if _n_parts(w, bases) >= 2]
                if not fits:
                    continue
                chi2 = min(c for c, _ in fits)
                dof = int((sums[region][1] > 0).sum())
                if chi2 >= merge_threshold(dof, sigma) or (
                    best is not None and chi2 >= best[2]
                ):
                    continue
                if labels is not None and not lies_between(
                    labels == region, labels == combo[0], labels == combo[1], width
                ):
                    continue
                best = (region, combo, chi2)
        if best is None:
            break
        found.append(best)
        remaining.remove(best[0])
    return found


# --------------------------------------------------------------------------
# Mapping each pixel to a section
# --------------------------------------------------------------------------


def find_mixtures(
    spectra: list[RegionSpectrum], sigma: float
) -> list[tuple[int, tuple[int, ...], tuple[float, ...], float]]:
    """The regions whose spectra look like a mix of other regions'.

    This is a description, not a reason to drop a region: a section of a
    sample may well be two materials together (a foil with small holes, or
    an alloy whose parts also appear on their own). Each region is fitted
    as a non-negative mix of all the others, without a constant, and is
    reported when at least two of them contribute and the fit is within the
    threshold.

    Args:
        spectra: The spectra of the regions.
        sigma: The threshold, as for merging.

    Returns:
        (region, the regions it mixes, their weights, chi-squared per degree
        of freedom) for each region that is consistent with a mix.
    """
    sums = [(spectrum.sample, spectrum.empty) for spectrum in spectra]
    found = []
    if len(sums) < 3:
        return found
    for region, target in enumerate(sums):
        others = [i for i in range(len(sums)) if i != region]
        bases = [sums[i] for i in others]
        chi2, weights = mixture_fit(target, bases, constant=False)
        if _n_parts(weights, bases) < 2:
            continue
        dof = int((target[1] > 0).sum())
        if chi2 < merge_threshold(dof, sigma):
            parts = [(i, float(w)) for i, w in zip(others, weights[:-1]) if w > 0]
            found.append(
                (
                    region,
                    tuple(i for i, _ in parts),
                    tuple(round(w, 3) for _, w in parts),
                    chi2,
                )
            )
    return found


def pixel_separation(
    a: RegionSpectrum,
    b: RegionSpectrum,
    typical_empty: np.ndarray,
    exposure: float = 1.0,
    binning: int = 5,
) -> float:
    """How many standard deviations apart two spectra are in a single pixel.

    Two regions can be told apart when their spectra are summed over
    hundreds of pixels, and yet be indistinguishable in one pixel: the rim
    and the core of a foil, for example. Assigning a pixel to one of two
    such spectra picks between them at random. This is the distance between
    the spectra, in units of the noise of a pixel with ``typical_empty``
    empty counts, less the noise of the summed spectra themselves.

    Args:
        a, b: The spectra.
        typical_empty: The empty counts of a typical pixel, per bin.
        exposure: The exposure of the sample run relative to the empty run.
        binning: The number of adjacent energy bins combined.

    Returns:
        The separation in standard deviations of a pixel.
    """
    sa, oa = combine_bins(a.sample, binning), combine_bins(a.empty, binning)
    sb, ob = combine_bins(b.sample, binning), combine_bins(b.empty, binning)
    o = combine_bins(typical_empty, binning)
    used = (oa > 0) & (ob > 0) & (o > 0)
    if not used.any():
        return 0.0
    sa, oa, sb, ob, o = sa[used], oa[used], sb[used], ob[used], o[used]
    ta, tb = sa / (exposure * oa), sb / (exposure * ob)
    m = np.maximum(0.5 * (ta + tb), _TINY)
    pixel_variance = m / (exposure * o) + m * m / o
    sum_variance = m / (exposure * oa) + m * m / oa + m / (exposure * ob) + m * m / ob
    excess = np.sum(((ta - tb) ** 2 - sum_variance) / pixel_variance)
    return float(np.sqrt(max(excess, 0.0)))


def _summed(spectra: list[RegionSpectrum], group: Sequence[int], exposure: float = 1.0):
    """The spectra of a group of regions, summed."""
    sample = sum(spectra[m].sample for m in group)
    empty = sum(spectra[m].empty for m in group)
    return RegionSpectrum(
        transmission=sample / np.maximum(exposure * empty, _TINY),
        uncertainty=np.zeros_like(sample),
        sample=sample,
        empty=empty,
        n_pixels=sum(spectra[m].n_pixels for m in group),
    )


def group_sections(
    spectra: list[RegionSpectrum],
    regions: Sequence[int],
    typical_empty: np.ndarray,
    min_separation: float,
    exposure: float = 1.0,
    binning: int = 5,
) -> list[list[int]]:
    """Group the regions that a single pixel cannot tell apart.

    The closest pair less than ``min_separation`` apart
    (:func:`pixel_separation`) is grouped first, and their counts are
    summed, until every pair is far enough apart.

    Returns:
        The groups of region numbers, each largest region first.
    """
    groups = [[m] for m in regions]
    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = pixel_separation(
                    _summed(spectra, groups[i]),
                    _summed(spectra, groups[j]),
                    typical_empty,
                    exposure,
                    binning,
                )
                if d < min_separation and (best is None or d < best[2]):
                    best = (i, j, d)
        if best is None:
            break
        i, j, _ = best
        groups[i] = groups[i] + groups[j]
        del groups[j]
    return [sorted(g, key=lambda m: -spectra[m].n_pixels) for g in groups]


def map_pixels(
    sample: np.ndarray,
    empty: np.ndarray,
    spectra: list[RegionSpectrum],
    mask: np.ndarray,
    exposure: float = 1.0,
    binning: int = 5,
    mix_penalty: float = 9.0,
    chunk: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The section of every pixel, or the two it straddles, at full resolution.

    Every pixel is compared with the spectrum of each section, and with a
    mix ``f T_j + (1 - f) T_k`` of each pair, ``f`` between 0 and 1: a pixel
    on the edge between two sections sees the flux through both in
    proportion to their areas. The pixel is given the best single section
    unless a mix fits better by more than ``mix_penalty`` in chi-squared.

    The sections need not be pure materials. A section may itself be a mix
    of two others (a foil with fine holes), and then a pixel of it fits that
    section and the pair equally well; preferring the single section, as
    the penalty does, keeps it whole. The price is that the blurred edge
    between those two others, where a pixel happens to have the same mix,
    is given to that section too.

    The section spectra are summed over whole regions, so they are nearly
    noise-free, and the pixels are not smoothed, so the map is as sharp as
    the detector. The variance of each bin is that of the model,
    ``m / (exposure O) + m**2 / O``, refitted once.

    Args:
        sample: The sample-run counts, (rows, cols, bins).
        empty: The empty-run counts, the same shape.
        spectra: The spectra of the sections.
        mask: The pixels to map.
        exposure: The exposure of the sample run relative to the empty run.
        binning: The number of adjacent energy bins combined first.
        mix_penalty: How much better in chi-squared a mix of two sections
            must fit than one section alone.
        chunk: The number of pixels handled at once, to bound the memory.

    Returns:
        The share of each section in every pixel, (rows, cols, sections),
        with at most two non-zero; its standard error, which for a pixel
        given one section is that of its share in the best mix with
        another; and the chi-squared per degree of freedom of the chosen
        fit, (rows, cols). NaN outside the mask.
    """
    n = len(spectra)
    fractions = np.full(mask.shape + (n,), np.nan)
    errors = np.full(mask.shape + (n,), np.nan)
    chi2_map = np.full(mask.shape, np.nan)
    if n == 0 or not mask.any():
        return fractions, errors, chi2_map
    basis_sample = np.stack([combine_bins(s.sample, binning) for s in spectra])
    basis_empty = np.stack([combine_bins(s.empty, binning) for s in spectra])
    usable = np.all(basis_empty > 0, axis=0)
    basis = np.zeros_like(basis_empty)
    basis[:, usable] = basis_sample[:, usable] / (exposure * basis_empty[:, usable])
    pairs = [(j, k) for j in range(n) for k in range(j + 1, n)]

    pixel_sample = combine_bins(sample, binning)[mask]
    pixel_empty = combine_bins(empty, binning)[mask]
    out_f = np.zeros((len(pixel_sample), n))
    out_e = np.zeros((len(pixel_sample), n))
    out_c = np.full(len(pixel_sample), np.nan)
    for start in range(0, len(pixel_sample), chunk):
        stop = start + chunk
        used = (pixel_empty[start:stop] > 0) & usable
        o = np.where(used, pixel_empty[start:stop], 1.0)
        t = np.where(used, pixel_sample[start:stop] / (exposure * o), 0.0)
        n_used = used.sum(1)

        def weights(model, used=used, o=o):
            m = np.maximum(model, _TINY)
            return used / (m / (exposure * o) + m * m / o)

        single = np.stack(
            [np.sum(weights(basis[k]) * (t - basis[k]) ** 2, axis=1) for k in range(n)],
            axis=1,
        )
        pair_chi2 = np.full((len(t), len(pairs)), np.inf)
        pair_f = np.zeros((len(t), len(pairs)))
        pair_error = np.full((len(t), len(pairs)), np.inf)
        for p, (j, k) in enumerate(pairs):
            d = basis[j] - basis[k]
            f = np.full((len(t), 1), 0.5)
            for _ in range(2):
                w = weights(basis[k] + f * d)
                curvature = np.sum(w * d * d, axis=1, keepdims=True)
                f = np.sum(w * (t - basis[k]) * d, axis=1, keepdims=True) / np.maximum(
                    curvature, _TINY
                )
                f = np.clip(f, 0.0, 1.0)
            w = weights(basis[k] + f * d)
            pair_chi2[:, p] = np.sum(w * (t - basis[k] - f * d) ** 2, axis=1)
            pair_f[:, p] = f[:, 0]
            pair_error[:, p] = 1.0 / np.sqrt(
                np.maximum(np.sum(w * d * d, axis=1), _TINY)
            )

        rows = np.arange(len(t))
        best_single = single.argmin(1)
        f_out = np.zeros((len(t), n))
        e_out = np.zeros((len(t), n))
        chi2 = single[rows, best_single]
        f_out[rows, best_single] = 1.0
        dof = np.maximum(n_used, 1)
        if pairs:
            # The error of a single section's share, from its best mix.
            pair_members = np.array(pairs)
            contains = (pair_members[None, :, 0] == best_single[:, None]) | (
                pair_members[None, :, 1] == best_single[:, None]
            )
            nearest = np.where(contains, pair_chi2, np.inf).argmin(1)
            e_out[rows, best_single] = pair_error[rows, nearest]

            best_pair = pair_chi2.argmin(1)
            mixed = pair_chi2[rows, best_pair] + mix_penalty < chi2
            j, k = pair_members[best_pair[mixed]].T
            f = pair_f[mixed, best_pair[mixed]]
            error = pair_error[mixed, best_pair[mixed]]
            f_out[mixed] = 0.0
            e_out[mixed] = 0.0
            f_out[mixed, j] = f
            f_out[mixed, k] = 1.0 - f
            e_out[mixed, j] = error
            e_out[mixed, k] = error
            chi2 = np.where(mixed, pair_chi2[rows, best_pair], chi2)
            dof = np.where(mixed, np.maximum(n_used - 1, 1), dof)
        out_f[start:stop] = f_out
        out_e[start:stop] = e_out
        out_c[start:stop] = np.where(n_used > 0, chi2 / dof, np.nan)
    fractions[mask] = out_f
    errors[mask] = out_e
    chi2_map[mask] = out_c
    return fractions, errors, chi2_map


def section_map(
    fractions: np.ndarray, sections: list[int], beam: np.ndarray, threshold: float
) -> np.ndarray:
    """Label each pixel with the section that covers most of it.

    Args:
        fractions: The shares from :func:`map_pixels`.
        sections: The region number naming each section, for the labels.
        beam: The pixels inside the beam; the rest are :data:`DARK`.
        threshold: The smallest share for a pixel to be labelled with a
            section. Pixels with no section above it are mixed, and
            labelled :data:`BOUNDARY`.

    Returns:
        The label image.
    """
    labels = np.full(beam.shape, DARK, dtype=int)
    filled = np.nan_to_num(fractions, nan=0.0)
    best = filled.argmax(-1)
    share = filled.max(-1)
    known = beam & np.isfinite(fractions).all(-1)
    labels[beam] = BOUNDARY
    single = known & (share >= threshold)
    labels[single] = np.asarray(sections, dtype=int)[best[single]]
    return labels


def split_groups(
    section_labels: np.ndarray, region_labels: np.ndarray, groups: list[list[int]]
) -> np.ndarray:
    """Give the pixels of a group of sections back to the regions in it.

    Regions that a single pixel cannot tell apart are mapped as one group,
    but their summed spectra do differ, so they are distinct sections. Each
    pixel of such a group is given to the region of the group that is
    nearest in the region labels (which come from smoothed scores, so they
    can make the distinction a pixel cannot).

    Args:
        section_labels: The labels from :func:`section_map`, each group
            named by its first region.
        region_labels: The region of each pixel, from the clustering.
        groups: The regions of each group.

    Returns:
        The labels, with every region its own section.
    """
    labels = section_labels.copy()
    for group in groups:
        if len(group) < 2:
            continue
        pixels = section_labels == group[0]
        members = np.isin(region_labels, group)
        if not pixels.any() or not members.any():
            continue
        _, (rows, cols) = ndimage.distance_transform_edt(~members, return_indices=True)
        labels[pixels] = region_labels[rows[pixels], cols[pixels]]
    return labels


# --------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------


def segment(
    sample: np.ndarray,
    empty: np.ndarray,
    shape: tuple[int, int] | None = None,
    config: SegmentationConfig | None = None,
    exposure: float = 1.0,
) -> Segmentation:
    """Find the regions of an imaging run whose spectra are distinct.

    See the module documentation for the method.

    Args:
        sample: The sample-run counts, shape (pixels, bins) in row-major
            pixel order, or (rows, cols, bins).
        empty: The empty-run counts, the same shape.
        shape: The rows and columns of the detector, when the counts are
            given one row per pixel. A square detector is assumed when it
            is not given.
        config: The settings.
        exposure: The exposure of the sample run relative to the empty
            run (the ratio of their good frames or proton charges).

    Returns:
        The segmentation.
    """
    config = config or SegmentationConfig()
    sample = as_image(sample, shape)
    empty = as_image(empty, shape)
    if sample.shape != empty.shape:
        raise ValueError(f"The runs differ in shape: {sample.shape} and {empty.shape}.")
    if not exposure > 0:
        raise ValueError("exposure must be positive.")

    beam = beam_mask(empty)
    penumbra = penumbra_mask(empty, beam, config.penumbra_fraction)
    inner = beam & ~penumbra
    coarse_sample = combine_bins(sample, config.energy_binning)
    coarse_empty = combine_bins(empty, config.energy_binning)
    transmission = global_transmission(coarse_sample, coarse_empty, inner)

    directions, eigenvalues, edge = signal_directions(
        coarse_sample,
        coarse_empty,
        inner,
        transmission,
        config.pool,
        config.pixel_scale,
    )
    residuals = whitened_residuals(
        coarse_sample, coarse_empty, transmission, config.pixel_scale
    )
    scores = smooth_within(residuals @ directions.T, inner, config.smoothing)

    labels = np.full(beam.shape, DARK, dtype=int)
    labels[inner] = cluster(scores[inner], config.max_clusters, config.random_state)
    labels = majority_filter(labels, inner, config.majority_size)
    labels = absorb_small_regions(labels, inner, config.min_region_pixels)
    reference = (
        open_level(sample, empty, labels, inner, exposure)
        if config.merge_background
        else None
    )
    labels, merges = merge_similar_regions(
        sample,
        empty,
        labels,
        inner,
        config.erosion,
        config.merge_sigma,
        config.merge_thickness,
        reference,
        exposure,
        config.max_background,
    )
    boundaries = []
    if config.find_boundaries:
        sums = {}
        for value in np.unique(labels[inner]):
            core = region_core(inner & (labels == value), config.erosion)
            sums[int(value)] = (sample[core].sum(0), empty[core].sum(0))
        boundaries = find_boundaries(
            sums,
            config.boundary_sigma,
            np.where(inner, labels, DARK),
            config.boundary_width,
        )
    boundary_mask = (inner & np.isin(labels, [b[0] for b in boundaries])) | penumbra
    labels = renumber(labels, inner & ~boundary_mask)
    labels[boundary_mask] = BOUNDARY

    cores, spectra, open_beam = [], [], []
    for value in range(int(labels.max()) + 1):
        core = region_core(labels == value, config.erosion)
        spectrum = sum_region(sample, empty, core, exposure)
        cores.append(core)
        spectra.append(spectrum)
        open_beam.append(
            not has_dips(
                spectrum.sample,
                spectrum.empty,
                config.open_beam_sigma,
                exposure,
                config.energy_binning,
            )
        )

    mixtures = find_mixtures(spectra, config.boundary_sigma)
    groups = []
    if spectra:
        groups = group_sections(
            spectra,
            range(len(spectra)),
            np.median(empty[inner if inner.any() else beam], axis=0),
            config.min_pixel_separation,
            exposure,
            config.energy_binning,
        )
    sections = [group[0] for group in groups]
    fractions = uncertainties = pixel_chi2 = section_labels = None
    if config.pixel_map and sections:
        bases = [_summed(spectra, group, exposure) for group in groups]
        fractions, uncertainties, pixel_chi2 = map_pixels(
            sample,
            empty,
            bases,
            beam,
            exposure,
            config.energy_binning,
            config.mix_penalty,
        )
        section_labels = split_groups(
            section_map(fractions, sections, beam, config.section_threshold),
            labels,
            groups,
        )

    return Segmentation(
        labels=labels,
        beam=beam,
        cores=cores,
        spectra=spectra,
        open_beam=open_beam,
        directions=directions,
        eigenvalues=eigenvalues,
        noise_edge=edge,
        scores=scores,
        merges=merges,
        boundaries=boundaries,
        mixtures=mixtures,
        sections=sections,
        section_groups=groups,
        fractions=fractions,
        fraction_uncertainties=uncertainties,
        pixel_chi2=pixel_chi2,
        section_labels=section_labels,
    )


# --------------------------------------------------------------------------
# Input and output
# --------------------------------------------------------------------------


def pseudo_counts(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    min_transmission: float = 0.2,
    min_valid: float = 0.1,
    min_flux: float = 0.05,
    iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Equivalent sample and empty counts of already-normalised data.

    :func:`segment` models the noise from the counts of the two runs. When
    only the transmission ``T`` of each pixel and its uncertainty ``s``
    are kept, the counts can be put back: for a ratio of two Poisson
    counts ``T = S / O``, ``s**2 = T * (1 + T) / O``. Each bin of each
    pixel gives an estimate of ``O`` this way, but it is unreliable where
    ``T`` is near zero (a black resonance) or the error is zero (outside
    the beam). So ``O`` is modelled as a pixel level times a flux
    spectrum, ``O = a(pixel) f(bin)``, fitted by medians in the log to the
    bins where ``T`` is well measured, and ``S = T O``. The transmissions
    are kept exactly; only the noise model is approximated.

    Args:
        transmission: The transmission of each pixel, (pixels, bins) or
            (rows, cols, bins).
        uncertainty: Its standard error, the same shape.
        min_transmission: Bins with a lower transmission do not take part
            in the fit of the flux.
        min_valid: Pixels with less than this share of usable bins are
            taken to be outside the beam, and get no counts.
        min_flux: Pixels whose flux is less than this fraction of the
            bright beam's (its 90th percentile) are outside the beam too.
            Around the beam there is a dim halo whose ratios follow the
            fall-off of the flux, not a material. It is about 50 times
            dimmer than the beam, so it is cut here rather than left to
            the penumbra test, whose median it would drag down.
        iterations: The rounds of the alternating median fit.

    Returns:
        The equivalent sample and empty counts, the shape of the input.

    Raises:
        ValueError: If the shapes differ, or no pixel is usable.
    """
    t = np.asarray(transmission, dtype=float)
    s = np.asarray(uncertainty, dtype=float)
    if t.shape != s.shape:
        raise ValueError(
            f"The transmission and uncertainty differ in shape: {t.shape} and {s.shape}."
        )
    shape = t.shape
    t = t.reshape(-1, shape[-1])
    s = s.reshape(-1, shape[-1])
    valid = np.isfinite(t) & np.isfinite(s) & (s > 0) & (t > min_transmission)
    log_o = np.full(t.shape, np.nan)
    log_o[valid] = np.log(t[valid] * (1.0 + t[valid]) / s[valid] ** 2)

    in_beam = valid.mean(axis=1) >= min_valid
    if not in_beam.any():
        raise ValueError("No pixel has enough usable bins.")
    level = np.zeros(t.shape[0])
    flux = np.zeros(t.shape[1])
    inner = log_o[in_beam]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
        for _ in range(iterations):
            flux = np.nanmedian(inner - level[in_beam, None], axis=0)
            known = np.isfinite(flux)
            if not known.any():
                raise ValueError("No bin has enough usable pixels.")
            # bins with no usable pixel (black everywhere) take the
            # flux of their neighbours
            flux = np.interp(np.arange(flux.size), np.flatnonzero(known), flux[known])
            level[in_beam] = np.nanmedian(inner - flux[None, :], axis=1)

    if min_flux > 0:
        bright = np.percentile(level[in_beam], 90)
        in_beam &= level >= bright + np.log(min_flux)
    empty = np.where(in_beam[:, None], np.exp(level[:, None] + flux[None, :]), 0.0)
    sample = np.clip(np.nan_to_num(t), 0.0, None) * empty
    return sample.reshape(shape), empty.reshape(shape)


def segment_normalised(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    shape: tuple[int, int] | None = None,
    config: SegmentationConfig | None = None,
) -> Segmentation:
    """:func:`segment` for data that were already divided by the empty run.

    The transmission and its uncertainty are turned into equivalent counts
    (:func:`pseudo_counts`), which are segmented as a sample and an empty
    run with an exposure of 1. The summed spectra are then the ratios of
    the equivalent counts, which are the uncertainty-weighted means of the
    pixels' transmissions.

    Args:
        transmission: The transmission of each pixel, (pixels, bins) or
            (rows, cols, bins).
        uncertainty: Its standard error, the same shape.
        shape: The rows and columns of the detector, as for :func:`segment`.
        config: The settings.

    Returns:
        The segmentation.
    """
    sample, empty = pseudo_counts(transmission, uncertainty)
    return segment(sample, empty, shape, config, exposure=1.0)


def segmentation_arrays(
    result: Segmentation,
    x_bins: np.ndarray,
    *,
    instrument: str | None = None,
    used_flight_path: float | None = None,
    time_offset: float | None = None,
    time_bin: float | None = None,
) -> dict:
    """The regions and their spectra as named arrays.

    These are the arrays :func:`save_segmentation` writes, and that the CNN
    and the fit read: ``spectra_samples`` (one transmission per region),
    ``spectra_uncertainties``, ``x_bins``, the label image and the
    diagnostics. They also hold ``sections`` (the region naming each
    section), ``section_of_region`` (the section each region belongs to) and
    ``mixture_of_region`` (for each region, its weights as a mix of the
    others, all zero if it is not one). When the pixels were mapped they hold
    ``fractions`` and ``fraction_uncertainties`` (rows, cols, sections),
    ``pixel_chi2`` and the full-resolution ``section_labels``. When they are
    given, ``instrument`` (its name), ``used_flight_path`` (the flight path
    the energies were converted with, in metres) and ``time_offset`` (the
    time offset the energies lack, in seconds) are kept too, and
    ``time_bin`` (the width of the run's time frames, in seconds) when the
    run's file set it.
    """
    n = result.n_regions
    section_of_region = np.full(n, -1, dtype=int)
    for representative, group in zip(result.sections, result.section_groups):
        section_of_region[group] = representative
    mixture_of_region = np.zeros((n, n))
    for region, parts, weights, _ in result.mixtures:
        mixture_of_region[region, list(parts)] = weights
    arrays = {
        "sections": np.array(result.sections, dtype=int),
        "section_of_region": section_of_region,
        "mixture_of_region": mixture_of_region,
    }
    if result.fractions is not None:
        arrays.update(
            fractions=result.fractions,
            fraction_uncertainties=result.fraction_uncertainties,
            pixel_chi2=result.pixel_chi2,
            section_labels=result.section_labels,
        )
    arrays.update(
        spectra_samples=np.array([s.transmission for s in result.spectra]).reshape(
            n, -1
        ),
        spectra_uncertainties=np.array([s.uncertainty for s in result.spectra]).reshape(
            n, -1
        ),
        sample_counts=np.array([s.sample for s in result.spectra]).reshape(n, -1),
        empty_counts=np.array([s.empty for s in result.spectra]).reshape(n, -1),
        region_pixels=np.array([s.n_pixels for s in result.spectra], dtype=int),
        open_beam=np.array(result.open_beam, dtype=bool),
        x_bins=np.asarray(x_bins),
        labels=result.labels,
        cores=np.array(result.cores).reshape(n, *result.labels.shape),
        beam=result.beam,
        eigenvalues=result.eigenvalues,
        noise_edge=result.noise_edge,
    )
    if instrument is not None:
        arrays["instrument"] = np.array(instrument)
    if used_flight_path is not None:
        arrays["used_flight_path"] = np.array(float(used_flight_path))
    if time_offset is not None:
        arrays["time_offset"] = np.array(float(time_offset))
    if time_bin is not None:
        arrays["time_bin"] = np.array(float(time_bin))
    return arrays


def save_segmentation(
    path: str | Path,
    result: Segmentation,
    x_bins: np.ndarray,
    *,
    instrument: str | None = None,
    used_flight_path: float | None = None,
    time_offset: float | None = None,
    time_bin: float | None = None,
) -> None:
    """Save the regions and their spectra (:func:`segmentation_arrays`) to a ``.npz``."""
    np.savez(
        path,
        **segmentation_arrays(
            result,
            x_bins,
            instrument=instrument,
            used_flight_path=used_flight_path,
            time_offset=time_offset,
            time_bin=time_bin,
        ),
    )


# The arrays the classification and the element search read.
SECTION_ARRAYS = (
    "spectra_samples",
    "spectra_uncertainties",
    "open_beam",
    "region_pixels",
    "mixture_of_region",
    "x_bins",
    "empty_counts",
    "instrument",
    "used_flight_path",
    "time_offset",
    "time_bin",
)


def load_sections(source: str | Path | Mapping[str, np.ndarray]) -> dict:
    """The sections' spectra, from a saved segmentation or from its arrays.

    Args:
        source: The ``.npz`` file written by :func:`save_segmentation`, or the
            dict :func:`segmentation_arrays` gives.

    Returns:
        The arrays of :data:`SECTION_ARRAYS` that the source has.

    Raises:
        KeyError: If it has no ``spectra_samples``, ``open_beam`` or
            ``region_pixels``.
    """
    if isinstance(source, (str, Path)):
        with np.load(source) as data:
            arrays = {k: np.asarray(data[k]) for k in SECTION_ARRAYS if k in data}
    else:
        arrays = {k: np.asarray(source[k]) for k in SECTION_ARRAYS if k in source}
    for required in ("spectra_samples", "open_beam", "region_pixels"):
        if required not in arrays:
            raise KeyError(f"The segmentation has no {required!r}.")
    return arrays


class RunGeometry(NamedTuple):
    """What a run's file says about where it was measured.

    Attributes:
        instrument: The instrument, or None when the file does not name one
            we know.
        flight_path: The flight path its energies were converted with, in
            metres, or None when the file does not hold it.
        time_offset: The time offset its energies were converted with, in
            seconds (0 for runs converted by Mantid).
        time_bin: The width of its time frames, in seconds, when the file
            sets it, in place of the instrument's ``time_bin``.
    """

    instrument: Instrument | None = None
    flight_path: float | None = None
    time_offset: float = 0.0
    time_bin: float | None = None


def workspace_geometry(ws) -> RunGeometry:
    """The instrument of a workspace, and the flight path of its energy axis.

    The flight path is only read from a workspace in energy: the geometry of
    one in time of flight is not the one its energies will be converted with.
    """
    in_energy = ws.getAxis(0).getUnit().unitID() == "Energy"
    return RunGeometry(instrument_of(ws), flight_path_of(ws) if in_energy else None)


def workspace_counts(ws) -> tuple[np.ndarray, tuple[int, int] | None, np.ndarray]:
    """The counts of a workspace as one row per pixel, with its bin edges.

    The pixels are placed by detector ID (see :func:`_by_detector`).
    """
    image, shape = _by_detector(ws, ws.extractY())
    return image, shape, np.array(ws.x(0))


def _by_detector(ws, values: np.ndarray) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Put one row of values per workspace index into detector order.

    The pixels of the instrument's detector bank (its ``detector_bank``)
    are placed by detector ID, which runs row by row from 1. A workspace
    without that bank is kept in workspace order, with no shape.
    """
    instrument = instrument_of(ws) or get_instrument()
    bank = ws.getInstrument().getComponentByName(instrument.detector_bank)
    if bank is None or not hasattr(bank, "xpixels"):
        return np.nan_to_num(np.asarray(values, dtype=float)), None
    rows, cols = bank.ypixels(), bank.xpixels()
    detector_to_index = ws.getDetectorIDToWorkspaceIndexMap(True, True)
    image = np.zeros((rows * cols, values.shape[1]))
    for detector_id, index in detector_to_index.items():
        if 1 <= detector_id <= rows * cols:
            image[detector_id - 1] = values[index]
    return np.nan_to_num(image), (rows, cols)


class NormalisedRun(NamedTuple):
    """A normalised map, as :func:`normalised_workspace` reads it."""

    transmission: np.ndarray
    uncertainty: np.ndarray
    shape: tuple[int, int] | None
    x_bins: np.ndarray
    geometry: RunGeometry


def normalised_workspace(
    ws, l2: float | None = None, instrument: str | Instrument | None = None
) -> NormalisedRun:
    """A normalised (sample / empty) map held in a workspace, in energy.

    A map in time of flight is converted with
    :func:`nrti_analysis.loading.load_and_normalise.convert_TOF_to_energy`,
    using the instrument's geometry. A map that is already in energy is used
    as it is.

    Args:
        ws: The workspace.
        l2: The sample-detector distance to convert a map in time of flight
            with, in metres. By default the instrument's.
        instrument: The instrument. By default the one the workspace names,
            or :data:`nrti_analysis.instrument.DEFAULT`.

    Returns:
        The transmission and its uncertainty, one row per pixel in detector
        order, the detector shape, the energy bin edges, and the geometry.
    """
    known = instrument_of(ws)
    instrument = get_instrument(instrument) if instrument is not None else known
    if ws.getAxis(0).getUnit().unitID() == "TOF":
        from nrti_analysis.loading.load_and_normalise import convert_TOF_to_energy

        geometry = instrument or get_instrument()
        ws = convert_TOF_to_energy(
            ws,
            l2=geometry.detector_distance if l2 is None else l2,
            output_name="normalised_map_energy",
            source_distance=geometry.source_distance,
        )
    transmission, shape = _by_detector(ws, ws.extractY())
    uncertainty, _ = _by_detector(ws, ws.extractE())
    found = workspace_geometry(ws)
    return NormalisedRun(
        transmission,
        uncertainty,
        shape,
        np.array(ws.x(0)),
        RunGeometry(instrument or found.instrument, found.flight_path),
    )


def load_normalised(
    path: str | Path,
    l2: float | None = None,
    instrument: str | Instrument | None = None,
) -> NormalisedRun:
    """A normalised (sample / empty) map from a file, in energy.

    See :func:`normalised_workspace`.
    """
    from mantid.simpleapi import Load

    ws = Load(Filename=str(path), OutputWorkspace="normalised_map")
    return normalised_workspace(ws, l2, instrument)


def workspace_frames(ws) -> float | None:
    """The good frames of a run, from its logs, or None if they are not logged."""
    run = ws.getRun()
    if not run.hasProperty("good_frames"):
        return None
    value = run.getProperty("good_frames").value
    value = float(np.asarray(value).ravel()[-1]) if np.ndim(value) else float(value)
    return value if value > 0 else None


class LoadedRun(NamedTuple):
    """The counts of a run, and what its file says about them.

    Attributes:
        counts: One row of counts per pixel, or an image (rows, cols, bins).
        shape: The detector rows and columns, or None.
        x_bins: The energy bin edges (meV), or None.
        frames: How much beam the run had, or None when it is not logged:
            its good frames, or for a LumaCam run its proton charge or the
            beam pulses its camera recorded.
        geometry: The instrument and flight path the file names.
        beam_unit: What ``frames`` counts: ``"frames"``, ``"uAh"`` or
            ``"triggers"``.
    """

    counts: np.ndarray
    shape: tuple[int, int] | None
    x_bins: np.ndarray | None
    frames: float | None
    geometry: RunGeometry
    beam_unit: str = "frames"


def run_exposure(sample: LoadedRun, empty: LoadedRun) -> float:
    """The sample run's exposure relative to the empty run's.

    The ratio of the beam each had, or 1 when either does not log it.

    Raises:
        ValueError: If the two runs log their beam in different units.
    """
    if not sample.frames or not empty.frames:
        return 1.0
    if sample.beam_unit != empty.beam_unit:
        raise ValueError(
            f"The sample run's beam is in {sample.beam_unit} and the empty "
            f"run's in {empty.beam_unit}; give the exposure."
        )
    return sample.frames / empty.frames


def workspace_run(ws) -> LoadedRun:
    """The counts of a workspace and what it says about them."""
    counts, shape, x_bins = workspace_counts(ws)
    return LoadedRun(
        counts, shape, x_bins, workspace_frames(ws), workspace_geometry(ws)
    )


def _load_counts(
    path: Path, key: str | None, x_bins: np.ndarray | None = None
) -> LoadedRun:
    """Load counts from a Mantid file, an array in a .npz file or a LumaCam run.

    A LumaCam run is put on ``x_bins`` when they are given (those of the
    other run of a pair); the others keep the bins their files hold.
    """
    from nrti_analysis.loading.lumacam import is_lumacam_run, load_lumacam

    if is_lumacam_run(path):
        return load_lumacam(path, x_bins=x_bins)
    if path.suffix == ".npz":
        with np.load(path) as data:
            if key is None:
                raise ValueError(f"Give the name of the array to use from {path}.")
            x_bins = data["x"] if "x" in data else data.get("x_bins")
            return LoadedRun(data[key], None, x_bins, None, RunGeometry())
    from mantid.simpleapi import Load

    ws = Load(Filename=str(path), StoreInADS=False)
    return workspace_run(ws)


def segmentation_figure(result: Segmentation, x_bins: np.ndarray):
    """Draw the regions, the section map, the spectra and the share maps.

    Returns:
        The matplotlib figure. It is not shown or saved; in a script call
        ``plt.show()``, or use :func:`plot_segmentation` to write a file.
    """
    import matplotlib.pyplot as plt

    def draw_labels(axes, labels):
        axes.imshow(
            np.ma.masked_where(labels != BOUNDARY, np.ones(labels.shape)),
            cmap="Greys",
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        axes.imshow(
            np.ma.masked_less(labels, 0),
            cmap="tab10",
            vmin=0,
            vmax=9,
            interpolation="nearest",
        )

    centres = 0.5 * (x_bins[1:] + x_bins[:-1])
    mapped = result.fractions is not None
    n_sections = len(result.sections) if mapped else 0
    columns = max(3, n_sections) if mapped else 2
    rows = 2 if mapped else 1
    figure = plt.figure(figsize=(5.5 * columns, 5.5 * rows))
    regions = figure.add_subplot(rows, columns, 1)
    draw_labels(regions, result.labels)
    regions.set_title(
        f"{result.n_regions} regions (boundaries grey), "
        f"{result.n_directions} signal directions"
    )
    if mapped:
        sections = figure.add_subplot(rows, columns, 2)
        draw_labels(sections, result.section_labels)
        sections.set_title("section of each pixel (mixed grey)")
    spectra = figure.add_subplot(rows, columns, 3 if mapped else 2)
    for value, spectrum in enumerate(result.spectra):
        tag = " (open beam)" if result.open_beam[value] else ""
        for region, parts, weights, _ in result.mixtures:
            if region == value:
                tag += (
                    " (like "
                    + " + ".join(f"{w:.2f}x{p}" for p, w in zip(parts, weights))
                    + ")"
                )
        spectra.plot(
            centres,
            spectrum.transmission,
            lw=0.7,
            color=plt.cm.tab10(value),
            label=f"region {value}: {spectrum.n_pixels} px{tag}",
        )
    spectra.set_xscale("log")
    spectra.set_xlabel("energy (units of x_bins)")
    spectra.set_ylabel("transmission")
    spectra.legend()
    for k, value in enumerate(result.sections if mapped else []):
        axes = figure.add_subplot(rows, columns, columns + 1 + k)
        image = axes.imshow(
            result.fractions[..., k], vmin=0, vmax=1, interpolation="nearest"
        )
        group = result.section_groups[k] if result.section_groups else [value]
        axes.set_title(
            f"share of region{'s' if len(group) > 1 else ''} {group} in each pixel"
        )
        figure.colorbar(image, ax=axes, fraction=0.046)
    figure.tight_layout()
    return figure


def plot_segmentation(
    path: str | Path, result: Segmentation, x_bins: np.ndarray
) -> None:
    """Write the figure of :func:`segmentation_figure` to a file."""
    import matplotlib.pyplot as plt

    figure = segmentation_figure(result, x_bins)
    figure.savefig(path, dpi=100)
    plt.close(figure)


def describe_segmentation(result: Segmentation) -> list[str]:
    """What the segmentation found, as lines of text."""
    lines = []
    lines.append(
        f"{result.n_directions} signal directions (eigenvalues "
        f"{np.round(result.eigenvalues[: result.n_directions + 1], 2).tolist()}, "
        f"noise edge {result.noise_edge:.2f})"
    )
    for value, spectrum in enumerate(result.spectra):
        tag = ", open beam" if result.open_beam[value] else ""
        lines.append(f"region {value}: {spectrum.n_pixels} pixels{tag}")
    for kept, absorbed, chi2 in result.merges:
        lines.append(f"merged cluster {absorbed} into {kept} (chi2/dof {chi2:.2f})")
    for region, parts, chi2 in result.boundaries:
        lines.append(
            f"cluster {region} is a boundary, a mix of clusters {list(parts)} (chi2/dof {chi2:.2f})"
        )
    lines.append(f"{int(np.sum(result.labels == BOUNDARY))} boundary pixels left out")
    for region, parts, weights, chi2 in result.mixtures:
        mix = " + ".join(f"{w:.2f} x region {p}" for p, w in zip(parts, weights))
        lines.append(
            f"region {region} looks like {mix} (chi2/dof {chi2:.2f}); kept as a section"
        )
    lines.append(f"sections, as groups of regions: {result.section_groups}")
    if result.section_labels is not None:
        counts = {
            value: int(np.sum(result.section_labels == value))
            for value in range(result.n_regions)
        }
        mixed = int(np.sum(result.section_labels == BOUNDARY))
        lines.append(f"section map, pixels per section: {counts}, mixed: {mixed}")
        lines.append(f"median pixel chi2/dof: {np.nanmedian(result.pixel_chi2):.2f}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Segment a sample run and its empty run, and save the region spectra."""
    parser = argparse.ArgumentParser(
        description="Find the regions of an imaging run with distinct spectra.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=None,
        help="The sample run (.nxs, .npz, or a LumaCam run directory).",
    )
    parser.add_argument(
        "--empty",
        type=Path,
        default=None,
        help="The empty run (.nxs, .npz, or a LumaCam run directory).",
    )
    parser.add_argument(
        "--normalised",
        type=Path,
        default=None,
        help="A map already divided by the empty run (.nxs, with uncertainties), "
        "instead of --sample and --empty.",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=None,
        help="The sample-detector distance used to convert a --normalised map from "
        "time of flight to energy (default: the instrument's).",
    )
    parser.add_argument(
        "--instrument",
        default=None,
        help="The instrument the runs are from (default: the one their files name, "
        f"or {get_instrument().name} for .npz arrays).",
    )
    parser.add_argument(
        "--sample-key",
        default=None,
        help="When --sample is a .npz file (which holds several named arrays), the "
        "name of the array with the sample counts. Not needed for .nxs files.",
    )
    parser.add_argument(
        "--empty-key",
        default=None,
        help="The same as --sample-key, for the empty run.",
    )
    parser.add_argument(
        "--shape", type=int, nargs=2, default=None, help="Detector rows and columns."
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="The .npz file to write."
    )
    parser.add_argument(
        "--plot", type=Path, default=None, help="A .png of the regions to write."
    )
    parser.add_argument(
        "--exposure",
        type=float,
        default=None,
        help="The sample run's exposure relative to the empty run's. By default the ratio "
        "of the beam each had (good frames, or a LumaCam run's proton charge), or 1 if "
        "it is not logged.",
    )
    defaults = SegmentationConfig()
    parser.add_argument(
        "--pixel-scale",
        action="store_true",
        help="Divide out each pixel's broadband level (if the beam moved between runs).",
    )
    parser.add_argument(
        "--no-pixel-map",
        dest="pixel_map",
        action="store_false",
        help="Do not map each pixel to the sections at full resolution.",
    )
    for name in (
        "section_threshold",
        "min_pixel_separation",
        "mix_penalty",
        "max_background",
        "energy_binning",
        "pool",
        "smoothing",
        "max_clusters",
        "majority_size",
        "erosion",
        "min_region_pixels",
        "merge_sigma",
        "penumbra_fraction",
    ):
        value = getattr(defaults, name)
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=type(value), default=value
        )
    args = parser.parse_args(argv)
    if (args.normalised is None) == (args.sample is None or args.empty is None):
        parser.error("give either --sample and --empty, or --normalised")
    if args.instrument is not None:
        try:
            get_instrument(args.instrument)
        except ValueError as exc:
            parser.error(str(exc))
    config = SegmentationConfig(
        **{
            name: getattr(args, name)
            for name in SegmentationConfig.__dataclass_fields__
            if hasattr(args, name)
        }
    )

    if args.normalised is not None:
        try:
            run = load_normalised(args.normalised, args.l2, args.instrument)
        except Exception as exc:  # Mantid raises its own errors
            print(f"Error: could not load the map: {exc}", file=sys.stderr)
            return 1
        x_bins, geometry = run.x_bins, run.geometry
        shape = tuple(args.shape) if args.shape else run.shape
        result = segment_normalised(run.transmission, run.uncertainty, shape, config)
    else:
        try:
            sample = _load_counts(args.sample, args.sample_key)
            empty = _load_counts(args.empty, args.empty_key, sample.x_bins)
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: could not load the runs: {exc}", file=sys.stderr)
            return 1
        x_bins, geometry = sample.x_bins, sample.geometry
        shape = tuple(args.shape) if args.shape else sample.shape
        exposure = args.exposure
        if exposure is None:
            try:
                exposure = run_exposure(sample, empty)
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
        print(f"exposure of the sample run relative to the empty run: {exposure:.4f}")
        result = segment(sample.counts, empty.counts, shape, config, exposure)
    instrument = (
        get_instrument(args.instrument)
        if args.instrument is not None
        else geometry.instrument or get_instrument()
    )
    save_segmentation(
        args.output,
        result,
        x_bins,
        instrument=instrument.name,
        used_flight_path=geometry.flight_path or instrument.flight_path,
        time_offset=instrument.time_offset - geometry.time_offset,
        time_bin=geometry.time_bin,
    )
    print("\n".join(describe_segmentation(result)))
    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")  # the command line never shows the figure
        plot_segmentation(args.plot, result, x_bins)
    return 0


if __name__ == "__main__":
    sys.exit(main())
