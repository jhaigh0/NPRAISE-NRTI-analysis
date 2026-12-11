"""Fit a measured region against the local ENDF database.

This is the theoretical counterpart of :mod:`nrti_analysis.analysis.fit_abundances`.
Where that module fits a measured spectrum against a dictionary of *measured*
spectra, this one fits it against cross-section templates reconstructed from
the ENDF evaluation of each element.

The physics is the transmission law. A sample of areal density :math:`N`
atoms per unit area and thickness :math:`t` attenuates the neutron beam by

.. math:: T(E) = \\exp(-N\\,t\\,\\sigma(E))

so a measured profile and a cross-section can be compared directly without
knowing the neutron flux or the detector response: the flux cancels in the
ratio of the sample region to the empty region.

The fit is a non-negative least squares fit of the transmission

.. math:: T(E) = \\exp\\left(-\\sum_i c_i\\,\\sigma_i(E)\\right)

where the coefficients :math:`c_i` are the areal densities of the elements.
The detector's energy resolution is not known exactly, so a Gaussian
broadening of the templates is fitted alongside the compositions.

Example::

    from nrti_analysis.analysis.fit_endf import fit_region

    result = fit_region(profile, ["Cu", "Zn"])
    print(result.dominant, result.fractions)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from nrti_analysis.endf_data.templates import (
    TemplateSet,
    build_fine_isotope_templates,
    build_fine_templates,
)
from nrti_analysis.instrument import NGEM

from .broadening_cache import (
    BroadeningKey,
    cache_path_for,
    load_cached_matrix,
    store_cached_matrix,
)
from .sample_metadata import SampleMetadata

__all__ = [
    "DEFAULT_BROADENINGS",
    "DEFAULT_DETECTOR_WIDTH",
    "DEFAULT_DETECTOR_WIDTHS",
    "DEFAULT_REFINEMENT",
    "DEFAULT_RESOLUTION_FACTORS",
    "ENDFfitResult",
    "fit_region",
    "fit_regions",
    "main",
]


# The relative energy resolutions that are tried when fitting.
#
# The resolution of the instrument has been MEASURED, from the gold
# foil standard (see `scripts/calibrate_resolution.py`), so it does not have to
# be guessed. What is left over after the known terms - the
# time-of-flight binning and the analysis grid - is the detector's own
# resolution, and that is the single number that is fitted.
#
# The values here are only used when the caller asks for a search. The
# default is the measured value, given below.
DEFAULT_BROADENINGS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03)

# The factors by which the *known* resolution of the instrument is
# multiplied when the resolution is derived from the geometry rather
# than fitted as a constant. The known part is the broadening of the
# time-of-flight binning and of the analysis grid; the detector's own
# resolution is fitted separately and added in quadrature.
#
# The time-of-flight binning gives a resolution that depends on the
# energy: the flight time falls as the square root of the energy, so the
# relative resolution dE/E = 2*dt/t grows as the square root of the
# energy. It is 0.0012 at 1 eV, 0.028 at 500 eV and 0.068 at 3000 eV.
# A constant broadening cannot reproduce that, and using one biases the
# fitted amount of material, because the sharp resonances at low energy
# are widened too much.
#
# The default is 1.0, which is the measured value. The search is only
# there for data from a different instrument or a different setting.
DEFAULT_RESOLUTION_FACTORS = (1.0,)

# The detector's own energy resolution, as a relative Gaussian width.
#
# This was measured from the gold foil standard, using the 60.2914 eV
# resonance of gold-197, which is sharp enough for the resolution of the
# instrument to dominate its measured width. The calibration measures
# the TOTAL relative width of 0.850 % at 60 eV. The known terms are
# subtracted from it in quadrature: 0.265 % from the time-of-flight
# binning, 0.367 % from the moderator pulse, 0.207 % from the Doppler
# broadening of the foil and 0.144 % from the analysis grid, which
# leaves 0.674 % for the detector.
#
# The detector's resolution does not depend on the energy, so one number
# describes the whole range. The default is the measured value. The
# values tried when a search is asked for bracket it.
DEFAULT_DETECTOR_WIDTH = 0.00674
DEFAULT_DETECTOR_WIDTHS = (
    0.004,
    0.006,
    0.00674,
    0.010,
    0.012,
)

# The distance from the moderator to the sample, in metres, and the
# sample-detector distance, in metres. The flight path of the
# instrument is the sum of the two.
DEFAULT_MODERATOR_DISTANCE = NGEM.source_distance
DEFAULT_L2 = NGEM.detector_distance

# The flight path of the instrument, in metres, and the width of a time of
# flight bin, in seconds. These give the resolution of the measurement.
#
# The flight path is the distance from the moderator to the detector
# bank. The pipeline converts the time of flight to energy by moving the
# moderator to 22.8 m and the detector bank to the sample-detector
# distance, so the path that the conversion uses is 23.43 m, and that is
# the path the resolution has to be worked out from.
DEFAULT_FLIGHT_PATH = DEFAULT_MODERATOR_DISTANCE + DEFAULT_L2
DEFAULT_TIME_BIN = NGEM.time_bin

# The width of the initial neutron pulse, in seconds.
#
# The neutrons that leave the spallation target are moderated in a small
# water moderator, and the spread of their arrival times at the detector
# is about 400 ns. This is a time uncertainty like the time-of-flight
# binning, so it gives a relative energy resolution that grows as the
# square root of the energy, and it is added in quadrature with the
# binning.
#
# The value is the one quoted for the INES beamline of the ISIS Neutron
# and Muon Source in Marcucci et al., Scientific Reports 15, 19344
# (2025), which is the instrument this data was measured on.
DEFAULT_MODERATOR_PULSE = NGEM.moderator_pulse

# The width of the analysis grid, in log energy. The pipeline rebins the
# data onto a grid of bins that are 0.5 % wide, which averages the
# spectrum over that width and so broadens every feature in it.
DEFAULT_REBIN_WIDTH = 0.005

# The temperature of the samples, in kelvin, and the constants that the
# Doppler broadening needs.
#
# The samples are metal foils that sit in the beam at room temperature,
# so their nuclei are moving and the resonances are Doppler broadened.
# The templates are reconstructed from the resolved resonance parameters
# of the ENDF evaluation, which are given at zero kelvin, so this
# broadening has to be applied to them.
#
# The temperature is a property of the measurement rather than of the
# instrument, so it can be given per sample. The value here is the
# default, and it is the one to use when nothing else is known.
DEFAULT_SAMPLE_TEMPERATURE = 293.6
NEUTRON_MASS = 1.67492749804e-27
ATOMIC_MASS_UNIT = 1.66053906660e-27
BOLTZMANN = 1.380649e-23
JOULES_PER_EV = 1.602176634e-19

# How many times finer than the measurement grid the cross-sections are
# evaluated on. The measurement grid has a step of about 0.5 %, which is
# 1.15 eV at 230 eV, and that badly undersamples the narrow resonances of
# copper and niobium. Sixty times finer resolves every resonance.
DEFAULT_REFINEMENT = 60

# The width, in log energy, of the smoothing that separates the narrow
# resonances of a cross-section from its smooth continuum. A value of 0.25
# corresponds to a Gaussian of about 25 % of the energy, which is far wider
# than any resonance of interest but much narrower than the energy range.
DEFAULT_CONTINUUM_WIDTH = 0.25

# How far above the floor a bin has to be before it is used in a fit that
# leaves out the saturated bins. A bin at the floor carries no information
# about the amount of material, and a bin just above it carries very
# little, because the noise there is large.
_UNSATURATED_THRESHOLD = 3.0

# The largest number of start points that are tried for a fit. The fit is
# started from several points, because the exponential model has local
# minima, and one of the starts puts all the weight on a single element.
# That is a sensible thing to do for a handful of elements, but it costs
# one full fit per element, so with hundreds of candidates it becomes the
# dominant cost. Above this many elements only the generic starts are
# used, which is enough because the elements are then well separated.
_MAX_STARTS = 32

# The smallest depth of feature that an element has to have over the
# measured energy range for the spectrum to constrain it. The depth is
# the range of the broadened cross-section over the measurement grid
# divided by its mean.
#
# An element whose cross-section is flat over the range cannot be told
# apart from a change in the overall amount of material, so the fit can
# give it an arbitrarily large abundance and let the amplitude absorb
# the difference. The elements that run away are the flat ones: lead is
# 0.001, iron 0.036, titanium 0.068, chromium 0.144 and nickel 0.192,
# while the elements the spectrum really constrains are vanadium 1.20,
# copper 2.36, zinc 17.2 and cobalt 70.7. The threshold sits in the gap.
_MIN_FEATURE_DEPTH = 0.5


@dataclass
class ENDFfitResult:
    """The result of fitting one region against a set of ENDF templates.

    Attributes:
        symbols: The elements that were fitted.
        areal_densities: The fitted areal density of each element, in
            barns inverse, so that a coefficient multiplies a cross-section
            in barns to give an optical thickness.
        fractions: The composition of the region. The areal densities are
            normalised to sum to one, which is meaningful because the
            elements are scaled to the same total cross-section first.
        dominant: The element that makes up the largest fraction.
        residual: The measured transmission minus the modelled one.
        rms_residual: The root mean square of the residual, in units of
            the transmission.
        broadening: The relative energy resolution that gave the best fit.
        correlations: The correlation of the measured profile with each
            template, which is a quick check on the identification.
        excluded: The elements that were left out of the fit, because they
            have no cross-section over the energy range and so carry no
            information.
        floor: The transmission floor that was assumed, which is the level at
            which the deepest dip saturates.
        saturated: Whether the deepest dip is clipped by the floor. When it
            is, the depth of the dip carries no information about the
            amount of material, so the fitted abundances are not
            quantitative.
        resonance_areal_densities: The areal density of each element that
            comes from its narrow resonances. This is the part of the
            abundance that is specific to the element, because the
            resonances sit at energies where no other element has one.
        continuum_areal_densities: The areal density of each element that
            comes from its smooth continuum. The continua of the elements
            are very similar to each other, so this part is degenerate and
            is not a reliable measure of the abundance.
        continuum_split: Whether the resonance and the continuum were
            fitted separately.
        fixed_composition: The composition that was held fixed, if the fit
            was constrained to a known composition.
        unsaturated_bins: The number of bins that were used in the fit. When
            the dip is saturated, the bins at the bottom of the dip carry
            no information about the amount of material, so they are left
            out of the fit.
        mass_fractions: The mass fraction of each element. This is the
            fraction of the sample by mass, which is what a composition is
            normally quoted as. It is ``None`` when the symbols are not
            real elements, because the atomic masses are then unknown.
        optical_thickness_fractions: The share of the modelled optical
            thickness that each element contributes. This is not the same
            as the mass fraction: an element with a small cross-section
            needs a large areal density to make the same dip, so its share
            of the optical thickness understates it.
        total_areal_density: The total number of atoms per barn of the
            region, when it was held fixed by the metadata.
    """

    symbols: list[str]
    areal_densities: np.ndarray
    fractions: np.ndarray
    residual: np.ndarray
    rms_residual: float
    broadening: float
    correlations: dict[str, float] = field(default_factory=dict)
    excluded: list[str] = field(default_factory=list)
    floor: float = 0.0
    saturated: bool = False
    resonance_areal_densities: np.ndarray | None = None
    continuum_areal_densities: np.ndarray | None = None
    continuum_split: bool = False
    fixed_composition: dict[str, float] | None = None
    unsaturated_bins: int = 0
    mass_fractions: np.ndarray | None = None
    optical_thickness_fractions: np.ndarray | None = None
    total_areal_density: float | None = None
    resolution_factor: float = 0.0
    detector_broadening: float = 0.0
    """The relative Gaussian width of the detector, when it was fitted.

    The resolution of the instrument is the sum of this, the width of
    the time-of-flight binning and the width of the analysis grid, added
    in quadrature. It is zero when a constant width was used instead.
    """
    amplitude: float = 1.0
    """The overall factor by which the model is scaled to match the data.

    The measured profile is a transmission that has been divided by its
    median, so that it is one where the sample does not absorb. The
    model is scaled by this factor to be on the same scale. A value
    different from one means the empty-beam measurement and the sample
    measurement are not quite consistent with each other.
    """
    isotopes: dict[str, int] = field(default_factory=dict)
    """The mass number of each entry, when the entries are isotopes."""
    atomic_fractions: np.ndarray | None = None
    """The number fraction of each entry, which is the share of the atoms.

    This is the usual way an isotopic composition is quoted. It is the
    same as the ``fractions`` when the entries are isotopes, because the
    isotopes of an element have nearly the same cross-section scale, but
    it is not the same in general: the ``fractions`` are shares of the
    modelled optical thickness.
    """

    @property
    def dominant(self) -> str:
        """The element that makes up the largest fraction of the region."""
        if not len(self.symbols):
            raise ValueError("The fit has no elements.")
        return self.symbols[int(np.argmax(self.fractions))]


def _transmission(profile: np.ndarray, normalise: bool = True) -> np.ndarray:
    """Convert a measured profile into a transmission.

    The profile is normalised by its median, so that the transmission is one
    where the sample does not absorb. Bins with no counts are given a very
    small transmission rather than being dropped, so that the arrays stay
    the same length.

    Parameters
    ----------
    profile : numpy.ndarray
        The measured profile.
    normalise : bool
        Whether to divide the profile by its median. A profile that has
        already been normalised by the pipeline has to be left alone,
        because dividing it by its median a second time puts it on a
        different scale from the model and the fitted abundances come
        out wrong.
    """
    profile = np.asarray(profile, dtype=float)
    if not normalise:
        return np.clip(profile, 1e-8, None)
    positive = profile[profile > 0]
    reference = np.median(positive) if positive.size else 1.0
    if reference <= 0:
        reference = 1.0
    return np.clip(profile / reference, 1e-8, None)


def _estimate_floor(profile: np.ndarray, normalise: bool = True) -> float:
    """Estimate the transmission floor of a measured profile.

    A deep absorption dip does not reach zero counts: the dip is limited by
    the background and by the detector, so the transmission flattens out at
    some value above zero. The floor is estimated as the smallest
    transmission in the profile, which is where the deepest dip bottoms out.

    A dip that is not saturated has a sharp minimum, so the floor is only
    reported when the bottom of the dip is genuinely flat. Otherwise the
    floor is zero, and the fit can use the full depth of the dip.

    Parameters
    ----------
    profile : numpy.ndarray
        The measured profile.
    normalise : bool
        Whether the profile is normalised by its median before the floor
        is estimated, in the same way as in the fit itself.
    """
    transmission = _transmission(profile, normalise=normalise)
    minimum = float(np.min(transmission))
    if minimum <= 0.0:
        return 0.0

    # A saturated dip has a run of neighbouring bins that all sit at the
    # minimum. A sharp dip has only one or two such bins.
    tolerance = minimum * 1.05 + 1e-12
    at_minimum = transmission <= tolerance
    longest_run = 0
    run = 0
    for flag in at_minimum:
        run = run + 1 if flag else 0
        longest_run = max(longest_run, run)

    # The dip has to be deep enough to be clipped by the floor. A shallow
    # dip that happens to be flat is not saturated.
    if longest_run < 3 or minimum > 0.5:
        return 0.0
    return minimum


def _gaussian_smooth(values: np.ndarray, width_bins: float) -> np.ndarray:
    """Smooth the values with a Gaussian of the given width in bins.

    This is the same as :func:`scipy.ndimage.gaussian_filter1d` with
    ``mode="nearest"``, to within a rounding error of 1e-14, but it is
    much faster when the kernel is wide.

    The direct convolution that SciPy uses costs a number of operations
    proportional to the length of the array times the number of taps in
    the kernel, and the kernel is four times the width in bins. On the
    fine grid the widths reach 330 bins, and the direct convolution is
    then the dominant cost of the whole fit. The Fourier transform does
    the same convolution in a time proportional to the length of the
    array times the logarithm of it, which is far cheaper for a wide
    kernel.

    The edge of the array is replicated, which is what the ``"nearest"``
    mode of SciPy does, so that the result is the same.

    Parameters
    ----------
    values : numpy.ndarray
        The values to smooth.
    width_bins : float
        The standard deviation of the Gaussian, in array elements.

    Returns:
        The smoothed values.
    """
    if width_bins <= 0.0:
        return values
    radius = int(4.0 * width_bins + 0.5)
    if radius == 0:
        # The kernel is a single point, so the values are unchanged.
        return values
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / width_bins) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, (radius, radius), mode="edge")
    return fftconvolve(padded, kernel, mode="valid")


def _broaden(
    cross_section: np.ndarray, relative_width: float, log_step: float
) -> np.ndarray:
    """Apply a Gaussian broadening of the templates.

    The broadening is applied in log energy, because the detector resolves
    a fixed fraction of the energy rather than a fixed amount. A relative
    width of ``relative_width`` therefore corresponds to
    ``relative_width / log_step`` bins of the log energy axis.
    """
    if relative_width <= 0:
        return cross_section
    width_bins = relative_width / log_step
    return _gaussian_smooth(cross_section, width_bins)


def _flight_resolution(
    energies: np.ndarray,
    flight_path: float = DEFAULT_FLIGHT_PATH,
    time_bin: float = DEFAULT_TIME_BIN,
    moderator_pulse: float = 0.0,
) -> np.ndarray:
    """The relative energy resolution of the time-of-flight binning.

    The flight time from the moderator to the detector is
    :math:`t = L/v`, and the width of a time bin gives a relative energy
    resolution of :math:`\\Delta E/E = 2\\Delta t/t`. The resolution
    therefore grows as the square root of the energy.

    The width of the initial neutron pulse is added to the width of the
    bin, because the two are independent time uncertainties and so add
    in quadrature. The pulse is the spread of the arrival times of the
    neutrons that leave the moderator, and it is not a bin of the
    histogram, so it is not divided by the square root of twelve.

    Parameters
    ----------
    energies : numpy.ndarray
        The energies in eV.
    flight_path : float
        The distance from the moderator to the detector, in metres.
    time_bin : float
        The width of a time-of-flight bin, in seconds.
    moderator_pulse : float
        The width of the initial neutron pulse, in seconds.

    Returns:
        The equivalent Gaussian width at each energy, relative.
    """
    energies = np.asarray(energies, dtype=float)
    # The speed of a neutron at the given energy, in metres per second.
    speed = np.sqrt(2.0 * energies * 1.602176634e-19 / 1.67492749804e-27)
    flight_time = flight_path / speed
    # A time-of-flight bin is a uniform interval and not a Gaussian, so
    # the width it gives in energy is the full width of that interval.
    # The Gaussian of the same standard deviation is narrower by the
    # square root of twelve.
    binning = 2.0 * time_bin / flight_time / np.sqrt(12.0)
    if moderator_pulse <= 0.0:
        return binning
    # The width of the initial neutron pulse is already a spread of
    # arrival times, so it is used as it is and is not divided by the
    # square root of twelve.
    pulse = 2.0 * moderator_pulse / flight_time
    return np.sqrt(binning**2 + pulse**2)


def _rebin_resolution(rebin_width: float = DEFAULT_REBIN_WIDTH) -> float:
    """The equivalent Gaussian width of the analysis grid.

    The data are binned onto a grid whose bins are a fixed fraction wide
    in log energy. Binning averages the spectrum over that width, which
    broadens every feature by it. The grid is uniform, so the Gaussian
    of the same standard deviation is narrower by the square root of
    twelve.

    Parameters
    ----------
    rebin_width: The width of the analysis grid, relative.

    Returns:
        The equivalent Gaussian width, relative.
    """
    return rebin_width / np.sqrt(12.0)


def _doppler_resolution(
    energies: np.ndarray,
    mass_number: float,
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE,
) -> np.ndarray:
    """The relative width of the Doppler broadening of a resonance.

    The nuclei of the sample are moving, because the sample is at a
    temperature, and the energy of a neutron in the frame of a nucleus
    is shifted by the motion of that nucleus. The shift is a random
    quantity, so it broadens the resonance.

    The width of the shift is

    .. math::

        \\frac{\\Delta E}{E} = \\sqrt{\\frac{2 k T m_n}{m_t E}}

    where :math:`m_t` is the mass of the target nucleus and
    :math:`m_n` the mass of the neutron. The width therefore grows as
    the inverse square root of the energy, which is the opposite of the
    resolution of the instrument, and it is largest at the low
    epithermal energies where the resonances are sharpest.

    The templates are reconstructed from the resolved resonance
    parameters of the ENDF evaluation, which are given at zero kelvin,
    so this broadening is not in them and has to be applied here.

    Parameters
    ----------
    energies: The energies in eV.
    mass_number: The mass number of the target nucleus.
    temperature: The temperature of the sample in kelvin.

    Returns:
        The relative Gaussian width at each energy.
    """
    if temperature <= 0.0 or mass_number <= 0.0:
        return np.zeros(np.asarray(energies, dtype=float).shape)
    energies = np.asarray(energies, dtype=float)
    # The mass of the target nucleus, in kilograms.
    target_mass = mass_number * ATOMIC_MASS_UNIT
    joules = energies * JOULES_PER_EV
    return np.sqrt(
        2.0 * BOLTZMANN * temperature * NEUTRON_MASS / (target_mass * joules)
    )


def _resolution_sigma(
    energies: np.ndarray,
    detector_sigma: float = 0.0,
    factor: float = 1.0,
    flight_path: float = DEFAULT_FLIGHT_PATH,
    time_bin: float = DEFAULT_TIME_BIN,
    rebin_width: float = DEFAULT_REBIN_WIDTH,
    moderator_pulse: float = DEFAULT_MODERATOR_PULSE,
) -> np.ndarray:
    """The total relative Gaussian width of the resolution.

    The resolution is the sum of four contributions, which are added in
    quadrature because they are independent:

    * the width of the time-of-flight binning, which grows with the
      square root of the energy,
    * the width of the initial neutron pulse, which also grows with the
      square root of the energy,
    * the width of the analysis grid, which is a constant,
    * the resolution of the detector, which is fitted and is a constant.

    Parameters
    ----------
    energies: The energies in eV.
    detector_sigma: The relative Gaussian width of the detector.
    factor: The factor by which the known resolution is multiplied.
    flight_path: The flight path of the instrument, in metres.
    time_bin: The width of a time-of-flight bin, in seconds.
    rebin_width: The width of the analysis grid, relative.
    moderator_pulse: The width of the initial neutron pulse, in seconds.

    Returns:
        The relative Gaussian width at each energy.
    """
    known = _rebin_resolution(rebin_width)
    if factor > 0.0:
        tof = _flight_resolution(energies, flight_path, time_bin, moderator_pulse)
        known = np.sqrt(known**2 + (factor * tof) ** 2)
    return np.sqrt(detector_sigma**2 + known**2)


def _resolution_blocks(widths: np.ndarray) -> np.ndarray:
    """Find where the resolution width changes enough to need a new block.

    The width of the smoothing follows the resolution of the instrument,
    which grows smoothly with the energy. The energies are therefore
    grouped into blocks of nearly the same width, and each block is
    smoothed with a single width.

    The blocks are found by scanning forward for the first point whose
    width has moved away from the width at the start of the block. The
    scan of the block is done with an array operation rather than a loop
    over the points, because the fine grid has tens of thousands of
    points and the loop over them dominates the cost of the broadening.

    Parameters
    ----------
    widths : numpy.ndarray
        The relative resolution at each energy.

    Returns:
        The indices at which a block starts.
    """
    count = widths.size
    starts = [0]
    index = 0
    while index < count:
        reference = widths[index]
        tolerance = 0.15 * max(reference, 1.0e-9)
        moved = np.flatnonzero(np.abs(widths[index + 1 :] - reference) >= tolerance)
        if moved.size == 0:
            break
        index = index + 1 + int(moved[0])
        starts.append(index)
    return np.asarray(starts, dtype=int)


def _broaden_with_sigmas(
    cross_section: np.ndarray,
    sigma_relative: np.ndarray,
    log_step: float,
) -> np.ndarray:
    """Smooth a cross-section with a Gaussian whose width varies.

    The width is given at every point of the grid. It is smooth, so the
    energies are grouped into blocks of nearly the same width and each
    block is smoothed with a single width.

    Parameters
    ----------
    cross_section : numpy.ndarray
        The cross-section on the fine grid.
    sigma_relative : numpy.ndarray
        The relative Gaussian width at each point of the grid.
    log_step : float
        The step of the log energy axis of the grid.

    Returns:
        The broadened cross-section.
    """
    if np.all(sigma_relative <= 0.0):
        return cross_section
    widths = sigma_relative / log_step
    broadened = np.empty_like(cross_section)
    starts = _resolution_blocks(widths)
    ends = np.append(starts[1:], len(cross_section))
    size = len(cross_section)
    for start, end in zip(starts, ends):
        # Each block is smoothed together with its real neighbours, out
        # to the reach of the kernel, and only the block itself is kept.
        # Smoothing the block on its own would pad it with copies of its
        # edge values, which smears out any dip that sits on a boundary.
        reach = int(4.0 * widths[start] + 0.5) + 1
        low = max(start - reach, 0)
        high = min(end + reach, size)
        smoothed = _gaussian_smooth(cross_section[low:high], widths[start])
        broadened[start:end] = smoothed[start - low : end - low]
    return broadened


def _broaden_energy_dependent(
    cross_section: np.ndarray,
    energies: np.ndarray,
    factor: float,
    log_step: float,
    detector_sigma: float = 0.0,
    flight_path: float = DEFAULT_FLIGHT_PATH,
    time_bin: float = DEFAULT_TIME_BIN,
    rebin_width: float = DEFAULT_REBIN_WIDTH,
    moderator_pulse: float = DEFAULT_MODERATOR_PULSE,
) -> np.ndarray:
    """Broaden a cross-section with the energy-dependent resolution.

    The width of the smoothing follows the resolution of the instrument,
    so the sharp resonances at low energy are widened less than the broad
    ones at high energy. A single constant width cannot do that, and using
    one biases the fitted amount of material.

    Parameters
    ----------
    cross_section : numpy.ndarray
        The cross-section to broaden.
    energies : numpy.ndarray
        The energies of the cross-section, in eV.
    factor : float
        The factor by which the known resolution is multiplied.
    log_step : float
        The step of the log energy axis of the cross-section.
    detector_sigma : float
        The relative Gaussian width of the detector.
    flight_path : float
        The flight path of the instrument, in metres.
    time_bin : float
        The width of a time-of-flight bin, in seconds.
    rebin_width : float
        The width of the analysis grid, relative.
    moderator_pulse : float
        The width of the initial neutron pulse, in seconds.

    Returns:
        The broadened cross-section.
    """
    if factor <= 0 and detector_sigma <= 0:
        return cross_section
    sigma = _resolution_sigma(
        energies,
        detector_sigma=detector_sigma,
        factor=factor,
        flight_path=flight_path,
        time_bin=time_bin,
        rebin_width=rebin_width,
        moderator_pulse=moderator_pulse,
    )
    return _broaden_with_sigmas(cross_section, sigma, log_step)


def _atomic_mass(symbol: str) -> float:
    """Return the standard atomic weight of an element.

    Raises:
        ValueError: If the symbol is not a known element.
    """
    import periodictable

    try:
        return float(getattr(periodictable, symbol).mass)
    except AttributeError as exc:
        raise ValueError(f"'{symbol}' is not a known element symbol.") from exc


def _simplex_from_stick(u: np.ndarray) -> np.ndarray:
    """Map stick-breaking parameters onto a point of the simplex.

    The parameters are in the unit cube, and they are turned into weights
    that sum to one by taking a fraction of what is left at each step. The
    last weight is whatever remains. This keeps every weight positive
    without the constraint of a sum, which would make the fit ill
    conditioned.

    Parameters
    ----------
    u : numpy.ndarray
        The stick-breaking parameters, one fewer than the number of
        weights.

    Returns
    -------
    numpy.ndarray
        The weights, which sum to one.
    """
    u = np.asarray(u, dtype=float)
    weights = np.empty(u.size + 1, dtype=float)
    remainder = 1.0
    for index in range(u.size):
        weights[index] = remainder * u[index]
        remainder -= weights[index]
    weights[-1] = remainder
    return weights


def _stick_from_simplex(weights: np.ndarray) -> np.ndarray:
    """Turn weights on the simplex into stick-breaking parameters.

    This is the inverse of :func:`_simplex_from_stick`, and is used to
    build a starting point for the fit.

    Parameters
    ----------
    weights : numpy.ndarray
        The weights, which sum to one.

    Returns:
        The stick-breaking parameters.
    """
    weights = np.asarray(weights, dtype=float)
    parameters = np.empty(max(weights.size - 1, 0), dtype=float)
    remainder = 1.0
    for index in range(parameters.size):
        parameters[index] = weights[index] / remainder if remainder > 0 else 0.0
        remainder -= weights[index]
    return parameters


def _normalise_model(model: np.ndarray) -> np.ndarray:
    """Normalise a modelled transmission the same way as the data.

    The measured profile is a transmission, and the pipeline divides it by
    its median, so that the transmission is one where the sample does not
    absorb. The model has to be treated the same way, otherwise it cannot
    reach the data: an unnormalised model has its continuum below one, and
    the fit has to shrink the optical thickness to push it back up, which
    shrinks every component of the fit, including the resonances.

    Parameters
    ----------
    model : numpy.ndarray
        The modelled transmission at every bin.

    Returns:
        The modelled transmission, divided by its median.
    """
    reference = float(np.median(model))
    if reference <= 0.0:
        return model
    return model / reference


def _median_and_derivative(
    model: np.ndarray, derivative: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return the median of a model and its derivative.

    The derivative of the median is not the median of the derivative: the
    median of an even number of values is the mean of the two middle ones,
    and the derivative of that mean is the mean of the derivatives of
    those same two values. Taking the median of the derivative array
    instead would pick out a different pair, and the two disagree
    whenever the ordering of the derivative is not the same as the
    ordering of the model.

    Parameters
    ----------
    model : numpy.ndarray
        The values whose median is wanted.
    derivative : numpy.ndarray
        The derivative of those values with respect to each parameter,
        one row per value.

    Returns:
        The median, and its derivative with respect to each parameter.
    """
    count = model.size
    if count == 0:
        return 0.0, np.zeros(derivative.shape[1], dtype=float)
    order = np.argsort(model)
    if count % 2 == 1:
        index = order[count // 2]
        return float(model[index]), derivative[index]
    first = order[count // 2 - 1]
    second = order[count // 2]
    value = 0.5 * (float(model[first]) + float(model[second]))
    return value, 0.5 * (derivative[first] + derivative[second])


def _scaled_start(design: np.ndarray) -> np.ndarray:
    """A start that puts every element in the sample, at a sane scale.

    The templates are scaled to unit maximum, so a coefficient of one
    means one unit of optical thickness at the peak of that element's
    cross-section. Giving every element a coefficient of one therefore
    makes the total optical thickness the sum of all the columns, which
    for a large number of candidates is so large that the transmission
    underflows to zero. The gradient then vanishes and the optimiser
    stalls.

    The start is scaled so that the total optical thickness is of order
    one, which is the physical scale of a sample that is a few percent
    opaque.

    Parameters
    ----------
    design : numpy.ndarray
        The design matrix, one column per element.

    Returns:
        The starting coefficients.
    """
    n_columns = design.shape[1]
    if n_columns == 0:
        return np.zeros(0, dtype=float)
    # The largest optical thickness that the start produces, which is
    # what has to be brought down to order one.
    peak = float(np.max(design.sum(axis=1))) if design.size else 0.0
    if peak <= 0.0:
        return np.ones(n_columns, dtype=float)
    return np.full(n_columns, 1.0 / peak, dtype=float)


def _stick_jacobian(u: np.ndarray) -> np.ndarray:
    """The Jacobian of :func:`_simplex_from_stick` with respect to ``u``.

    The stick-breaking parameters are turned into weights by taking a
    fraction of what is left at each step, so the weight of element *i*
    depends on every parameter up to and including its own.

    Writing the remainder before step *i* as ``R_i``, the weights are
    ``w_i = R_i u_i`` and the last weight is ``R_n``. The derivative of
    ``w_i`` with respect to ``u_j`` is therefore

    * ``R_i`` when ``j == i``,
    * ``-u_i R_i / (1 - u_j)`` when ``j < i``,
    * zero when ``j > i``.

    Parameters
    ----------
    u : numpy.ndarray
        The stick-breaking parameters.

    Returns:
        An array of shape ``(len(u) + 1, len(u))``, whose entry ``[i, j]``
        is the derivative of weight *i* with respect to parameter *j*.
    """
    u = np.asarray(u, dtype=float)
    n_parameters = u.size
    jacobian = np.zeros((n_parameters + 1, n_parameters), dtype=float)
    if n_parameters == 0:
        return jacobian

    # The remainder before each step is the product of (1 - u) over all
    # the earlier parameters.
    remainders = np.ones(n_parameters + 1, dtype=float)
    for index in range(n_parameters):
        remainders[index + 1] = remainders[index] * (1.0 - u[index])

    # The factors (1 - u) are non-zero in practice, because a parameter
    # of one would leave nothing for the elements after it. The division
    # is guarded anyway, so that a degenerate start does not produce a
    # NaN.
    factors = np.where(np.abs(1.0 - u) > 1e-12, 1.0 - u, 1.0)

    for index in range(n_parameters):
        jacobian[index, index] = remainders[index]
        earlier = np.arange(index)
        jacobian[index, earlier] = -u[index] * remainders[index] / factors[earlier]
    # The last weight is the remainder itself, so it depends on every
    # parameter.
    jacobian[n_parameters, :] = -remainders[n_parameters] / factors
    return jacobian


def _mass_fractions(
    symbols: list[str], areal_densities: np.ndarray
) -> np.ndarray | None:
    """Return the mass fraction of each element.

    The mass fraction is the share of the sample by mass, which is the
    usual way a composition is quoted. It is worked out from the areal
    densities and the atomic masses.

    Returns:
        The mass fractions, or ``None`` when the symbols are not real
        elements and the atomic masses are therefore unknown.
    """
    try:
        masses = np.asarray([_atomic_mass(symbol) for symbol in symbols])
    except ValueError:
        return None
    weighted = masses * np.asarray(areal_densities, dtype=float)
    total = float(weighted.sum())
    if total <= 0:
        return None
    return weighted / total


def _atomic_fractions(areal_densities: np.ndarray) -> np.ndarray | None:
    """Return the number fraction of each entry.

    The number fraction is the share of the atoms, which is the usual way
    an isotopic composition is quoted.

    Returns:
        The number fractions, or ``None`` when there is nothing to
        normalise.
    """
    densities = np.asarray(areal_densities, dtype=float)
    total = float(densities.sum())
    if total <= 0:
        return None
    return densities / total


def _isotope_mass(symbol: str, mass: int) -> float:
    """Return the mass of one isotope, in grams per mole.

    Parameters
    ----------
    symbol : str
        The element symbol.
    mass : int
        The mass number of the isotope.

    Returns:
        The mass of the isotope.

    Raises:
        ValueError: If the symbol is not a known element.
    """
    import periodictable

    try:
        element = getattr(periodictable, symbol)
    except AttributeError as exc:
        raise ValueError(f"'{symbol}' is not a known element symbol.") from exc
    try:
        return float(element[mass].mass)
    except Exception as exc:
        raise ValueError(f"'{symbol}-{mass}' is not a known isotope.") from exc


@dataclass
class _TemplateEntry:
    """One column of the fit: a template and what it is.

    Attributes:
        name: The name of the entry, e.g. ``'Ag'`` or ``'Ag-107'``.
        symbol: The element symbol.
        mass: The mass number, when the entry is an isotope.
        cross_section: The cross-section in barns.
        atomic_mass: The mass of the entry in grams per mole, which is
            the mass of the isotope for an isotope and the standard atomic
            weight for an element.
        is_isotope: Whether the entry is an isotope.
        resonance_energies: The resonance energies in eV of the entry.
            These mark where the dips of the entry appear, and an entry
            with none of them in the measured range is not constrained
            by the spectrum.
    """

    name: str
    symbol: str
    mass: int | None
    cross_section: np.ndarray
    atomic_mass: float | None
    is_isotope: bool
    resonance_energies: np.ndarray = field(default_factory=lambda: np.zeros(0))


def _resolve_templates(
    symbols: list[str] | tuple[str, ...], templates: TemplateSet
) -> list[_TemplateEntry]:
    """Find the template of each of the requested entries.

    An entry is either an element, e.g. ``'Ag'``, or an isotope, e.g.
    ``'Ag-107'``. The element templates are used for the elements, and
    the isotope templates for the isotopes.

    Parameters
    ----------
    symbols : list of str
        The entries to resolve.
    templates : TemplateSet
        The templates to resolve them against.

    Returns:
        One entry for each of the requested names.

    Raises:
        ValueError: If one of the names is not in the template set.
    """
    entries: list[_TemplateEntry] = []
    for name in symbols:
        if name in templates.isotope_templates:
            template = templates.isotope_templates[name]
            entries.append(
                _TemplateEntry(
                    name=name,
                    symbol=template.symbol,
                    mass=template.mass,
                    cross_section=np.asarray(template.cross_section, dtype=float),
                    atomic_mass=_isotope_mass(template.symbol, template.mass),
                    is_isotope=True,
                    resonance_energies=np.asarray(
                        template.resonance_energies, dtype=float
                    ),
                )
            )
        elif name in templates:
            template = templates[name]
            try:
                atomic_mass = _atomic_mass(name)
            except ValueError:
                atomic_mass = None
            entries.append(
                _TemplateEntry(
                    name=name,
                    symbol=name,
                    mass=None,
                    cross_section=np.asarray(template.cross_section, dtype=float),
                    atomic_mass=atomic_mass,
                    is_isotope=False,
                    resonance_energies=np.asarray(
                        template.resonance_energies, dtype=float
                    ),
                )
            )
        else:
            raise ValueError(f"The templates do not contain '{name}'.")
    return entries


def _feature_depth(
    cross_section: np.ndarray,
    fine_energies: np.ndarray,
    log_step: float,
    measurement_energies: np.ndarray,
) -> float:
    """How much the cross-section varies over the measured energy range.

    The measure is the depth of the feature, which is the range of the
    broadened cross-section over the measurement grid divided by its
    mean. A value near zero means the cross-section is a smooth
    continuum, and a smooth continuum cannot be told apart from a change
    in the overall amount of material.

    The cross-section is broadened with the resolution of the instrument
    before it is measured, because a narrow resonance that the detector
    cannot resolve does not constrain anything either.

    Parameters
    ----------
    cross_section: The cross-section in barns, on the fine grid.
    fine_energies: The energies in eV of the fine grid.
    log_step: The step of the fine grid in log energy.
    measurement_energies: The energies in eV of the measured bins.

    Returns:
        The depth of the feature, which is zero for a flat cross-section.
    """
    broadened = _broaden_energy_dependent(cross_section, fine_energies, 1.0, log_step)
    sampled = np.interp(measurement_energies, fine_energies, broadened)
    mean = float(sampled.mean())
    if mean <= 0.0:
        return 0.0
    return (float(sampled.max()) - float(sampled.min())) / mean


def _correlate(a: np.ndarray, b: np.ndarray) -> float:
    """Return the Pearson correlation of two arrays."""
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.sqrt((a @ a) * (b @ b))
    if denominator <= 0:
        return 0.0
    return float((a @ b) / denominator)


def _split_continuum(
    cross_section: np.ndarray, log_step: float, width: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split a cross-section into its resonance and continuum parts.

    A total cross-section is the sum of a smooth continuum, which falls
    roughly as one over the velocity, and a set of narrow resonances. The
    two are separated by smoothing the cross-section with a Gaussian that
    is much wider than any resonance but much narrower than the energy
    range: what survives the smoothing is the continuum, and what is
    removed is the resonance part.

    The separation matters because the wings of a resonance look exactly
    like a continuum. When the two are fitted together, the amplitude of
    the resonance and the amplitude of the continuum trade off against
    each other, and the fitted abundance of the element that owns the
    resonance becomes unreliable.

    Parameters
    ----------
    cross_section : numpy.ndarray
        The cross-section to split.
    log_step : float
        The step of the log energy axis of the cross-section.
    width : float
        The width of the smoothing, in log energy.

    Returns:
        The resonance part and the continuum part.
    """
    if width <= 0:
        return cross_section, np.zeros_like(cross_section)
    smoothed = _gaussian_smooth(cross_section, width / log_step)
    return cross_section - smoothed, smoothed


def _template_digest(source: list[np.ndarray]) -> str:
    """Return a digest of the templates that are being broadened.

    The digest identifies the set of templates, so that the cache of the
    broadened templates is not confused between two different sets of
    candidates, or between the scaled and the unscaled cross-sections.

    Parameters
    ----------
    source : list of numpy.ndarray
        The cross-sections that are being broadened.

    Returns:
        The digest, as a hexadecimal string.
    """
    digest = hashlib.sha256()
    for cross_section in source:
        digest.update(np.asarray(cross_section, dtype=float).tobytes())
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def _broadened_matrix(
    source: list[np.ndarray],
    fine_energies: np.ndarray,
    measurement_energies: np.ndarray,
    fine_log_step: float,
    sigma_relative: np.ndarray,
    fine: bool,
    key: BroadeningKey | None,
    cache_dir: str | Path | None,
    doppler_masses: list[float] | None = None,
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE,
) -> np.ndarray:
    """Broaden the templates and sample them onto the measurement grid.

    The result is read from the cache when it is there, and written to
    it otherwise.

    Parameters
    ----------
    source : list of numpy.ndarray
        The cross-sections to broaden, which are the templates
        themselves or their raw, unscaled versions.
    fine_energies : numpy.ndarray
        The energies of the fine grid, in eV.
    measurement_energies : numpy.ndarray
        The energies of the measurement grid, in eV.
    fine_log_step : float
        The step of the log energy axis of the fine grid.
    sigma_relative : numpy.ndarray
        The relative Gaussian width at each point of the fine grid.
    fine : bool
        Whether the templates are on a finer grid than the measurement.
    key : BroadeningKey, optional
        The key of the cache entry. When it is ``None`` the result is
        not cached.
    cache_dir : str or pathlib.Path, optional
        Where the cache is written.
    doppler_masses : list of float, optional
        The mass number of the target nucleus of each template, for the
        Doppler broadening. When it is ``None`` no Doppler broadening is
        applied.
    temperature : float
        The temperature of the sample in kelvin, for the Doppler
        broadening.

    Returns:
        The broadened templates, one column per template.
    """
    path = None
    if key is not None:
        path = cache_path_for(key.digest(_template_digest(source)), cache_dir)
        cached = load_cached_matrix(path)
        if cached is not None and cached.shape == (
            len(measurement_energies),
            len(source),
        ):
            return cached

    columns = []
    for index, cross_section in enumerate(source):
        sigma = sigma_relative
        if doppler_masses is not None:
            # The Doppler broadening depends on the mass of the target
            # nucleus, so it is different for every element and has to
            # be added to the width of that element alone.
            mass = doppler_masses[index]
            if mass and mass > 0.0:
                doppler = _doppler_resolution(fine_energies, mass, temperature)
                sigma = np.sqrt(sigma**2 + doppler**2)
        columns.append(_broaden_with_sigmas(cross_section, sigma, fine_log_step))
    broadened = np.column_stack(columns)
    if fine:
        # Sample the broadened templates onto the measurement grid.
        sampled = np.column_stack(
            [
                np.interp(measurement_energies, fine_energies, column)
                for column in broadened.T
            ]
        )
    else:
        sampled = broadened

    if path is not None:
        store_cached_matrix(path, sampled)
    return sampled


def fit_region(
    profile: np.ndarray,
    symbols: list[str] | tuple[str, ...],
    *,
    energies: np.ndarray | None = None,
    templates: TemplateSet | None = None,
    broadenings: Sequence[float] = (),
    floor: float | None = None,
    refinement: int = DEFAULT_REFINEMENT,
    separate_continuum: bool = False,
    continuum_width: float = DEFAULT_CONTINUUM_WIDTH,
    fixed_composition: dict[str, float] | None = None,
    unsaturated_only: bool = False,
    fixed_amount: SampleMetadata | None = None,
    resolution_factors: Sequence[float] = DEFAULT_RESOLUTION_FACTORS,
    detector_widths: Sequence[float] = (DEFAULT_DETECTOR_WIDTH,),
    flight_path: float = DEFAULT_FLIGHT_PATH,
    time_bin: float = DEFAULT_TIME_BIN,
    rebin_width: float = DEFAULT_REBIN_WIDTH,
    moderator_pulse: float = DEFAULT_MODERATOR_PULSE,
    doppler: bool = True,
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE,
    normalise: bool = True,
    amplitude_bounds: tuple[float, float] | None = None,
    drop_unconstrained: bool = True,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> ENDFfitResult:
    """Fit a measured profile against the ENDF cross-sections of elements.

    Parameters
    ----------
    profile : numpy.ndarray
        The measured profile, one value per bin.
    symbols : list of str
        The elements to fit the region against.
    energies : numpy.ndarray, optional
        The energies in eV of the profile bins. Only needed when the
        templates are not given.
    templates : TemplateSet, optional
        Pre-built templates. They are built from the database when not
        given, which is slow but cached.
    broadenings : sequence of float
        The constant relative widths to try, in addition to the
        resolution of the instrument. Empty by default, because the
        resolution has been measured from the gold standard and does
        not need to be guessed. Give it the values of
        ``DEFAULT_BROADENINGS`` to search over them as well.
    floor : float, optional
        The transmission floor of the measurement, which is the level at
        which the deepest dip saturates. When it is not given it is
        estimated from the profile. Set it to zero to fit the dip depth
        without a floor.
    refinement : int
        How many times finer than the measurement grid the cross-sections
        are evaluated on, when the templates have to be built. A finer grid
        is needed to resolve the narrow resonances of copper and niobium.
    separate_continuum : bool
        Whether to fit the narrow resonances and the smooth continuum of
        each element with separate coefficients. The wings of a resonance
        look exactly like a continuum, so when the two are fitted together
        the amplitude of the resonance trades off against the continuum,
        and the fitted abundance of the element that owns the resonance
        becomes unreliable. When this is set, the result also reports the
        areal density that comes from the resonances, which is the part of
        the abundance that is specific to the element.
    continuum_width : float
        The width, in log energy, of the smoothing that separates the
        resonances from the continuum.
    fixed_composition : dict, optional
        A known composition of the sample, as the mass fraction of each
        element. When this is given, the fit is constrained to that
        composition and only the overall amount of material is fitted. This
        is the reliable way to get an areal density out of a saturated
        dip, because the shape of the dip is then fixed and only its
        amplitude is fitted.
    unsaturated_only : bool
        Whether to leave the saturated bins out of the fit. The bottom of
        a saturated dip is pinned at the floor, so it carries no
        information about the amount of material, and including it biases
        the fit towards more material than there really is. The wings of
        the dip, where the transmission is still well above the floor, do
        carry the amplitude information.
    fixed_amount: SampleMetadata, optional
        Metadata that pins the amount of material in the sample, from its
        thickness and its composition. When this is given, the fit finds
        the *relative* abundance of the elements, with the total amount of
        material held fixed by the metadata. This answers the question
        "the thickness and the elements are known, but what are the
        ratios?".

        This is more robust than a free fit when the dip is saturated,
        because the depth of the dip is then fixed by the metadata rather
        than fitted, so the proportions are determined by the *shape* of
        the dip rather than by its depth.

        The amount of material is turned into an optical thickness through
        the density of the sample and the mean molar mass of its
        composition. The composition in the metadata is used for that, so
        it fixes the scale; the elements being fitted do not have to be
        the ones in the metadata.
    resolution_factors: sequence of float
        The factors by which the known resolution of the instrument is
        multiplied, and which are tried alongside the constant
        broadenings. The known resolution is the width of the
        time-of-flight binning and the width of the analysis grid. The
        time-of-flight binning gives a resolution that grows as the
        square root of the energy, and a constant broadening cannot
        reproduce that.
    detector_widths: sequence of float
        The relative Gaussian widths of the detector that are tried with
        the known resolution. The detector's own resolution is not known
        from the geometry of the instrument, so it is fitted, and it is
        added in quadrature to the known resolution.
    flight_path: float
        The flight path of the instrument, in metres. This is the
        distance from the moderator to the detector bank, and it is what
        the resolution of the time-of-flight binning is worked out from.
    time_bin: float
        The width of a time-of-flight bin, in seconds.
    rebin_width: float
        The width of the analysis grid, relative. The data are binned
        onto a grid of this width, which broadens every feature in them.
    normalise: bool
        Whether to fit an overall amplitude in front of the modelled
        transmission, so that the model and the data are on the same
        scale.

        The measured profile is a transmission that has been divided by
        its median, so that it is one where the sample does not absorb.
        An unnormalised model has its continuum below one, and the fit
        has to shrink the optical thickness to bring it back up, which
        shrinks every fitted abundance, including the resonances. The
        amplitude absorbs that difference: it is the factor by which the
        measured transmission is brighter or dimmer than the model
        predicts, which is what an imperfect empty-beam measurement
        leaves behind.

        Set this to ``False`` to fit a profile that has not been
        normalised, in which case neither the profile nor the model is
        normalised, and no amplitude is fitted.
    amplitude_bounds: tuple of float, optional
        The range that the amplitude is allowed to take, as
        ``(low, high)``.

        The amplitude is not independent of the optical thickness. Adding
        a constant to the optical thickness while multiplying the
        amplitude by the exponential of that constant leaves the model
        exactly unchanged, so the fit can slide along that direction
        freely. For an element whose cross-section is nearly constant
        over the measured range, and which therefore has no resonance
        that pins it down, this lets the element be given an arbitrarily
        large areal density while the amplitude absorbs the difference.

        Bounding the amplitude stops the slide. The bound has to be wide
        enough to allow for a genuinely imperfect empty-beam
        measurement, and narrow enough to stop the runaway.
        ``(0.95, 1.05)`` allows a five per cent mismatch, which is
        generous for a measurement that has been divided by an
        empty-beam run taken immediately before the sample run.
    drop_unconstrained: bool
        Whether to leave out the elements that the spectrum does not
        constrain, which are the ones with no resonance in the measured
        energy range.

        Such an element has a smooth cross-section over the range, and a
        smooth cross-section cannot be told apart from a change in the
        overall amount of material. The fit can therefore give it an
        arbitrarily large abundance and let the amplitude absorb the
        difference, which is what it does: in the Havar sample the
        unconstrained elements take up an areal density of 0.67 atoms
        per barn, thirty times the total amount of material in the
        sample.

        The elements that are left out are reported in the ``excluded``
        field of the result. Set this to ``False`` to fit them anyway,
        which is only useful when the composition is known from some
        other source.
    use_cache: bool
        Whether to keep the broadened templates on disk and reuse them.
        Broadening the templates is one of the expensive parts of a fit,
        and the result depends only on the templates, the measurement
        grid, the refinement and the broadening option, so it can be
        kept. The cached artefact is the sampled design matrix, which is
        one value per measurement bin per template, rather than the fine
        grid, which is sixty times larger.
    cache_dir: str or pathlib.Path, optional
        Where the broadened templates are cached. Defaults to a
        ``.cache/broadened`` directory next to the package.

    Returns:
        The result of the fit.

    Raises:
        ValueError: If no elements were given, or if the profile and the
            templates do not have the same number of bins.
    """
    profile = np.asarray(profile, dtype=float)
    if not symbols:
        raise ValueError("At least one element is needed for the fit.")
    if fixed_composition is not None and fixed_amount is not None:
        raise ValueError(
            "A fixed composition and a fixed amount cannot both be given: "
            "the first fixes the proportions and the second frees them."
        )

    if templates is None:
        if energies is None:
            raise ValueError("Either the energies or a set of templates must be given.")
        # The entries may be isotopes, in which case the isotope templates
        # are built instead of the element templates.
        if any("-" in str(symbol) for symbol in symbols):
            templates = build_fine_isotope_templates(
                list(symbols), energies, refinement=refinement
            )
        else:
            templates = build_fine_templates(
                list(symbols), energies, refinement=refinement
            )

    entries = _resolve_templates(symbols, templates)

    n_bins = len(profile)
    # The templates may be on a finer grid than the measurement, in which
    # case they are sampled back onto the measurement grid after the
    # broadening. The number of bins to compare against is then the number
    # of measurement energies.
    if templates.measurement_energies is not None:
        expected = len(templates.measurement_energies)
    else:
        expected = len(templates.energies)
    for entry in entries:
        if len(entry.cross_section) != len(templates.energies):
            raise ValueError(
                f"The template for '{entry.name}' has "
                f"{len(entry.cross_section)} bins but the grid "
                f"has {len(templates.energies)}."
            )
    if expected != n_bins:
        raise ValueError(
            f"The profile has {n_bins} bins but the templates have {expected}."
        )

    measured = _transmission(profile, normalise=normalise)

    # A deep dip does not reach zero transmission: it flattens out at the
    # background level of the measurement. The model therefore has a floor
    # term, so that the saturated part of the dip does not distort the
    # fitted abundances. Without it, the fit compensates for the clipped
    # dip by putting more material in the sample than there really is.
    if floor is None:
        floor = _estimate_floor(profile, normalise=normalise)
    floor = float(max(0.0, floor))

    # The bottom of a saturated dip is pinned at the floor, so it carries
    # no information about the amount of material. When the dip is
    # saturated, those bins are left out of the fit, and only the wings,
    # where the transmission is still well above the floor, are used.
    if unsaturated_only and floor > 0:
        usable = measured > _UNSATURATED_THRESHOLD * floor
        if usable.sum() < 10:
            usable = np.ones_like(measured, dtype=bool)
    else:
        usable = np.ones_like(measured, dtype=bool)

    # The templates may be on a finer grid than the measurement, in which
    # case the broadening is applied on that fine grid and the result is
    # sampled back onto the measurement grid. This matters: the measurement
    # grid has a step of about 0.5 %, which is 1.15 eV at 230 eV, and that
    # badly undersamples the narrow resonances of copper and niobium.
    fine = templates.measurement_energies is not None
    fine_energies = templates.energies
    fine_log_step = float(np.log(fine_energies[1]) - np.log(fine_energies[0]))
    if fine:
        measurement_energies = np.asarray(templates.measurement_energies, dtype=float)
    else:
        measurement_energies = fine_energies

    # The templates are scaled to unit maximum, so that the coefficients of
    # the fit are of a comparable size and the fit is well conditioned. The
    # scale factors are kept, so that the coefficients can be turned back
    # into areal densities.
    #
    # An element whose cross-section is zero over the whole energy range
    # carries no information: its coefficient is unconstrained, so the fit
    # can put any amount of it there. Such elements are dropped from the
    # fit and reported separately.
    #
    # An element whose cross-section is nearly flat over the whole energy
    # range carries almost no information either. A constant added to the
    # optical thickness is indistinguishable from a change in the overall
    # amplitude, so the fit can give such an element an arbitrarily large
    # abundance and let the amplitude absorb the difference. In the Havar
    # sample the fit does exactly that, giving iron an areal density of
    # 0.69 atoms per barn, thirty times the total amount of material in
    # the sample.
    #
    # The measure of how flat an element is the depth of its feature,
    # which is the range of its broadened cross-section over the
    # measurement grid divided by its mean. The elements that run away
    # are the flat ones: lead is 0.001, iron 0.036, titanium 0.068,
    # chromium 0.144 and nickel 0.192, while the elements the spectrum
    # really constrains are vanadium 1.20, copper 2.36, zinc 17.2 and
    # cobalt 70.7. The threshold is well clear of the gap.
    cross_sections = []
    raw_cross_sections = []
    scales = []
    fitted_symbols = []
    fitted_entries: list[_TemplateEntry] = []
    unconstrained: list[str] = []
    # The mass number of the target nucleus of each fitted entry, for
    # the Doppler broadening. It is the mass number of the isotope for
    # an isotope, and the standard atomic weight for an element.
    doppler_masses: list[float] = []
    # When the composition or the amount of material is known from the
    # metadata, the elements are constrained by that rather than by the
    # spectrum, so the flat ones are kept.
    constrained = fixed_composition is not None or fixed_amount is not None
    for entry in entries:
        sigma = entry.cross_section
        scale = float(np.max(sigma)) if sigma.size else 0.0
        if scale <= 0.0:
            unconstrained.append(entry.name)
            continue
        if drop_unconstrained and not constrained:
            depth = _feature_depth(
                sigma, fine_energies, fine_log_step, measurement_energies
            )
            if depth < _MIN_FEATURE_DEPTH:
                # The element is a smooth continuum over the measured
                # range, so the spectrum does not constrain it. It is
                # left out of the fit and reported separately.
                #
                # This only applies to the free fit. When the
                # composition or the amount of material is known from
                # the metadata, the element is constrained by that
                # rather than by the spectrum, so it stays in.
                unconstrained.append(entry.name)
                continue
        fitted_symbols.append(entry.name)
        fitted_entries.append(entry)
        scales.append(scale)
        raw_cross_sections.append(sigma)
        cross_sections.append(sigma / scale)
        doppler_masses.append(
            float(entry.mass) if entry.mass else (entry.atomic_mass or 0.0)
        )

    if not fitted_symbols:
        raise ValueError(
            "None of the elements has a cross-section over the energy "
            "range, so there is nothing to fit."
        )

    energies = templates.energies
    measurement_log_step = float(
        np.log(measurement_energies[1]) - np.log(measurement_energies[0])
    )

    best = None
    fixed_shape_max = 1.0
    # The total amount of material, when it is fixed by the metadata. It
    # is set inside the loop below, and it is bound as a default argument
    # of the residual function so that the function does not depend on
    # the loop variable.
    total_areal_density: float | None = None
    # The broadening is tried in two ways: as a constant width in log
    # energy, and as the energy-dependent resolution of the instrument.
    # The second is the physically correct one, because the time of
    # flight binning gives a resolution that grows as the square root of
    # the energy.
    # Each option is one resolution model that is tried. The first kind
    # is a constant width, and the second kind adds the known
    # energy-dependent resolution of the instrument to a fitted width for
    # the detector.
    broadening_options: list[tuple[float, float, float]] = [
        (width, 0.0, 0.0) for width in broadenings
    ]
    for factor in resolution_factors:
        if factor > 0:
            for detector_width in detector_widths:
                broadening_options.append((0.0, detector_width, factor))

    for relative_width, detector_width, resolution_factor in broadening_options:
        if (
            separate_continuum
            or fixed_composition is not None
            or fixed_amount is not None
        ):
            # The split is made on the measurement grid, after the
            # broadening, so the smoothing width is in the units of the
            # grid that the fit is done on. The cross-sections are kept in
            # barns, so that the scale factors below are in barns too and
            # the coefficients can be turned into areal densities.
            #
            # The fixed composition needs the cross-sections in barns as
            # well, because the weighting of the elements depends on the
            # relative size of their cross-sections. The fixed amount
            # needs them in barns too, because the optical thickness is
            # the known amount of material times the weighted sum of the
            # cross-sections.
            source = raw_cross_sections
        else:
            source = cross_sections
        if resolution_factor > 0:
            # The known resolution of the instrument, together with the
            # fitted width of the detector.
            sigma_relative = _resolution_sigma(
                fine_energies,
                detector_sigma=detector_width,
                factor=resolution_factor,
                flight_path=flight_path,
                time_bin=time_bin,
                rebin_width=rebin_width,
                moderator_pulse=moderator_pulse,
            )
        else:
            # A constant width, together with the width of the analysis
            # grid, which is always there because the data are binned
            # onto it.
            sigma_relative = np.full(
                fine_energies.size,
                np.sqrt(relative_width**2 + _rebin_resolution(rebin_width) ** 2),
            )
        key = None
        if use_cache:
            key = BroadeningKey(
                measurement_energies=measurement_energies,
                refinement=refinement,
                relative_width=relative_width,
                detector_sigma=detector_width,
                resolution_factor=resolution_factor,
                flight_path=flight_path,
                time_bin=time_bin,
                rebin_width=rebin_width,
                moderator_pulse=moderator_pulse,
                temperature=temperature if doppler else 0.0,
                doppler=doppler,
            )
        sampled = _broadened_matrix(
            source=source,
            fine_energies=fine_energies,
            measurement_energies=measurement_energies,
            fine_log_step=fine_log_step,
            sigma_relative=sigma_relative,
            fine=fine,
            key=key,
            cache_dir=cache_dir,
            doppler_masses=doppler_masses if doppler else None,
            temperature=temperature,
        )

        if fixed_composition is not None:
            # The composition of the sample is known, so the shape of the
            # optical thickness is fixed and only the overall amount of
            # material is fitted. This is the reliable way to get an
            # areal density out of a saturated dip, because the depth of
            # the dip carries no information but the wings still do.
            #
            # The number fraction of each element is proportional to its
            # mass fraction divided by its atomic mass.
            numbers = []
            for entry in fitted_entries:
                mass_fraction = fixed_composition.get(entry.name, 0.0)
                if mass_fraction <= 0:
                    continue
                if entry.atomic_mass is None:
                    raise ValueError(
                        f"The mass of '{entry.name}' is not known, so the "
                        "composition cannot be used."
                    )
                numbers.append(mass_fraction / entry.atomic_mass)
            if not numbers:
                raise ValueError(
                    "The fixed composition does not contain any of the "
                    "elements that are being fitted."
                )
            number_fractions = np.asarray(numbers, dtype=float)
            number_fractions = number_fractions / number_fractions.sum()
            # The optical thickness is the overall amount of material times
            # the weighted sum of the cross-sections. Only the elements
            # that are in the fixed composition contribute.
            contributing = [
                index
                for index, entry in enumerate(fitted_entries)
                if fixed_composition.get(entry.name, 0.0) > 0
            ]
            # The cross-sections are in barns, so the shape is the optical
            # thickness per unit areal density.
            shape = sampled[:, contributing] @ number_fractions
            fixed_shape_max = float(shape.max())
            design = (shape / fixed_shape_max).reshape(-1, 1)
            fixed_weights = np.zeros(len(fitted_symbols))
            for position, index in enumerate(contributing):
                fixed_weights[index] = number_fractions[position]
            split_scales = None
        elif fixed_amount is not None:
            # The amount of material is known from the metadata, so the
            # fit only has to decide the proportions. The optical
            # thickness is the known amount of material times the
            # weighted sum of the cross-sections, where the weights are
            # the number fractions that are being fitted.
            #
            # The number fractions are fitted on the simplex, so that they
            # always sum to one and are all positive. The cross-sections
            # are used in barns, so that the optical thickness comes out
            # in the right units.
            total_areal_density = fixed_amount.total_areal_density
            if total_areal_density is None:
                raise ValueError(
                    f"The metadata for '{fixed_amount.name}' does not give "
                    "enough information to work out the amount of material. "
                    "The thickness and the composition are needed."
                )
            design = sampled
            split_scales = None
        elif separate_continuum:
            # Each element contributes two columns: the narrow resonances
            # and the smooth continuum. They are fitted with separate
            # coefficients, so that the amplitude of a resonance is not
            # traded off against the continuum.
            columns = []
            split_scales = []
            for column in sampled.T:
                resonance, continuum = _split_continuum(
                    column, measurement_log_step, continuum_width
                )
                # The two parts are scaled to unit maximum, so that the
                # coefficients of the fit are of a comparable size and the
                # fit is well conditioned. The scale factors are kept, so
                # that the coefficients can be turned back into areal
                # densities.
                resonance_scale = float(resonance.max())
                continuum_scale = float(continuum.max())
                columns.append(
                    resonance / resonance_scale if resonance_scale > 0 else resonance
                )
                columns.append(
                    continuum / continuum_scale if continuum_scale > 0 else continuum
                )
                split_scales.append((resonance_scale, continuum_scale))
            design = np.column_stack(columns)
        else:
            design = sampled
            split_scales = None

        def _model(
            coefficients: np.ndarray,
            amplitude: float,
            design: np.ndarray = design,
            total_areal_density: float | None = total_areal_density,
        ) -> np.ndarray:
            """The modelled transmission at every bin.

            The measured profile is a transmission that has been divided
            by its median, so that it is one where the sample does not
            absorb. An unnormalised model has its continuum below one,
            and the fit has to shrink the optical thickness to bring the
            continuum of the model up to the continuum of the data,
            which shrinks every fitted abundance, including the
            resonances. The amplitude absorbs that difference instead.
            """
            if total_areal_density is not None:
                # The coefficients are the stick-breaking parameters of
                # the number fractions, and the amount of material is
                # fixed by the metadata.
                fractions = _simplex_from_stick(coefficients)
                optical_thickness = total_areal_density * (design @ fractions)
            else:
                optical_thickness = design @ coefficients
            return floor + (1.0 - floor) * amplitude * np.exp(-optical_thickness)

        def residual(
            parameters: np.ndarray,
            design: np.ndarray = design,
            total_areal_density: float | None = total_areal_density,
        ) -> np.ndarray:
            """The residual of the fit.

            The first parameter is the amplitude, when it is being fitted,
            and the rest are the coefficients of the elements.
            """
            if normalise:
                amplitude = float(parameters[0])
                coefficients = parameters[1:]
            else:
                amplitude = 1.0
                coefficients = parameters
            return (
                _model(coefficients, amplitude, design, total_areal_density)[usable]
                - measured[usable]
            )

        def jacobian(
            parameters: np.ndarray,
            design: np.ndarray = design,
            total_areal_density: float | None = total_areal_density,
        ) -> np.ndarray:
            """The analytic Jacobian of the residual.

            The model is ``floor + (1 - floor) * a * exp(-A c)``, so the
            derivative with respect to the coefficient of column *j* is
            ``-(1 - floor) * a * exp(-A c) * A[:, j]``, and the
            derivative with respect to the amplitude is
            ``(1 - floor) * exp(-A c)``. Supplying this to the optimiser
            saves one model evaluation per parameter per iteration,
            which is what makes a fit with hundreds of candidates
            practical.

            When the amount of material is fixed, the coefficients are
            stick-breaking parameters, so the chain rule through
            :func:`_simplex_from_stick` is applied as well.
            """
            if normalise:
                amplitude = float(parameters[0])
                coefficients = parameters[1:]
            else:
                amplitude = 1.0
                coefficients = parameters
            if total_areal_density is not None:
                fractions = _simplex_from_stick(coefficients)
                optical_thickness = total_areal_density * (design @ fractions)
                # d(optical thickness)/d(coefficient) is the design matrix
                # scaled by the amount of material and by the Jacobian of
                # the stick-breaking parameters.
                scaled = total_areal_density * (design @ _stick_jacobian(coefficients))
            else:
                optical_thickness = design @ coefficients
                scaled = design
            decay = np.exp(-optical_thickness)
            # The derivative of the model with respect to each column.
            derivative = (-(1.0 - floor) * amplitude * decay)[:, None] * scaled
            if normalise:
                # The derivative with respect to the amplitude is the
                # model without the amplitude in front of it.
                amplitude_derivative = ((1.0 - floor) * decay)[:, None]
                derivative = np.column_stack([amplitude_derivative, derivative])
            return derivative[usable]

        # The fit is started from several points, because the exponential
        # model has local minima and a single start can settle in the wrong
        # one. The starts are the all-zero vector, the all-ones vector, and
        # one that puts all the weight on a single element in turn.
        #
        # The single-element starts cost one full fit each, so they are
        # only used when there are few enough elements for that to be
        # cheap. With many candidates the generic starts are used on their
        # own, which is enough because the candidates are then well
        # separated from each other.
        #
        # When the amplitude is fitted, it is the first parameter of the
        # start vector.
        n_columns = design.shape[1]

        def _with_amplitude(coefficients: np.ndarray, value: float = 1.0) -> np.ndarray:
            """Prepend the amplitude to a vector of coefficients."""
            if normalise:
                return np.concatenate(([value], coefficients))
            return coefficients

        if fixed_amount is not None:
            # The coefficients are stick-breaking parameters, so they are
            # in the unit cube. The equal split is the obvious start, and
            # the ones that put all the weight on a single element are
            # tried as well, because the fit can settle in a local
            # minimum otherwise.
            n_elements = len(fitted_symbols)
            starts = [
                _with_amplitude(np.full(n_elements - 1, 1.0 / (n_elements - 1))),
                _with_amplitude(np.zeros(n_elements - 1)),
                _with_amplitude(np.ones(n_elements - 1)),
            ]
            if n_elements - 1 <= _MAX_STARTS:
                for index in range(n_elements - 1):
                    single = np.zeros(n_elements - 1)
                    single[index] = 1.0
                    starts.append(_with_amplitude(single))
        elif fixed_composition is not None:
            # The single coefficient is the optical thickness at the peak of
            # the weighted cross-section, which is of the order of the
            # amount of material. The starts are spread over the range
            # that is physically sensible.
            starts = [
                _with_amplitude(np.array([value]))
                for value in (0.1, 1.0, 10.0, 100.0, 1000.0)
            ]
        else:
            # The all-ones start puts every element in the sample, but the
            # templates are scaled to unit maximum, so the optical
            # thickness of that start is the sum of all the columns. With
            # many candidates that is a huge number, the transmission
            # underflows to zero, the gradient vanishes, and the optimiser
            # stalls. The start is therefore scaled so that the total
            # optical thickness is of order one, which is the physical
            # scale of a sample that is a few percent opaque.
            starts = [
                _with_amplitude(np.zeros(n_columns)),
                _with_amplitude(_scaled_start(design)),
            ]
            if len(fitted_symbols) <= _MAX_STARTS:
                for index in range(len(fitted_symbols)):
                    single = np.zeros(n_columns)
                    if separate_continuum:
                        single[2 * index] = 1.0
                    else:
                        single[index] = 1.0
                    starts.append(_with_amplitude(single))

        if separate_continuum:
            # The split fit has many more parameters than the plain one,
            # and it has a shallow minimum that the optimiser can miss.
            # It is seeded from the plain fit, which is done here on the
            # same broadened templates. The areal densities of the plain
            # fit are then split between the two parts in proportion to
            # the size of each part.
            # The plain fit is done on the same broadened templates, scaled
            # to unit maximum, so that its coefficients can be turned into
            # areal densities and used to seed the split fit.
            plain_maxima = sampled.max(axis=0)
            plain_design = sampled / np.where(plain_maxima > 0, plain_maxima, 1.0)

            def plain_residual(
                coefficients: np.ndarray, plain_design: np.ndarray = plain_design
            ) -> np.ndarray:
                optical_thickness = plain_design @ coefficients
                return floor + (1.0 - floor) * np.exp(-optical_thickness) - measured

            def plain_jacobian(
                coefficients: np.ndarray, plain_design: np.ndarray = plain_design
            ) -> np.ndarray:
                decay = np.exp(-(plain_design @ coefficients))
                return (-(1.0 - floor) * decay)[:, None] * plain_design

            plain_best = None
            for plain_start in (
                np.zeros(len(fitted_symbols)),
                np.ones(len(fitted_symbols)),
            ):
                solution = least_squares(
                    plain_residual,
                    plain_start,
                    jac=plain_jacobian,
                    bounds=(0.0, np.inf),
                    method="trf",
                    xtol=1e-14,
                    ftol=1e-14,
                    max_nfev=5000,
                )
                rms = float(np.sqrt(np.mean(solution.fun**2)))
                if plain_best is None or rms < plain_best[0]:
                    plain_best = (rms, solution.x)
            assert plain_best is not None
            plain_areal_densities = plain_best[1] / np.where(
                plain_maxima > 0, plain_maxima, 1.0
            )

            seed = np.zeros(n_columns)
            for index in range(len(fitted_symbols)):
                resonance_scale, continuum_scale = split_scales[index]
                seed[2 * index] = plain_areal_densities[index] * resonance_scale
                seed[2 * index + 1] = plain_areal_densities[index] * continuum_scale
            starts.append(_with_amplitude(seed))

        for start in starts:
            if fixed_amount is not None:
                # The stick-breaking parameters are fractions of what is
                # left, so they lie between zero and one. The amplitude is
                # free, so it can be anything.
                if normalise:
                    n_parameters = len(start)
                    bounds = (
                        [0.0] * n_parameters,
                        [np.inf] + [1.0] * (n_parameters - 1),
                    )
                else:
                    bounds = (0.0, 1.0)
            else:
                bounds = (0.0, np.inf)

            # The amplitude is bounded if bounds have been given for it.
            # Without a bound the fit can slide along the direction that
            # trades the amplitude against a constant added to the
            # optical thickness, and an element with no resonance in the
            # measured range can then be given an arbitrarily large
            # areal density.
            if normalise and amplitude_bounds is not None:
                low, high = amplitude_bounds
                n_parameters = len(start)
                # The bounds of the coefficients may be scalars, which
                # apply to every coefficient, so they are broadcast out
                # to the full length before the amplitude is put in
                # front of them.
                lower = np.broadcast_to(
                    np.asarray(bounds[0], dtype=float), (n_parameters,)
                ).copy()
                upper = np.broadcast_to(
                    np.asarray(bounds[1], dtype=float), (n_parameters,)
                ).copy()
                lower[0] = float(low)
                upper[0] = float(high)
                bounds = (lower, upper)

            solution = least_squares(
                residual,
                start,
                jac=jacobian,
                bounds=bounds,
                method="trf",
                xtol=1e-14,
                ftol=1e-14,
                max_nfev=5000,
            )
            rms = float(np.sqrt(np.mean(solution.fun**2)))
            if best is None or rms < best[0]:
                best = (
                    rms,
                    relative_width,
                    solution,
                    split_scales,
                    fixed_shape_max,
                    resolution_factor,
                    detector_width,
                )

    assert best is not None
    (
        rms,
        relative_width,
        solution,
        split_scales,
        fixed_shape_max,
        resolution_factor,
        detector_width,
    ) = best
    if normalise:
        # The amplitude is the first parameter of the fit vector.
        fitted_amplitude = float(solution.x[0])
        coefficients = solution.x[1:]
    else:
        fitted_amplitude = 1.0
        coefficients = solution.x

    # The model is exp(-sum c_i sigma_i), where sigma_i is the true
    # cross-section in barns, so c_i is the areal density of the element in
    # atoms per barn. The fit was done with the scaled templates
    # sigma_i / scale_i, so the areal density is the coefficient divided by
    # the scale.
    scale_array = np.asarray(scales)
    if fixed_composition is not None:
        # Only the overall amount of material was fitted, so the areal
        # densities follow from the known composition. The fitted
        # coefficient is the total optical thickness at the peak of the
        # weighted cross-section, and the peak of the weighted
        # cross-section is fixed_shape_max barns, so the total areal
        # density is the coefficient divided by that.
        peak_thickness = float(coefficients[0])
        total_areal_density = peak_thickness / fixed_shape_max
        areal_densities = total_areal_density * fixed_weights
        resonance_areal_densities = None
        continuum_areal_densities = None
    elif fixed_amount is not None:
        # The amount of material was fixed by the metadata and the fit
        # found the proportions, so the areal density of each element is
        # the known total times its number fraction.
        number_fractions = _simplex_from_stick(coefficients)
        areal_densities = total_areal_density * number_fractions
        resonance_areal_densities = None
        continuum_areal_densities = None
    elif separate_continuum:
        # The coefficients alternate between the resonance part and the
        # continuum part of each element. The two parts are scaled
        # separately, because the resonance part and the continuum part
        # have very different magnitudes.
        resonance_coefficients = coefficients[0::2]
        continuum_coefficients = coefficients[1::2]
        resonance_scales = np.asarray([scales[0] for scales in split_scales])
        continuum_scales = np.asarray([scales[1] for scales in split_scales])
        resonance_areal_densities = resonance_coefficients / np.where(
            resonance_scales > 0, resonance_scales, 1.0
        )
        continuum_areal_densities = continuum_coefficients / np.where(
            continuum_scales > 0, continuum_scales, 1.0
        )
        # The total areal density of an element is the sum of the two
        # parts, because the cross-section is the sum of the two.
        areal_densities = resonance_areal_densities + continuum_areal_densities
    else:
        resonance_areal_densities = None
        continuum_areal_densities = None
        areal_densities = coefficients / scale_array

    # The fractions are the shares of the modelled optical thickness, which
    # is what the fit actually constrains. The areal densities are not used
    # for this, because the elements have very different cross-section
    # magnitudes: an element with a small cross-section needs a large areal
    # density to make the same dip, so normalising the areal densities would
    # overstate it.
    #
    # When the continuum is fitted separately, the coefficients alternate
    # between the resonance part and the continuum part of each element,
    # so they are summed per element before being normalised.
    if fixed_composition is not None:
        # The composition is known, so the fractions are the known ones.
        masses = np.asarray(
            [
                (entry.atomic_mass or 0.0) * fixed_weights[index]
                for index, entry in enumerate(fitted_entries)
            ]
        )
        fractions = masses / masses.sum() if masses.sum() > 0 else masses
    elif fixed_amount is not None:
        # The number fractions are what was fitted, so they are the
        # fractions of the optical thickness.
        fractions = _simplex_from_stick(coefficients)
    elif separate_continuum:
        per_element = coefficients[0::2] + coefficients[1::2]
        total = per_element.sum()
        fractions = per_element / total if total > 0 else np.zeros_like(per_element)
    else:
        total = coefficients.sum()
        fractions = coefficients / total if total > 0 else np.zeros_like(coefficients)

    correlations = {}
    for entry in entries:
        sigma = entry.cross_section
        if fine:
            # The correlation is with the measured profile, so the template
            # has to be sampled onto the measurement grid first.
            sigma = np.interp(measurement_energies, fine_energies, sigma)
        correlations[entry.name] = _correlate(measured, sigma)

    # The mass fraction is the share of the sample by mass, which is the
    # usual way a composition is quoted. It is reported separately from
    # the fractions, which are shares of the modelled optical thickness.
    mass_fractions = _mass_fractions(fitted_symbols, areal_densities)
    if mass_fractions is None and any(entry.is_isotope for entry in fitted_entries):
        # The mass of an isotope is known, so the mass fractions can be
        # worked out even when the entries are isotopes rather than
        # elements.
        masses = np.asarray(
            [
                entry.atomic_mass if entry.atomic_mass is not None else 0.0
                for entry in fitted_entries
            ]
        )
        weighted = masses * np.asarray(areal_densities, dtype=float)
        total = float(weighted.sum())
        if total > 0:
            mass_fractions = weighted / total

    return ENDFfitResult(
        symbols=list(fitted_symbols),
        areal_densities=areal_densities,
        fractions=fractions,
        residual=solution.fun,
        rms_residual=rms,
        broadening=relative_width,
        correlations=correlations,
        excluded=[symbol for symbol in symbols if symbol not in fitted_symbols],
        floor=floor,
        saturated=floor > 0.0,
        resonance_areal_densities=resonance_areal_densities,
        continuum_areal_densities=continuum_areal_densities,
        continuum_split=separate_continuum,
        fixed_composition=fixed_composition,
        unsaturated_bins=int(usable.sum()),
        mass_fractions=mass_fractions,
        optical_thickness_fractions=fractions,
        total_areal_density=(
            float(total_areal_density)
            if fixed_amount is not None or fixed_composition is not None
            else float(np.sum(areal_densities))
        ),
        resolution_factor=resolution_factor,
        detector_broadening=detector_width,
        amplitude=fitted_amplitude,
        isotopes={
            entry.name: entry.mass
            for entry in fitted_entries
            if entry.is_isotope and entry.mass is not None
        },
        atomic_fractions=_atomic_fractions(areal_densities),
    )


def fit_regions(
    profiles: np.ndarray,
    symbols: list[str] | tuple[str, ...],
    *,
    energies: np.ndarray | None = None,
    templates: TemplateSet | None = None,
    broadenings: Sequence[float] = (),
    floor: float | None = None,
    refinement: int = DEFAULT_REFINEMENT,
    separate_continuum: bool = False,
    continuum_width: float = DEFAULT_CONTINUUM_WIDTH,
    fixed_composition: dict[str, float] | None = None,
    unsaturated_only: bool = False,
    fixed_amount: SampleMetadata | None = None,
    resolution_factors: Sequence[float] = DEFAULT_RESOLUTION_FACTORS,
    detector_widths: Sequence[float] = (DEFAULT_DETECTOR_WIDTH,),
    flight_path: float = DEFAULT_FLIGHT_PATH,
    time_bin: float = DEFAULT_TIME_BIN,
    rebin_width: float = DEFAULT_REBIN_WIDTH,
    moderator_pulse: float = DEFAULT_MODERATOR_PULSE,
    doppler: bool = True,
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE,
    normalise: bool = True,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> list[ENDFfitResult]:
    """Fit a stack of profiles against the ENDF cross-sections.

    Parameters
    ----------
    profiles : numpy.ndarray
        The measured profiles, one row per region.
    symbols : list of str
        The elements to fit the regions against.
    energies : numpy.ndarray, optional
        The energies in eV of the profile bins.
    templates : TemplateSet, optional
        Pre-built templates.
    broadenings : sequence of float
        The relative energy resolutions to try.
    floor : float, optional
        The transmission floor of the measurement.
    refinement : int
        How many times finer than the measurement grid the cross-sections
        are evaluated on.
    separate_continuum : bool
        Whether to fit the resonances and the continuum separately.
    continuum_width : float
        The width of the smoothing that separates the two.
    fixed_composition : dict, optional
        A known composition of the sample.
    unsaturated_only : bool
        Whether to leave the saturated bins out of the fit.
    resolution_factors : sequence of float
        The factors by which the known resolution is multiplied.
    detector_widths : sequence of float
        The relative Gaussian widths of the detector that are tried.
    flight_path : float
        The flight path of the instrument, in metres.
    time_bin : float
        The width of a time-of-flight bin, in seconds.
    rebin_width : float
        The width of the analysis grid, relative.
    moderator_pulse : float
        The width of the initial neutron pulse, in seconds.
    doppler : bool
        Whether to apply the Doppler broadening of the sample.
    temperature : float
        The temperature of the sample in kelvin, for the Doppler
        broadening.
    normalise : bool
        Whether to normalise the modelled transmission by its median, in
        the same way as the measured profile.
    use_cache : bool
        Whether to keep the broadened templates on disk and reuse them.
    cache_dir : str or pathlib.Path, optional
        Where the broadened templates are cached.

    Returns:
        One result per profile.
    """
    profiles = np.atleast_2d(np.asarray(profiles, dtype=float))
    return [
        fit_region(
            profile,
            symbols,
            energies=energies,
            templates=templates,
            broadenings=broadenings,
            floor=floor,
            refinement=refinement,
            separate_continuum=separate_continuum,
            continuum_width=continuum_width,
            fixed_composition=fixed_composition,
            unsaturated_only=unsaturated_only,
            fixed_amount=fixed_amount,
            resolution_factors=resolution_factors,
            detector_widths=detector_widths,
            flight_path=flight_path,
            time_bin=time_bin,
            rebin_width=rebin_width,
            moderator_pulse=moderator_pulse,
            doppler=doppler,
            temperature=temperature,
            normalise=normalise,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        for profile in profiles
    ]


def _load_dictionary(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load the profiles and the energy grid of a dictionary file."""
    with np.load(path, allow_pickle=True) as data:
        names = [str(name) for name in data["entry_names"]]
        profiles = data["profiles"]
        x_bins = data["x_bins"]
    return names, profiles, x_bins


def _load_workspaces(
    paths: Sequence[str],
    l2_values: Sequence[float],
    *,
    with_uncertainties: bool = False,
) -> (
    tuple[list[str], list[np.ndarray], np.ndarray]
    | tuple[list[str], list[np.ndarray], np.ndarray, list[np.ndarray]]
):
    """Load raw selection workspaces and turn them into profiles.

    Each workspace is converted from time of flight to energy at every
    sample-detector distance, and the profiles of those conversions are
    averaged together. This is the same conversion that the dictionary
    uses, so the profiles are the same.

    A path may carry a name after an ``=``, e.g.
    ``Havar.nxs=Havar/Havar_5foils``, which is the name the region is
    known by. It is used to look the metadata and the known composition
    up. Without it the name of the file is used.

    Parameters
    ----------
    paths : sequence of str
        The workspace files to load.
    l2_values : sequence of float
        The sample-detector distances to convert at.
    with_uncertainties : bool
        Whether to return the uncertainty of each profile as well. The
        spectra are averaged with Mantid's ``SumSpectra``, so the errors
        that Mantid propagated through the reduction are kept.

    Returns:
        The names of the regions, their profiles, and the bin edges,
        followed by the uncertainty of each profile when
        ``with_uncertainties`` is set.

    Raises:
        FileNotFoundError: If one of the files does not exist.
        ValueError: If a file cannot be loaded, or if the workspaces do
            not share the same bin edges.
    """
    from mantid.simpleapi import Load

    from nrti_analysis.loading.load_and_normalise import (
        average_spectrum,
        combine_conversions,
        convert_TOF_to_energy,
    )

    names: list[str] = []
    profiles: list[np.ndarray] = []
    uncertainties: list[np.ndarray] = []
    x_bins: np.ndarray | None = None

    for entry in paths:
        text = str(entry)
        path, separator, name = text.partition("=")
        path = Path(path.strip())
        if not separator:
            name = path.stem
        name = name.strip() or path.stem

        if not path.is_file():
            raise FileNotFoundError(f"Workspace file not found: {path}")

        try:
            workspace = Load(
                str(path), OutputWorkspace=f"{name}_selection", StoreInADS=False
            )
        except Exception as exc:
            raise ValueError(f"Could not load '{path}': {exc}") from exc

        collected = []
        collected_errors = []
        for l2 in l2_values:
            converted = convert_TOF_to_energy(
                workspace, l2=l2, output_name=f"{name}_energy_{l2:g}"
            )
            if x_bins is None:
                x_bins = converted.readX(0).copy()
            elif not np.array_equal(x_bins, converted.readX(0)):
                raise ValueError(
                    f"'{path}' has different bin edges to the other "
                    "workspaces, so the spectra cannot be compared."
                )
            values, errors = average_spectrum(converted)
            collected.append(values)
            collected_errors.append(errors)

        profile, uncertainty = combine_conversions(collected, collected_errors)
        names.append(name)
        profiles.append(profile)
        uncertainties.append(uncertainty)

    if x_bins is None:
        raise ValueError("No workspaces were given.")
    if with_uncertainties:
        return names, profiles, x_bins, uncertainties
    return names, profiles, x_bins


def main(argv: Sequence[str] | None = None) -> int:
    """Fit the entries of a dictionary against the local ENDF database.

    Returns:
        ``0`` on success, non-zero on failure.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Fit the measured regions of a dictionary against the "
            "cross-sections reconstructed from the local ENDF database."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=None,
        help=(
            "Path to the dictionary .npz file holding the measured regions. "
            "This is one way of giving the fit something to fit; a raw "
            "selection workspace can be given with --workspace instead."
        ),
    )
    parser.add_argument(
        "--workspace",
        action="append",
        default=None,
        help=(
            "A raw selection workspace to fit, e.g. "
            "'Havar/Havar_5foils_div_Empty_normMonitor_selection.nxs'. "
            "May be given more than once. The name of the region may be "
            "given after an '=', e.g. 'file.nxs=Havar/Havar_5foils', and "
            "is used to look the metadata up."
        ),
    )
    parser.add_argument(
        "--l2",
        type=float,
        action="append",
        default=None,
        help=(
            "The sample-detector distance to convert the workspaces at, in "
            "metres. May be given more than once, and the profiles of the "
            "conversions are averaged. The default is 0.63 m."
        ),
    )
    parser.add_argument(
        "--elements",
        nargs="+",
        default=None,
        help=(
            "The elements to fit the regions against. An isotope may be "
            "given instead of an element, e.g. 'Ag-107', in which case the "
            "isotopes are fitted separately."
        ),
    )
    parser.add_argument(
        "--isotopes",
        nargs="+",
        default=None,
        help=(
            "The isotopes to fit the regions against, e.g. 'Ag-107 "
            "Ag-109'. This is the same as --elements, but it makes the "
            "intent clear."
        ),
    )
    parser.add_argument(
        "--region",
        action="append",
        default=None,
        help=(
            "The name of a region to fit. May be given more than once. "
            "By default every region of the dictionary is fitted."
        ),
    )
    parser.add_argument(
        "--exclude-background",
        action="store_true",
        help="Skip the regions that hold no isotope.",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=None,
        help=(
            "The transmission floor of the measurement, which is the level "
            "at which the deepest dip saturates. By default it is "
            "estimated from each profile."
        ),
    )
    parser.add_argument(
        "--refinement",
        type=int,
        default=DEFAULT_REFINEMENT,
        help=(
            "How many times finer than the measurement grid the "
            "cross-sections are evaluated on. A finer grid is needed to "
            "resolve the narrow resonances of copper and niobium."
        ),
    )
    parser.add_argument(
        "--unsaturated-only",
        action="store_true",
        help=(
            "Leave the saturated bins out of the fit. The bottom of a "
            "saturated dip is pinned at the floor, so it carries no "
            "information about the amount of material."
        ),
    )
    parser.add_argument(
        "--composition",
        type=Path,
        default=None,
        help=(
            "A YAML file with the known composition of each region, as "
            "the mass fraction of each element. When this is given, the "
            "fit is constrained to that composition and only the overall "
            "amount of material is fitted."
        ),
    )
    parser.add_argument(
        "--separate-continuum",
        action="store_true",
        help=(
            "Fit the narrow resonances and the smooth continuum of each "
            "element with separate coefficients."
        ),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help=(
            "A YAML file or an Excel spreadsheet with the metadata of each "
            "region: its thickness, its composition and its density. When "
            "this is given, the amount of material is pinned by the "
            "metadata and the fit finds the relative abundance of the "
            "elements."
        ),
    )
    parser.add_argument(
        "--fixed-amount",
        action="store_true",
        help=(
            "Pin the amount of material with the metadata, and fit only the "
            "relative abundance of the elements. This needs --metadata."
        ),
    )
    parser.add_argument(
        "--continuum-width",
        type=float,
        default=DEFAULT_CONTINUUM_WIDTH,
        help=(
            "The width, in log energy, of the smoothing that separates "
            "the resonances from the continuum."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path of the CSV file to write the results to.",
    )
    parser.add_argument(
        "--no-normalise",
        action="store_true",
        help=(
            "Do not normalise the measured profile by its median, and do "
            "not fit an overall amplitude in front of the model. The "
            "pipeline divides the profile by its median, so this is the "
            "normal behaviour; only turn it off when the profile being "
            "fitted has not been normalised."
        ),
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help=(
            "Fit every element that could be present in the sample, rather "
            "than a list given on the command line. The candidates are "
            "the elements that have a resonance in the measured energy "
            "range and a natural abundance, which the energy range alone "
            "reduces to about sixty."
        ),
    )
    parser.add_argument(
        "--discover-isotopes",
        action="store_true",
        help=(
            "Fit every isotope that could be present in the sample, rather "
            "than a list given on the command line. This is the same as "
            "--discover, but at the level of isotopes rather than "
            "elements."
        ),
    )
    parser.add_argument(
        "--min-energy",
        type=float,
        default=1.0,
        help=("The lower edge of the energy range used by --discover, in eV."),
    )
    parser.add_argument(
        "--max-energy",
        type=float,
        default=500.0,
        help=("The upper edge of the energy range used by --discover, in eV."),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Do not keep the broadened templates on disk. The broadening "
            "is one of the expensive parts of a fit, and the result "
            "depends only on the templates, the measurement grid and the "
            "broadening option, so it is cached by default."
        ),
    )
    parser.add_argument(
        "--search-resolution",
        action="store_true",
        help=(
            "Search over the resolution of the instrument instead of using "
            "the measured value. The resolution was calibrated from the "
            "gold standard, so it does not normally need to be fitted; "
            "this is for data from a different instrument or a different "
            "setting. The width that fits best is reported, but it is "
            "not a measurement of the resolution."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "Where the broadened templates are cached. Defaults to a "
            ".cache/broadened directory next to the package."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "The temperature of the sample in kelvin, for the Doppler "
            "broadening of the resonances. It overrides the temperature "
            "of the metadata of the region. The default is the value of "
            "the metadata, or room temperature when there is none."
        ),
    )
    parser.add_argument(
        "--no-doppler",
        action="store_true",
        help=(
            "Do not apply the Doppler broadening of the sample. The "
            "templates are reconstructed from the resolved resonance "
            "parameters of the ENDF evaluation, which are given at zero "
            "kelvin, so the broadening of the moving nuclei of a sample "
            "at room temperature has to be added. This turns it off, "
            "which is only useful for checking what it does."
        ),
    )
    args = parser.parse_args(argv)

    # The fit needs a profile and an energy grid. They can come from a
    # dictionary of measured regions, or from raw selection workspaces.
    # The dictionary is not needed by the fit itself: it is only one way
    # of holding the measured regions.
    if args.dictionary and args.workspace:
        print(
            "Error: --dictionary and --workspace cannot both be given.",
            file=sys.stderr,
        )
        return 1
    if not args.dictionary and not args.workspace:
        print(
            "Error: either --dictionary or --workspace must be given.",
            file=sys.stderr,
        )
        return 1

    if args.dictionary:
        try:
            names, profile_matrix, x_bins = _load_dictionary(args.dictionary)
        except (OSError, KeyError, ValueError) as exc:
            print(
                f"Error: could not read {args.dictionary}: {exc}",
                file=sys.stderr,
            )
            return 1
        profiles = [profile_matrix[:, index] for index in range(len(names))]
    else:
        l2_values = args.l2 if args.l2 else [0.63]
        try:
            names, profiles, x_bins = _load_workspaces(args.workspace, l2_values)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"Error: could not read the workspaces: {exc}", file=sys.stderr)
            return 1

    selected = list(range(len(names)))
    if args.region:
        wanted = set(args.region)
        selected = [i for i, name in enumerate(names) if name in wanted]
        missing = wanted - set(names)
        if missing:
            print(
                f"Error: no region named {', '.join(sorted(missing))}.",
                file=sys.stderr,
            )
            return 1
    if args.exclude_background:
        selected = [i for i in selected if "background" not in names[i].lower()]

    if not selected:
        print("Error: no regions to fit.", file=sys.stderr)
        return 1

    # The energy grid of the dictionary is a set of bin edges in meV, which
    # are converted to eV at the bin centres.
    centres = np.sqrt(x_bins[:-1] * x_bins[1:]) / 1000.0

    # The entries to fit are either elements or isotopes. The isotopes are
    # given either with --isotopes, or with --elements when the name
    # carries a mass number.
    if args.isotopes and args.elements:
        print(
            "Error: --elements and --isotopes cannot both be given.",
            file=sys.stderr,
        )
        return 1
    entries = list(args.isotopes) if args.isotopes else list(args.elements or [])

    # In discovery mode the candidates are not given on the command line.
    # They are the elements, or the isotopes, that have a resonance in the
    # measured energy range and a natural abundance. The energy range
    # alone reduces the database to a few dozen candidates, so the fit
    # stays quick even though every option is left open.
    if args.discover or args.discover_isotopes:
        if args.discover and args.discover_isotopes:
            print(
                "Error: --discover and --discover-isotopes cannot both be given.",
                file=sys.stderr,
            )
            return 1
        if entries:
            print(
                "Error: --discover cannot be combined with --elements or --isotopes.",
                file=sys.stderr,
            )
            return 1
        try:
            from nrti_analysis.endf_data.discovery import scan_database

            discovered = scan_database(args.min_energy, args.max_energy)
        except (FileNotFoundError, OSError, ValueError) as exc:
            print(f"Error: could not scan the database: {exc}", file=sys.stderr)
            return 2
        entries = discovered.isotopes if args.discover_isotopes else discovered.elements
        level = "isotopes" if args.discover_isotopes else "elements"
        print(
            f"Found {len(entries)} candidate {level} with a resonance "
            f"between {args.min_energy:g} and {args.max_energy:g} eV.",
            file=sys.stderr,
        )

    if not entries:
        print(
            "Error: either --elements, --isotopes or --discover must be given.",
            file=sys.stderr,
        )
        return 1

    try:
        if any("-" in name for name in entries):
            templates = build_fine_isotope_templates(
                entries, centres, refinement=args.refinement
            )
        else:
            templates = build_fine_templates(
                entries, centres, refinement=args.refinement
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: could not build the templates: {exc}", file=sys.stderr)
        return 2

    # The known compositions, if they were given, are read from a YAML
    # file that maps the name of a region to the mass fraction of each
    # element.
    compositions: dict[str, dict[str, float]] = {}
    if args.composition is not None:
        try:
            import yaml

            with args.composition.open(encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            for name, composition in loaded.items():
                compositions[str(name)] = {
                    str(symbol): float(value) for symbol, value in composition.items()
                }
        except (OSError, ValueError) as exc:
            print(
                f"Error: could not read {args.composition}: {exc}",
                file=sys.stderr,
            )
            return 1

    # The metadata of each region, when it has been given. It pins the
    # amount of material, and so it needs the thickness and the
    # composition of the sample.
    metadata: dict[str, SampleMetadata] = {}
    if args.metadata is not None:
        try:
            from .sample_metadata import load_metadata

            metadata = load_metadata(args.metadata)
        except (OSError, ValueError) as exc:
            print(f"Error: could not read the metadata: {exc}", file=sys.stderr)
            return 1

    rows = []
    for index in selected:
        # A region that has no metadata cannot be fitted with a fixed
        # amount, so it is reported as skipped rather than being an error.
        region_metadata = metadata.get(names[index]) if args.fixed_amount else None
        if args.fixed_amount and region_metadata is None:
            print(
                f"Skipping '{names[index]}': it has no metadata.",
                file=sys.stderr,
            )
            continue
        if args.fixed_amount and region_metadata.total_areal_density is None:
            print(
                f"Skipping '{names[index]}': its metadata does not give the "
                "amount of material.",
                file=sys.stderr,
            )
            continue
        result = fit_region(
            profiles[index],
            entries,
            templates=templates,
            floor=(
                args.floor
                if args.floor is not None
                else (
                    region_metadata.floor
                    if region_metadata is not None and region_metadata.floor is not None
                    else None
                )
            ),
            separate_continuum=args.separate_continuum,
            continuum_width=args.continuum_width,
            fixed_composition=compositions.get(names[index]),
            unsaturated_only=args.unsaturated_only,
            fixed_amount=region_metadata,
            doppler=not args.no_doppler,
            temperature=(
                args.temperature
                if args.temperature is not None
                else (
                    region_metadata.temperature
                    if region_metadata is not None
                    and region_metadata.temperature is not None
                    else DEFAULT_SAMPLE_TEMPERATURE
                )
            ),
            normalise=not args.no_normalise,
            use_cache=not args.no_cache,
            cache_dir=args.cache_dir,
            **(
                {
                    "broadenings": DEFAULT_BROADENINGS,
                    "resolution_factors": (0.0, 1.0, 2.0),
                    "detector_widths": DEFAULT_DETECTOR_WIDTHS,
                }
                if args.search_resolution
                else {}
            ),
        )
        row: dict = {
            "region": names[index],
            "dominant": result.dominant,
            "rms_residual": result.rms_residual,
            "broadening": result.broadening,
            "floor": result.floor,
            "unsaturated_bins": result.unsaturated_bins,
        }
        for symbol, fraction, density, correlation in zip(
            result.symbols,
            result.fractions,
            result.areal_densities,
            (result.correlations[s] for s in result.symbols),
        ):
            row[f"fraction_{symbol}"] = fraction
            row[f"areal_density_{symbol}"] = density
            row[f"correlation_{symbol}"] = correlation
        if result.mass_fractions is not None:
            for symbol, fraction in zip(result.symbols, result.mass_fractions):
                row[f"mass_fraction_{symbol}"] = fraction
        if result.atomic_fractions is not None:
            for symbol, fraction in zip(result.symbols, result.atomic_fractions):
                row[f"atomic_fraction_{symbol}"] = fraction
        rows.append(row)

    if not rows:
        print("Error: no regions were fitted.", file=sys.stderr)
        return 1

    fieldnames = list(rows[0])
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} result(s) to {args.output}")
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
