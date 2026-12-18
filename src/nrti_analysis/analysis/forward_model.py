"""The forward model of a resonance transmission measurement.

The neutrons that reach the detector at a given time of flight have a
spread of true energies, because the time bins are finite, the moderator
pulse has a width, the analysis grid averages over its bins and the
detector has a resolution of its own. Each of those neutrons is
transmitted with the probability for its own true energy, so what is
measured is the transmission averaged over the resolution function
:math:`R`:

.. math::

    T_\\mathrm{meas}(E) = \\int R(E, E')
        \\exp\\left(-\\sum_i N_i \\tilde\\sigma_i(E')\\right) dE'

The instrument resolution therefore acts on the *transmission*, not on
the cross-section. Broadening the cross-section first and then taking
the exponential, :math:`\\exp(-N\\,R\\otimes\\sigma)`, is only correct
when the sample is thin (:math:`N\\sigma \\ll 1`). For a thick sample
it makes the dips far too deep, because the exponential of a smoothed
cross-section is not the smoothed exponential: at an optical depth of
ten at the peak of a resonance it underestimates the areal density by a
factor of two.

The Doppler broadening is different. It comes from the thermal motion
of the nuclei of the sample, so it changes the cross-section that each
neutron sees, and it belongs on :math:`\\sigma` as
:math:`\\tilde\\sigma`. It is applied as a Gaussian in energy, which is
the usual free-gas approximation for a solid at room temperature.

All the broadening is done on a fine logarithmic grid, because a
resolved resonance is narrower than a bin of the measurement, and the
result is sampled onto the measurement grid at the end.
"""

from __future__ import annotations

import numpy as np

from nrti_analysis.analysis.fit_endf import (
    DEFAULT_FLIGHT_PATH,
    DEFAULT_REBIN_WIDTH,
    DEFAULT_SAMPLE_TEMPERATURE,
    _broaden_with_sigmas,
    _doppler_resolution,
    _flight_resolution,
    _rebin_resolution,
)
from nrti_analysis.instrument import NGEM

__all__ = [
    "FORWARD_DETECTOR_WIDTH",
    "FORWARD_MODERATOR_PULSE",
    "FORWARD_TIME_BIN",
    "doppler_broaden",
    "instrument_resolution",
    "log_step",
    "resolve_transmission",
    "transmission",
]

# The resolution of the default instrument (see :mod:`nrti_analysis.instrument`).
FORWARD_DETECTOR_WIDTH = NGEM.detector_width
FORWARD_TIME_BIN = NGEM.time_bin
FORWARD_MODERATOR_PULSE = NGEM.moderator_pulse


def log_step(energies: np.ndarray) -> float:
    """The step of a logarithmic energy grid.

    Args:
        energies: The energies of the grid, in eV. They must be spaced
            evenly in log energy.

    Returns:
        The step in natural log energy.

    Raises:
        ValueError: If the grid is not logarithmic.
    """
    energies = np.asarray(energies, dtype=float)
    steps = np.diff(np.log(energies))
    if steps.size == 0 or not np.allclose(steps, steps[0], rtol=1.0e-6):
        raise ValueError("The energy grid must be spaced evenly in log energy.")
    return float(steps[0])


def instrument_resolution(
    energies: np.ndarray,
    *,
    detector_width: float = FORWARD_DETECTOR_WIDTH,
    flight_path: float = DEFAULT_FLIGHT_PATH,
    time_bin: float = FORWARD_TIME_BIN,
    moderator_pulse: float = FORWARD_MODERATOR_PULSE,
    rebin_width: float = DEFAULT_REBIN_WIDTH,
) -> np.ndarray:
    """The relative Gaussian width of the instrument resolution.

    The width is the quadrature sum of the time-of-flight binning, the
    moderator pulse, the analysis grid and the detector. It does not
    include the Doppler broadening, which is a property of the sample
    and is applied to the cross-section by :func:`doppler_broaden`.

    Args:
        energies: The energies, in eV.
        detector_width: The relative Gaussian width of the detector.
        flight_path: The distance from the moderator to the detector,
            in metres.
        time_bin: The width of a time-of-flight bin, in seconds.
        moderator_pulse: The width of the moderator pulse, in seconds.
        rebin_width: The relative width of the analysis grid.

    Returns:
        The relative Gaussian width at each energy.
    """
    tof = _flight_resolution(energies, flight_path, time_bin, moderator_pulse)
    rebin = _rebin_resolution(rebin_width)
    return np.sqrt(detector_width**2 + tof**2 + rebin**2)


def doppler_broaden(
    cross_section: np.ndarray,
    energies: np.ndarray,
    mass_number: float,
    temperature: float = DEFAULT_SAMPLE_TEMPERATURE,
) -> np.ndarray:
    """Doppler-broaden a cross-section evaluated at zero kelvin.

    Args:
        cross_section: The cross-section on a fine logarithmic grid, in
            barns.
        energies: The energies of the grid, in eV.
        mass_number: The mass of the target nucleus, in atomic mass
            units. Nothing is done when it is not positive.
        temperature: The temperature of the sample, in kelvin.

    Returns:
        The broadened cross-section.
    """
    cross_section = np.asarray(cross_section, dtype=float)
    if mass_number <= 0.0 or temperature <= 0.0:
        return cross_section
    widths = _doppler_resolution(energies, mass_number, temperature)
    return _broaden_with_sigmas(cross_section, widths, log_step(energies))


def resolve_transmission(
    transmission_fine: np.ndarray,
    energies: np.ndarray,
    resolution: np.ndarray,
    measurement_energies: np.ndarray,
) -> np.ndarray:
    """Apply the instrument resolution to a transmission.

    Args:
        transmission_fine: The transmission on a fine logarithmic grid.
            A two-dimensional array is treated as one transmission per
            row.
        energies: The energies of the fine grid, in eV.
        resolution: The relative Gaussian width of the instrument at
            each energy of the fine grid, from
            :func:`instrument_resolution`.
        measurement_energies: The centres of the measurement bins, in
            eV.

    Returns:
        The measured transmission, one value per measurement bin, or
        one row per input row. It is not negative: the rounding of the
        smoothing is about 1e-16, which can take a black dip below zero.
    """
    step = log_step(energies)
    values = np.asarray(transmission_fine, dtype=float)
    if values.ndim == 1:
        broadened = _broaden_with_sigmas(values, resolution, step)
        result = np.interp(measurement_energies, energies, broadened)
    else:
        result = np.stack(
            [
                np.interp(
                    measurement_energies,
                    energies,
                    _broaden_with_sigmas(row, resolution, step),
                )
                for row in values
            ]
        )
    return np.maximum(result, 0.0)


def transmission(
    optical_depth: np.ndarray,
    energies: np.ndarray,
    resolution: np.ndarray,
    measurement_energies: np.ndarray,
) -> np.ndarray:
    """The measured transmission of a sample with a given optical depth.

    Args:
        optical_depth: The optical depth :math:`\\sum_i N_i
            \\tilde\\sigma_i` on the fine grid, built from the
            Doppler-broadened cross-sections. A two-dimensional array is
            treated as one sample per row.
        energies: The energies of the fine grid, in eV.
        resolution: The relative Gaussian width of the instrument on
            the fine grid.
        measurement_energies: The centres of the measurement bins, in
            eV.

    Returns:
        The transmission on the measurement grid.
    """
    return resolve_transmission(
        np.exp(-np.asarray(optical_depth, dtype=float)),
        energies,
        resolution,
        measurement_energies,
    )
