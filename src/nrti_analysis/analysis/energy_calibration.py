r"""Find the energy scale of a run from where its resonance dips fall.

A run is converted from time of flight :math:`t` to energy with an assumed
flight path :math:`L`:

.. math::

    E = \frac{m_n L^2}{2 t^2}

If :math:`L` is wrong, every energy is off by the same factor

.. math::

    s = \left(\frac{L_\text{used}}{L_\text{true}}\right)^2

and even a small error can move one element's dips onto another's.

If the times are also off, by a time offset :math:`\delta` (the true time
of flight is :math:`t + \delta`), a dip at the true energy :math:`E` is
recorded at

.. math::

    E_\text{rec} = \frac{s E}{(1 - \delta v / L_\text{true})^2},
    \qquad v = \sqrt{2E / m_n}

so the offset moves the fast neutrons' dips the most: by
:math:`2\delta v / L` relative to the slow ones.

The scale is found by moving each section's spectrum along the energy
axis and fitting it, at each trial scale, with the ENDF transmission of
each candidate element (plus a level and a slope in :math:`\ln E`). The
dips line up best at the true scale. The sections share one energy axis,
so their chi-squared profiles are summed, and each section uses whichever
candidate fits it best, so the elements need not be known. The offset is
found from the scales at which the dips of separate energy bands line up
best, which grow with the neutron speed as the offset makes them.

From the command line, the calibration is part of ``nrti-classify
--calibrate``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from nrti_analysis.analysis.candidates import candidates_for
from nrti_analysis.instrument import Instrument, get_instrument

# The flight path a run was converted with, when it does not say: that of
# the default instrument.
DEFAULT_USED_FLIGHT_PATH = get_instrument().flight_path

# The trial scales: up to 6 % either way, in steps of 0.05 %. A scale of
# 6 % is a flight path wrong by 3 %, about 70 cm on a 23 m beamline.
DEFAULT_SCALES = np.linspace(0.94, 1.06, 241)

# The time offset is measured from the scales of this many bands of each
# spectrum, about equal in ln E, whose dips improve its fit on the smooth
# part alone by MIN_BAND_DEPTH in chi-squared. It is kept within
# MAX_TIME_OFFSET (seconds) either way.
DEFAULT_BANDS = 6
MIN_BAND_DEPTH = 25.0
MAX_TIME_OFFSET = 3.0e-6

# E [meV] = _HALF_MASS * v^2 [m/s]: half the neutron mass, over 1 meV
_HALF_MASS = 0.5 * 1.67492750056e-27 / 1.602176634e-22


def scales_for(
    flight_paths: tuple[float, float],
    used: float = DEFAULT_USED_FLIGHT_PATH,
    step: float = 5.0e-4,
) -> np.ndarray:
    """The trial scales that cover a range of true flight paths."""
    low, high = sorted(flight_paths)
    first, last = (used / high) ** 2, (used / low) ** 2
    return np.arange(first, last + step / 2, step)


def trial_scales(
    used: float = DEFAULT_USED_FLIGHT_PATH,
    flight_path_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """The scales the calibration tries.

    Args:
        used: The flight path the run was converted with, in metres.
        flight_path_range: The plausible true flight paths, in metres, or
            None for :data:`DEFAULT_SCALES`.
    """
    if flight_path_range is None:
        return DEFAULT_SCALES
    return scales_for(tuple(flight_path_range), used)


@dataclass
class ScaleEstimate:
    """The energy scale of a run.

    Attributes:
        scale: The recorded energy divided by the true one.
        error: Its one-sigma uncertainty: the larger of the scatter
            of the sections' own scales and the statistical error from
            the curvature of the summed profile (inflated by the reduced
            chi-squared).
        flight_path: The true flight path that gives this scale, in
            metres.
        sections: Each section used, with its own best scale (at the run's
            offset), the candidate that fits it best, and, when the offset
            is fitted, the energy (eV) and scale of each band that has
            dips.
        scales: The trial scales.
        profile: The summed chi-squared at each trial scale, at the best
            time offset.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds.
        time_offset_error: Its one-sigma uncertainty, from the fit to the
            bands' scales (0 when the offset was not fitted).
    """

    scale: float
    error: float
    flight_path: float
    sections: list[dict]
    scales: np.ndarray
    profile: np.ndarray
    time_offset: float = 0.0
    time_offset_error: float = 0.0


def describe_calibration(
    scale: float,
    time_offset: float = 0.0,
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH,
) -> str:
    """A calibration in words: the flight path and time offset it means."""
    text = f"energies divided by {scale:.4f} (flight path {flight_path(scale, used_flight_path):.3f} m)"
    if time_offset != 0.0:
        text += f", times of flight {time_offset * 1e6:+.2f} us"
    return text


def recorded_energies(
    energies: np.ndarray,
    scale: float,
    time_offset: float = 0.0,
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH,
) -> np.ndarray:
    """The recorded energies at which true energies appear.

    Args:
        energies: True energies, in meV.
        scale: The recorded energy divided by the true one, from the flight
            path alone.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds.
        used_flight_path: The flight path the energies were converted
            with, in metres.

    Returns:
        The recorded energies, in meV: NaN where the recorded time of
        flight would not be positive.
    """
    energies = np.asarray(energies, dtype=float)
    if time_offset == 0.0:
        return scale * energies
    length = used_flight_path / np.sqrt(scale)
    recorded_time = length / np.sqrt(energies / _HALF_MASS) - time_offset
    with np.errstate(divide="ignore", invalid="ignore"):
        found = _HALF_MASS * (used_flight_path / recorded_time) ** 2
    return np.where(recorded_time > 0, found, np.nan)


def _log_recorded(
    centres: np.ndarray, scale: float, time_offset: float, used_flight_path: float
) -> np.ndarray:
    """ln of :func:`recorded_energies`, +inf where it is NaN (beyond the top)."""
    found = recorded_energies(centres, scale, time_offset, used_flight_path)
    return np.log(np.where(np.isfinite(found), found, np.inf))


def rescale(
    spectra: np.ndarray,
    centres: np.ndarray,
    scale: float,
    time_offset: float = 0.0,
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH,
    at: np.ndarray | None = None,
) -> np.ndarray:
    r"""Move spectra recorded on a wrong energy axis to the true one.

    A dip at the true energy :math:`E` was recorded at
    :func:`recorded_energies` of :math:`E` (:math:`sE` with no time
    offset), so the true spectrum at :math:`E` is the recorded one there.
    It is interpolated in :math:`\ln E`. Energies that fall outside the
    recorded range are NaN.

    Args:
        spectra: One spectrum per row, or a single spectrum.
        centres: The bin centres, increasing, in meV.
        scale: The recorded energy divided by the true one, from the flight
            path alone.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds.
        used_flight_path: The flight path the energies were converted
            with, in metres. Only needed with a time offset.
        at: The true energies to give the spectra at, in meV; by default
            ``centres``.

    Returns:
        The spectra on the true energy axis: a value for each of ``at``.
    """
    spectra = np.asarray(spectra, dtype=float)
    centres = np.asarray(centres, dtype=float)
    log_centres = np.log(centres)
    at = centres if at is None else np.asarray(at, dtype=float)
    target = _log_recorded(at, scale, time_offset, used_flight_path)
    flat = np.atleast_2d(spectra)
    result = np.vstack(
        [np.interp(target, log_centres, row, left=np.nan, right=np.nan) for row in flat]
    )
    return result[0] if spectra.ndim == 1 else result


def run_flux(source) -> np.ndarray | None:
    """The counts of a segmentation's empty run in each bin, or None.

    These are the empty counts of its regions, summed: the shape of the
    run's own flux.

    Args:
        source: The ``.npz`` file written by ``save_segmentation``, or its
            arrays.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    if "empty_counts" not in data:
        return None
    return np.asarray(data["empty_counts"], dtype=float).sum(axis=0)


def instrument_name_of(source) -> str | None:
    """The name of the instrument a segmentation names, or None."""
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    return str(data["instrument"]) if "instrument" in data else None


def run_instrument(source) -> Instrument:
    """The instrument of a segmentation's run, with the run's own frame width.

    Args:
        source: The ``.npz`` file written by ``save_segmentation``, or its
            arrays.

    Returns:
        The instrument it names (:data:`nrti_analysis.instrument.DEFAULT` if
        none), its ``time_bin`` replaced by the run's when it holds one.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    instrument = get_instrument(
        str(data["instrument"]) if "instrument" in data else None
    )
    if "time_bin" in data:
        instrument = replace(instrument, time_bin=float(data["time_bin"]))
    return instrument


def used_flight_path_of(source) -> float:
    """The flight path a segmentation's energies were converted with, in metres.

    Args:
        source: The ``.npz`` file written by ``save_segmentation``, or its
            arrays.

    Returns:
        The ``used_flight_path`` it holds, or that of the instrument it names,
        or :data:`DEFAULT_USED_FLIGHT_PATH`.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    if "used_flight_path" in data:
        return float(data["used_flight_path"])
    if "instrument" in data:
        return get_instrument(str(data["instrument"])).flight_path
    return DEFAULT_USED_FLIGHT_PATH


def time_offset_of(source) -> float:
    """The time offset a segmentation's energies lack, in seconds (0 if it holds none).

    Args:
        source: The ``.npz`` file written by ``save_segmentation``, or its
            arrays.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    return float(data["time_offset"]) if "time_offset" in data else 0.0


def flight_path(scale: float, used: float = DEFAULT_USED_FLIGHT_PATH) -> float:
    """The true flight path of a run whose energies are off by ``scale``."""
    return float(used / np.sqrt(scale))


class _Fitter:
    """Fits one spectrum, moved to trial energy axes, with every template.

    Only the bins that stay inside the recorded range on every trial axis
    of the search are used, so the chi-squared of all trials compare like
    with like.
    """

    def __init__(
        self,
        spectrum: np.ndarray,
        error: np.ndarray,
        centres: np.ndarray,
        templates: Mapping[str, np.ndarray],
        inside: np.ndarray,
        used_flight_path: float,
    ):
        if not templates:
            raise ValueError("There are no candidate templates.")
        self.spectrum = np.asarray(spectrum, dtype=float)
        self.error = np.asarray(error, dtype=float)
        self.centres = np.asarray(centres, dtype=float)
        self.log_e = np.log(self.centres)
        self.inside = inside
        self.used = used_flight_path
        self.names = list(templates)
        self.shapes = np.vstack(
            [np.log(np.clip(templates[n], 1e-6, None)) for n in self.names]
        )

    def __call__(self, scale: float, time_offset: float = 0.0) -> tuple[float, str]:
        """The best chi-squared on one trial axis, and its template."""
        chi, name, _ = self.fit(scale, time_offset)
        return chi, name

    def fit(self, scale: float, time_offset: float = 0.0) -> tuple[float, str, float]:
        """As calling it, and the chi-squared of the smooth part alone."""
        target = _log_recorded(self.centres, scale, time_offset, self.used)
        t = np.interp(target, self.log_e, self.spectrum, left=np.nan, right=np.nan)
        e = np.interp(target, self.log_e, self.error, left=np.nan, right=np.nan)
        ok = self.inside & np.isfinite(t) & np.isfinite(e) & (t > 0) & (e > 0)
        if ok.sum() < 10:
            raise ValueError("Too few usable bins to fit.")
        sw = t[ok] / e[ok]  # 1 / sigma of ln T
        y = np.log(t[ok]) * sw
        base = np.column_stack([np.ones(ok.sum()), self.log_e[ok]]) * sw[:, None]
        m = self.shapes[:, ok] * sw[None, :]  # (templates, bins)

        # the smooth part alone, which is also the fit when k would be < 0
        coef, *_ = np.linalg.lstsq(base, y, rcond=None)
        floor = float(np.sum((y - base @ coef) ** 2))

        # every template at once, by the normal equations of c + b ln E + k m
        bb = base.T @ base  # (2, 2)
        bm = m @ base  # (templates, 2)
        normal = np.empty((len(self.names), 3, 3))
        normal[:, :2, :2] = bb
        normal[:, :2, 2] = bm
        normal[:, 2, :2] = bm
        normal[:, 2, 2] = np.einsum("ij,ij->i", m, m)
        rhs = np.empty((len(self.names), 3))
        rhs[:, :2] = base.T @ y
        rhs[:, 2] = m @ y
        try:
            solution = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            solution = np.stack(
                [np.linalg.lstsq(a, r, rcond=None)[0] for a, r in zip(normal, rhs)]
            )
        chi = float(y @ y) - np.einsum("ij,ij->i", solution, rhs)
        chi = np.where(solution[:, 2] < 0, floor, np.maximum(chi, 0.0))
        j = int(np.argmin(chi))
        return float(chi[j]), self.names[j], floor


def _inside(
    centres: np.ndarray,
    scales: np.ndarray,
    offsets: np.ndarray,
    used_flight_path: float,
) -> np.ndarray:
    """The bins whose recorded energy is in range on every trial axis.

    The recorded energy grows with the scale and with the offset, so the
    corners of the search are the extremes.
    """
    log_e = np.log(np.asarray(centres, dtype=float))
    inside = np.ones(log_e.size, dtype=bool)
    for s in (np.min(scales), np.max(scales)):
        for o in (np.min(offsets), np.max(offsets)):
            target = _log_recorded(centres, s, o, used_flight_path)
            inside &= (target >= log_e[0]) & (target <= log_e[-1])
    return inside


def scale_profile(
    spectrum: np.ndarray,
    error: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    scales: np.ndarray = DEFAULT_SCALES,
    time_offset: float = 0.0,
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH,
) -> tuple[np.ndarray, list[str]]:
    """How well a spectrum fits the candidates at each trial scale.

    At each scale the spectrum is moved to the trial energy axis and
    fitted in ln T, weighted by its uncertainty, by ``c + b ln E + k
    ln T_j`` for each template ``T_j``, with ``k >= 0``. Only the bins
    that stay inside the recorded range at every trial scale are used,
    so the profile compares like with like.

    Args:
        spectrum: The recorded transmission.
        error: Its uncertainty.
        centres: The bin centres, in meV.
        templates: The candidate transmissions on the true axis, by
            name. Several templates of one element (different
            thicknesses) are allowed.
        scales: The trial scales.
        time_offset: The time offset of every trial, in seconds.
        used_flight_path: The flight path the energies were converted
            with, in metres.

    Returns:
        The best chi-squared at each scale, and the template that gave
        it.

    Raises:
        ValueError: If there are no templates or too few usable bins.
    """
    offsets = np.array([time_offset])
    fit = _Fitter(
        spectrum,
        error,
        centres,
        templates,
        _inside(centres, scales, offsets, used_flight_path),
        used_flight_path,
    )
    found = [fit(s, time_offset) for s in scales]
    return np.array([f[0] for f in found]), [f[1] for f in found]


def _minimum(
    scales: np.ndarray, profile: np.ndarray, dof: float
) -> tuple[float, float]:
    """The minimum of a profile, refined by a parabola, and its uncertainty."""
    i = int(np.argmin(profile))
    if 0 < i < len(scales) - 1:
        y0, y1, y2 = profile[i - 1 : i + 2]
        h = scales[i + 1] - scales[i]
        curvature = (y0 - 2 * y1 + y2) / h**2
        if curvature > 0:
            shift = 0.5 * h * (y0 - y2) / (y0 - 2 * y1 + y2)
            # Delta chi2 = 1, inflated by the reduced chi-squared, since
            # the model never fits a real spectrum to the noise
            inflation = max(1.0, profile[i] / max(dof, 1.0))
            return float(scales[i] + shift), float(np.sqrt(2.0 * inflation / curvature))
    return float(scales[i]), float("nan")


def _local_scales(
    spectrum: np.ndarray,
    error: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    scales: np.ndarray,
    inside: np.ndarray,
    used_flight_path: float,
    n_bands: int,
    shape: np.ndarray,
) -> list[tuple[float, float, float]]:
    """The scale at which the dips of each energy band of a spectrum line up best.

    The usable bins are split into ``n_bands`` bands of about equal width in
    ln E, and each band is fitted on its own, with its own smooth part and
    best template of ``templates``. So that no dip is cut in two, each edge
    between bands is moved to where ``shape`` lets most through, within
    half a band of its place.

    Args:
        spectrum: The recorded transmission.
        error: Its uncertainty.
        centres: The bin centres, in meV.
        templates: The templates of the element that fits the whole
            spectrum best, at several thicknesses.
        scales: The trial scales.
        inside: The bins that may be used.
        used_flight_path: The flight path the energies were converted with.
        n_bands: The number of bands.
        shape: The template that fits the whole spectrum best.

    Returns:
        For each band whose dips are deep enough: the energy of its dips (in
        meV, weighted by the best template's optical depth), its scale and
        the scale's error.
    """
    log_e = np.log(centres)
    usable = np.flatnonzero(inside)
    if usable.size < 10:
        return []
    edges = np.linspace(log_e[usable[0]], log_e[usable[-1]], n_bands + 1)
    half = 0.5 * (edges[1] - edges[0])
    for k in range(1, n_bands):
        near = usable[np.abs(log_e[usable] - edges[k]) <= half]
        if near.size:
            edges[k] = log_e[near[int(np.argmax(shape[near]))]]
    found = []
    for low, high in pairwise(edges):
        band = inside & (log_e >= low) & (log_e <= high)
        if low > log_e[usable[0]]:
            band &= log_e > low  # the edge bin belongs to the band below
        if band.sum() < 10:
            continue
        fit = _Fitter(spectrum, error, centres, templates, band, used_flight_path)
        try:
            results = [fit(s) for s in scales]
        except ValueError:
            continue
        profile = np.array([r[0] for r in results])
        best = int(np.argmin(profile))
        chi, name, smooth = fit.fit(scales[best])
        if smooth - chi < MIN_BAND_DEPTH:
            continue  # no dips of its own
        scale, scale_error = _minimum(scales, profile - profile.min(), band.sum())
        if not np.isfinite(scale_error):
            continue  # the best scale is at the edge of the search
        depth = -np.log(np.clip(np.asarray(templates[name])[band], 1e-6, None))
        depth = depth - depth.min()
        if depth.sum() <= 0.0:
            continue
        energy = float(np.exp(np.sum(depth * log_e[band]) / depth.sum()))
        found.append((energy, scale, max(scale_error, scales[1] - scales[0])))
    return found


def _fit_offset(
    local: Sequence[tuple[float, float, float]], used_flight_path: float
) -> tuple[float, float] | None:
    r"""The time offset that best explains how the local scales vary with energy.

    Fits :math:`s(E) = s_0 / (1 - \delta v / L)^2` to the local scales.

    Returns:
        The offset and its error, in seconds (the error inflated by the
        reduced chi-squared), or None when the dips span less than a factor
        of two in energy.
    """
    if len(local) < 2:
        return None
    energies, found, errors = (np.array(column) for column in zip(*local))
    if energies.max() < 2.0 * energies.min():
        return None
    speeds = np.sqrt(energies / _HALF_MASS) * 1.0e-6  # m/us

    def residuals(p):
        scale, offset = p  # offset in us
        length = used_flight_path / np.sqrt(scale)
        return (scale / (1.0 - offset * speeds / length) ** 2 - found) / errors

    fit = least_squares(residuals, [float(np.median(found)), 0.0])
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac)
    dof = len(found) - 2
    inflation = max(1.0, 2.0 * fit.cost / dof) if dof > 0 else 1.0
    return float(fit.x[1]) * 1.0e-6, float(
        np.sqrt(covariance[1, 1] * inflation)
    ) * 1.0e-6


def estimate_scale(
    spectra: np.ndarray,
    errors: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    *,
    scales: np.ndarray = DEFAULT_SCALES,
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH,
    skip: Sequence[bool] | None = None,
    fit_time_offset: bool = False,
    n_bands: int = DEFAULT_BANDS,
    time_offset: float = 0.0,
) -> ScaleEstimate:
    """The energy scale and time offset shared by the sections of a run.

    Each section's profile is measured against its own best fit with no
    candidate at all, so a section that no candidate explains (open
    beam, or an element that is not a candidate) is nearly flat and
    hardly moves the sum.

    With ``fit_time_offset``, the element that fits each section best is
    found first, from its whole spectrum. Its spectrum is then split into
    ``n_bands`` bands about equal in ln E, and the scale at which each
    band's dips line up best with that element's templates is found on
    its own. An offset makes these local scales grow with the neutron
    speed, so the offset is fitted to them (:func:`recorded_energies`);
    each band is fitted on its own, so a poor fit of one dip moves only its
    own band's scale. The offset is left at 0 when the dips span less than
    a factor of two in energy. The scale is then found at that offset, from
    the whole spectra.

    Args:
        spectra: The sections' transmissions, one per row.
        errors: Their uncertainties.
        centres: The bin centres, in meV.
        templates: The candidate transmissions on the true axis.
        scales: The trial scales, evenly spaced.
        used_flight_path: The flight path the run was converted with.
        skip: Sections to leave out, e.g. the open beam.
        fit_time_offset: Whether to fit a time offset too.
        n_bands: The number of bands the offset is measured in.
        time_offset: The time offset, in seconds, when it is not fitted.

    Returns:
        The estimate.

    Raises:
        ValueError: If no section is left to fit.
    """
    spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
    errors = np.atleast_2d(np.asarray(errors, dtype=float))
    scales = np.asarray(scales, dtype=float)
    skip = (
        np.zeros(len(spectra), dtype=bool) if skip is None else np.asarray(skip, bool)
    )
    bound = (
        np.array([-MAX_TIME_OFFSET, MAX_TIME_OFFSET])
        if fit_time_offset
        else np.array([float(time_offset)])
    )
    inside = _inside(centres, scales, bound, used_flight_path)
    used = [i for i in range(len(spectra)) if not skip[i]]
    if not used:
        raise ValueError("There is no section to fit.")
    counts = {i: float(np.isfinite(spectra[i]).sum()) for i in used}
    dof = sum(counts.values())

    offset, offset_error = (0.0 if fit_time_offset else float(time_offset)), 0.0
    local = {}
    if fit_time_offset:
        for i in used:
            fit = _Fitter(
                spectra[i], errors[i], centres, templates, inside, used_flight_path
            )
            found = [fit(s) for s in scales]
            k = int(np.argmin([f[0] for f in found]))
            best = found[k][1]
            element = best.split("@")[0]
            own = {
                n: t
                for n, t in templates.items()
                if n == best or n.split("@")[0] == element and "@" in n
            }
            local[i] = _local_scales(
                spectra[i],
                errors[i],
                centres,
                own,
                scales,
                inside,
                used_flight_path,
                n_bands,
                np.asarray(templates[best], dtype=float),
            )
        found = _fit_offset(
            [point for points in local.values() for point in points], used_flight_path
        )
        if found is not None:
            offset = float(np.clip(found[0], -MAX_TIME_OFFSET, MAX_TIME_OFFSET))
            offset_error = found[1]

    total = np.zeros(scales.size)
    sections = []
    for i in used:
        fit = _Fitter(
            spectra[i], errors[i], centres, templates, inside, used_flight_path
        )
        found = [fit(s, offset) for s in scales]
        profile = np.array([f[0] for f in found])
        total += profile - profile.max()
        own, own_error = _minimum(scales, profile, counts[i])
        j = int(np.argmin(profile))
        sections.append(
            {
                "section": i,
                "scale": round(own, 5),
                "error": round(own_error, 5),
                "template": found[j][1],
                "depth": round(float(profile.max() - profile.min()), 1),
            }
        )
        if i in local:
            # (energy of its dips in eV, scale) of each band
            sections[-1]["local_scales"] = [
                (round(e / 1000.0, 3), round(s, 5)) for e, s, _ in local[i]
            ]
    scale, error = _minimum(scales, total - total.min(), dof)
    # The counts make the statistical error tiny; the sections of one run
    # disagree by more than that, so their scatter is the honest error.
    own = [s["scale"] for s in sections]
    if len(own) > 1:
        error = max(error, float(np.std(own, ddof=1)))
    return ScaleEstimate(
        scale=scale,
        error=error,
        flight_path=flight_path(scale, used_flight_path),
        sections=sections,
        scales=scales,
        profile=total - total.min(),
        time_offset=offset,
        time_offset_error=offset_error,
    )


def element_templates(generator, symbols: Sequence[str], n_densities: int = 4) -> dict:
    """ENDF transmissions of each element at a few thicknesses it can be seen at.

    A single thickness would fit badly where the dips of the sample are
    black and the template's are not, or the other way round.

    Args:
        generator: A :class:`~nrti_analysis.analysis.synthesize.SyntheticGenerator`.
        symbols: The candidate elements.
        n_densities: How many thicknesses of each.

    Returns:
        The transmissions on the generator's grid, keyed ``'Au@1e-03'``.
    """
    templates = {}
    for symbol in symbols:
        found = generator.visible_density_range(symbol)
        if found is None:
            continue
        for density in np.geomspace(found[0] * 3.0, found[1], n_densities):
            templates[f"{symbol}@{density:.0e}"] = generator.transmission(
                [symbol], [density]
            )
    return templates


def candidate_templates(
    x_bins: np.ndarray,
    candidates: Sequence[str] | None = None,
    *,
    instrument: str | Instrument | None = None,
    flight_path: float | None = None,
    flux: np.ndarray | None = None,
) -> tuple[dict, object]:
    """The templates of the candidates on a run's energy bins, from ENDF alone.

    Args:
        x_bins: The edges of the run's energy bins, in meV.
        candidates: The elements to make templates for. By default every
            element that could be seen in the energies the bins cover
            (:func:`~nrti_analysis.analysis.candidates.candidates_for`).
        instrument: The instrument whose resolution the templates have. By
            default :data:`nrti_analysis.instrument.DEFAULT`.
        flight_path: The flight path the run's energies were converted
            with, in metres. By default the instrument's.
        flux: The counts of the run's empty run in each bin. They give the
            shape of the flux, which decides which elements could be seen
            and at what thicknesses. By default the instrument's flux.

    Returns:
        The templates, and the generator they came from.
    """
    from nrti_analysis.analysis.synthesize import SyntheticGenerator

    instrument = get_instrument(instrument)
    if candidates is None:
        candidates = candidates_for(x_bins, flux=flux)
    generator = SyntheticGenerator.from_grid(
        x_bins,
        candidates,
        instrument=instrument,
        flight_path=flight_path,
        flux=instrument.flux if flux is None else flux,
    )
    return element_templates(generator, list(candidates)), generator


class GridTemplates:
    """The candidate templates of each run, built once per kind of run.

    Runs binned the same way, from the same instrument and flight path and
    with the same candidates, share their templates, so a command given
    several segmentations builds them only as often as it needs to.

    Args:
        candidates: The elements, or None for every element that could be
            seen in each run.
        extra: Elements added to the candidates of every run.
    """

    def __init__(
        self, candidates: Sequence[str] | None = None, extra: Sequence[str] = ()
    ):
        self.candidates = None if candidates is None else list(candidates)
        self.extra = list(extra)
        self._built: dict[tuple, tuple[dict, object]] = {}

    def __call__(
        self,
        x_bins: np.ndarray,
        *,
        instrument: str | Instrument | None = None,
        flight_path: float | None = None,
        flux: np.ndarray | None = None,
    ) -> tuple[dict, object]:
        """The templates and the generator of a run.

        Args:
            x_bins: The edges of the run's energy bins, in meV.
            instrument: As in :func:`candidate_templates`.
            flight_path: As in :func:`candidate_templates`.
            flux: As in :func:`candidate_templates`. It chooses the
                candidates; the thicknesses of the templates follow the
                instrument's flux, so runs can share them.
        """
        edges = np.ascontiguousarray(x_bins, dtype=float)
        instrument = get_instrument(instrument)
        flight_path = flight_path or instrument.flight_path
        candidates = (
            candidates_for(edges, flux=flux)
            if self.candidates is None
            else self.candidates
        )
        candidates = list(dict.fromkeys(candidates + self.extra))
        key = (edges.tobytes(), instrument, round(flight_path, 4), tuple(candidates))
        if key not in self._built:
            self._built[key] = candidate_templates(
                edges, candidates, instrument=instrument, flight_path=flight_path
            )
        return self._built[key]

    def of_segmentation(self, source) -> tuple[dict, object]:
        """The templates and the generator of a saved segmentation's run."""
        from nrti_analysis.analysis.segmentation import load_sections

        return self(
            load_sections(source)["x_bins"],
            instrument=run_instrument(source),
            flight_path=used_flight_path_of(source),
            flux=run_flux(source),
        )


def segmentation_scale(
    source,
    templates: Mapping[str, np.ndarray],
    *,
    flight_path_range: tuple[float, float] | None = None,
    used_flight_path: float = DEFAULT_USED_FLIGHT_PATH,
    fit_time_offset: bool = False,
    time_offset: float | None = None,
) -> ScaleEstimate:
    """The energy scale (and time offset) of a segmentation's run, from its sections' dips.

    Args:
        source: The ``.npz`` file written by ``save_segmentation``, or the
            arrays of ``segmentation_arrays``.
        templates: The candidate transmissions on the true axis
            (:func:`candidate_templates`).
        flight_path_range: The plausible true flight paths, in metres. By
            default the scales of :data:`DEFAULT_SCALES` are tried.
        used_flight_path: The flight path the run was converted with.
        fit_time_offset: Whether to fit a time offset too.
        time_offset: The time offset, in seconds, when it is not fitted. By
            default the one the segmentation holds (:func:`time_offset_of`).

    Returns:
        The estimate. The open-beam sections are left out.

    Raises:
        KeyError: If the segmentation has no uncertainties or bin edges.
        ValueError: If no section is left to fit.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(source)
    for required in ("spectra_uncertainties", "x_bins"):
        if required not in data:
            raise KeyError(f"The segmentation has no {required!r}.")
    edges = np.asarray(data["x_bins"], dtype=float)
    return estimate_scale(
        np.asarray(data["spectra_samples"], dtype=float),
        np.asarray(data["spectra_uncertainties"], dtype=float),
        np.sqrt(edges[1:] * edges[:-1]),
        templates,
        scales=trial_scales(used_flight_path, flight_path_range),
        used_flight_path=used_flight_path,
        skip=np.asarray(data["open_beam"], dtype=bool),
        fit_time_offset=fit_time_offset,
        time_offset=time_offset_of(data) if time_offset is None else time_offset,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Estimate the energy scale of one or more segmentations."""
    parser = argparse.ArgumentParser(
        description="Find a run's energy scale (its true flight path) "
        "from its resonances.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--segmentation", required=True, nargs="+", type=Path)
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="The elements whose dips the runs are lined up with (default: every "
        "element that could be seen in the run's energy range).",
    )
    parser.add_argument(
        "--flight-path-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="The plausible true flight paths, in metres. Without it, any flight "
        "path that moves the energies by up to 6 %% is tried.",
    )
    parser.add_argument(
        "--used-flight-path",
        type=float,
        default=None,
        help="The flight path the runs were converted to energy with, in metres "
        "(default: the one saved with each segmentation).",
    )
    parser.add_argument(
        "--time-offset",
        action="store_true",
        help="Fit a time offset with the energy scale.",
    )
    args = parser.parse_args(argv)

    templates_of = GridTemplates(args.candidates)

    for path in args.segmentation:
        used = args.used_flight_path or used_flight_path_of(path)
        scales = trial_scales(used, args.flight_path_range)
        with np.load(path) as data:
            spectra = np.asarray(data["spectra_samples"], dtype=float)
            errors = np.asarray(data["spectra_uncertainties"], dtype=float)
            open_beam = np.asarray(data["open_beam"], dtype=bool)
        try:
            templates, generator = templates_of.of_segmentation(path)
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: could not build the templates: {exc}", file=sys.stderr)
            return 2
        try:
            estimate = estimate_scale(
                spectra,
                errors,
                1000.0 * generator.centres,
                templates,
                scales=scales,
                used_flight_path=used,
                skip=open_beam,
                fit_time_offset=args.time_offset,
            )
        except ValueError as exc:
            print(f"Error: {path}: {exc}", file=sys.stderr)
            return 1
        print(
            f"\n{path.name}: scale {estimate.scale:.4f} ± {estimate.error:.4f}, "
            f"flight path {estimate.flight_path:.3f} m, time offset "
            f"{estimate.time_offset * 1e6:+.2f} ± {estimate.time_offset_error * 1e6:.2f} us"
        )
        for s in estimate.sections:
            print(
                f"  section {s['section']}: {s['scale']:.4f} ± {s['error']:.4f} "
                f"({s['template']}, chi2 range {s['depth']})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
