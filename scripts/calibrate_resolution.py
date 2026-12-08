"""Calibrate the energy resolution of the nGEM from the gold standard.

The gold sample is a sharp absorber whose resonances are well known, so
the width of the dips in the measured spectrum is the width of the
instrument's resolution convolved with the intrinsic width of the
resonance. Comparing the two gives the resolution directly, without
relying on the geometry of the instrument.

The runs analysed are ``Gold_Id`` (26226) and the empty beam run taken
before it (26225), both converted to energy at L2 = 0.63 m.

The probe is the 60.2914 eV resonance of gold-197. It is the right one
to use, because it is both strong and sharp: its cross-section is 28 %
of the largest value in the range, and its intrinsic width is 0.31 %,
which is narrow enough for the resolution to dominate the measured
width. The 4.900 eV resonance, which is much stronger, is useless for
this, because its intrinsic width is 2.8 % and it saturates.

The result that matters is the TOTAL width of the resolution at that
energy, measured as a single Gaussian. That does not depend on how the
resolution is split up. The split into the time-of-flight binning, the
moderator pulse, the analysis grid and the detector is reported as
well, but with a single probe it is not unique, because the width of
the bin and the width of the detector trade against each other. The
width of the bin is known from the acquisition, so it is held fixed and
the detector takes what is left.

Every pixel that looks through the gold is fitted on its own, with its
own amount of material and its own overall brightness, and the
resolution is the one that minimises the total chi-squared. Fitting the
pixels separately is what makes the method work: the sample has a
range of thicknesses across the beam, and a single fit to the average
of pixels of different thicknesses has no consistent meaning.

The fit for one pixel has only two free parameters, so it is done with
a grid search and a local refinement rather than with a general
optimiser. That makes it possible to fit every pixel at once, which is
what keeps the whole scan quick.

The model is the forward model of :mod:`nrti_analysis.analysis.forward_model`:
the cross-section is Doppler-broadened, put through the transmission
law, and the resolution of the instrument is applied to the
transmission. An earlier version of this script smoothed the
cross-section with the resolution before the transmission law, which
is wrong for a foil this thick, and it reported a detector width of
0.674 %.

Run it with:

    python scripts/calibrate_resolution.py
"""

import json
import os

import numpy as np

from nrti_analysis.analysis.fit_endf import (
    DEFAULT_FLIGHT_PATH,
    DEFAULT_MODERATOR_PULSE,
    DEFAULT_SAMPLE_TEMPERATURE,
    DEFAULT_TIME_BIN,
    _doppler_resolution,
    _rebin_resolution,
)
from nrti_analysis.analysis.forward_model import (
    doppler_broaden,
    instrument_resolution,
    resolve_transmission,
)
from nrti_analysis.endf_data.templates import build_fine_templates

EXAMPLE_DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "example-data",
)
CACHE = os.path.join(EXAMPLE_DATA, "_cache.npz")
OUTPUT = os.path.join(EXAMPLE_DATA, "_resolution.json")

# The gold-197 resonances that are used as the probes, and the energy
# range that is fitted around each of them.
#
# There is only one usable probe in this data, and that is a property
# of the sample rather than of the method. The 60.2914 eV resonance of
# gold-197 is strong and sharp, and its intrinsic width is 0.31 %, so
# the resolution of the instrument dominates its measured width.
#
# The other resonances of gold cannot be used:
#
# - The 4.8997 eV resonance is far stronger, but it saturates. The dip
#   it makes has a flat bottom, and a flat bottom carries no
#   information about the width of the broadening.
# - The 58.0780 eV resonance overlaps the 60.2914 eV one, because the
#   resolution is wider than the distance between them.
# - The 451.1114 eV resonance is sharp, but the data hold only
#   seventeen counts per pixel at that energy and the dip it makes is a
#   fraction of a percent, so it is lost in the noise.
#
# One probe is enough to measure the total width at that energy, but
# it cannot separate a constant term from a different coefficient of
# the square root of the energy, because both give the same width at
# one energy. The split is therefore taken from the geometry of the
# instrument instead: the time-of-flight binning and the width of the
# moderator pulse are known, and what is left over is the detector.
PROBES = ((60.2914, 55.0, 66.0),)

# The neutron constants, for the flight time.
NEUTRON_MASS = 1.67492749804e-27
JOULES_PER_EV = 1.602176634e-19

# The densities that the per-pixel fit searches, in units of one over
# the largest cross-section of gold. The grid is fine enough for a
# parabola through the best point and its neighbours to find the
# minimum; the brightness is solved for exactly at each density.
DENSITY_GRID = np.geomspace(1.0e-4, 30.0, 321)

# How far beyond the fitted windows the fine grid is kept, as a
# fraction of the energy, so that the resolution sees the real
# cross-section at the edges of the windows.
FINE_MARGIN = 0.08


def load_cache():
    """Load the cached sample and empty-beam arrays."""
    with np.load(CACHE) as data:
        x = data["x"]
        gold = data["gold"]
        empty = data["empty"]
    centres = np.sqrt(x[:-1] * x[1:]) / 1000.0
    return centres, gold, empty


def flight_time(energies, flight_path=DEFAULT_FLIGHT_PATH):
    """The flight time of a neutron at each energy, in seconds."""
    speed = np.sqrt(2.0 * energies * JOULES_PER_EV / NEUTRON_MASS)
    return flight_path / speed


def tof_sigma(
    energies,
    time_bin,
    flight_path=DEFAULT_FLIGHT_PATH,
    moderator_pulse=DEFAULT_MODERATOR_PULSE,
):
    """The equivalent Gaussian width of the time-of-flight binning.

    A time-of-flight bin is a uniform interval, so the Gaussian of the
    same standard deviation is narrower by the square root of twelve.
    The width of the initial neutron pulse is already a spread of
    arrival times, so it is used as it is, and it is added to the
    binning in quadrature because the two are independent time
    uncertainties.
    """
    times = flight_time(energies, flight_path)
    binning = 2.0 * time_bin / times / np.sqrt(12.0)
    if moderator_pulse <= 0.0:
        return binning
    pulse = 2.0 * moderator_pulse / times
    return np.sqrt(binning**2 + pulse**2)


def select_pixels(gold, empty, centres):
    """Find the pixels that look through the gold.

    The sample is found from the 4.900 eV resonance, which is by far
    the strongest one and so shows up in every pixel that looks through
    the sample. The pixels that are saturated are left out, because the
    bottom of a saturated dip carries no information about the amount
    of material.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = gold / empty
    low = np.searchsorted(centres, 4.80)
    high = np.searchsorted(centres, 5.10)
    reference = np.searchsorted(centres, 6.0)
    with np.errstate(invalid="ignore"):
        depth = 1.0 - np.nanmin(ratio[:, low:high], axis=1) / np.nanmedian(
            ratio[:, reference : reference + 20], axis=1
        )
    depth = np.nan_to_num(depth, nan=0.0)

    # The pixels with enough counts in the empty run to give a useful
    # transmission.
    good_counts = (empty > 20).mean(axis=1) > 0.85
    selected = good_counts & (depth > 0.15) & (depth < 0.95)
    return selected


def build_table(
    fine_energies,
    cross_section,
    scale,
    measurement_energies,
    resolution,
    densities=DENSITY_GRID,
):
    """The model transmission of the probe for every density of the grid.

    The model is the forward model of
    :mod:`nrti_analysis.analysis.forward_model`: the Doppler-broadened
    cross-section goes into the transmission law on the fine grid, and
    the resolution of the instrument is applied to the transmission
    that comes out. Smoothing the cross-section first, as an earlier
    version of this script did, makes the dips of a thick foil far too
    deep, and the fit then makes up for it with a wider resolution and
    a thinner foil.

    Parameters
    ----------
    fine_energies: The energies of the fine grid, in eV.
    cross_section: The Doppler-broadened cross-section on the fine
        grid, in barns.
    scale: The cross-section the densities are measured against, so
        that a density of one is an optical depth of one at that
        cross-section.
    measurement_energies: The centres of the measurement bins, in eV.
    resolution: The relative Gaussian width of the instrument on the
        fine grid.
    densities: The densities of the table, in units of ``1 / scale``.

    Returns:
        The transmissions, one row per density.
    """
    depths = np.outer(densities, np.asarray(cross_section) / scale)
    return resolve_transmission(
        np.exp(-depths), fine_energies, resolution, measurement_energies
    )


def instrument_widths(fine_energies, detector_sigma, time_bin, total_only=False):
    """The relative width of the instrument at every energy of the fine grid.

    When ``total_only`` is set, the instrument is a single Gaussian of
    the given width and nothing else. That measures the total width of
    the instrument at the probe, without assuming how it is split up.
    """
    if total_only:
        return np.full(fine_energies.size, float(detector_sigma))
    return instrument_resolution(
        fine_energies,
        detector_width=detector_sigma,
        time_bin=time_bin,
    )


def fit_pixels(table, transmissions, uncertainties, densities=DENSITY_GRID):
    """Fit the amount of gold and the brightness of every pixel.

    The model is the resolved transmission with an overall brightness in
    front of it, and the two free parameters are the areal density of
    the gold and that brightness. For a given density the best
    brightness is a weighted linear least-squares solution, so only the
    density is searched: the chi-squared is evaluated on the grid of
    the table and the minimum is refined with a parabola through the
    best point and its neighbours. Every pixel is fitted at the same
    time.

    Parameters
    ----------
    table: The model transmission for each density of the grid, one row
        per density.
    transmissions: The measured transmission of each pixel.
    uncertainties: The Poisson uncertainty of each pixel.
    densities: The densities of the rows of the table.

    Returns:
        The chi-squared of each pixel, its areal density and its
        brightness.
    """
    weights = 1.0 / uncertainties**2
    # the sums of the weighted normal equations, one per pixel and density
    cross = (weights * transmissions) @ table.T
    norm = weights @ (table**2).T
    data = np.sum(weights * transmissions**2, axis=1)
    amplitude = cross / np.maximum(norm, 1.0e-300)
    chi = data[:, None] - cross * amplitude

    count = densities.size
    best = np.argmin(chi, axis=1)
    inner = np.clip(best, 1, count - 2)
    rows = np.arange(chi.shape[0])
    left = chi[rows, inner - 1]
    centre = chi[rows, inner]
    right = chi[rows, inner + 1]
    curvature = left - 2.0 * centre + right
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = np.where(curvature > 0.0, 0.5 * (left - right) / curvature, 0.0)
    offset = np.clip(offset, -1.0, 1.0)
    # at the edge of the grid the best point is kept as it is
    at_edge = best != inner
    offset[at_edge] = 0.0
    position = np.where(at_edge, best, inner + offset)

    log_densities = np.log(densities)
    best_density = np.exp(np.interp(position, np.arange(count), log_densities))
    neighbour = np.clip(np.where(offset >= 0.0, inner + 1, inner - 1), 0, count - 1)
    best_amplitude = np.where(
        at_edge,
        amplitude[rows, best],
        amplitude[rows, inner]
        + np.abs(offset) * (amplitude[rows, neighbour] - amplitude[rows, inner]),
    )
    best_chi = np.where(
        at_edge,
        chi[rows, best],
        centre - 0.25 * (left - right) * offset,
    )
    return best_chi, best_density, best_amplitude


def main() -> int:
    centres, gold, empty = load_cache()
    selected = select_pixels(gold, empty, centres)
    print(f"pixels through the gold: {int(selected.sum())}")

    sample_counts = gold[selected]
    empty_counts = empty[selected]
    transmissions = sample_counts / np.maximum(empty_counts, 1e-12)
    uncertainties = np.sqrt(
        (1.0 + sample_counts) / np.maximum(empty_counts, 1e-12) ** 2
    )

    templates = build_fine_templates(["Au"], centres, refinement=60)
    all_energies = np.asarray(templates.energies, dtype=float)
    raw = np.asarray(templates["Au"].cross_section, dtype=float)
    scale = float(raw.max())

    # The physics is done on the part of the fine grid around the
    # probes, with a margin wide enough for the resolution, which keeps
    # the many evaluations of the model cheap.
    low_edge = min(low for _energy, low, _high in PROBES) * (1.0 - FINE_MARGIN)
    high_edge = max(high for _energy, _low, high in PROBES) * (1.0 + FINE_MARGIN)
    keep = (all_energies >= low_edge) & (all_energies <= high_edge)
    fine_energies = all_energies[keep]
    cross_section = doppler_broaden(
        raw, all_energies, 197.0, DEFAULT_SAMPLE_TEMPERATURE
    )[keep]

    # The window around each probe.
    windows = []
    for energy, low_e, high_e in PROBES:
        low = np.searchsorted(centres, low_e)
        high = np.searchsorted(centres, high_e)
        windows.append((energy, slice(low, high)))
        print(f"probe: the gold resonance at {energy} eV, {high - low} bins")

    results = []

    def evaluate(label, **kwargs):
        """Fit every probe with one resolution model and add up the chi2."""
        widths = instrument_widths(fine_energies, **kwargs)
        table = build_table(fine_energies, cross_section, scale, centres, widths)
        total_chi = 0.0
        total_dof = 0
        densities = []
        amplitudes = []
        for _energy, window in windows:
            chi, density, amplitude = fit_pixels(
                table[:, window],
                transmissions[:, window],
                uncertainties[:, window],
            )
            total_chi += float(np.sum(chi))
            # Each pixel contributes one data point per bin, and two
            # free parameters, so the number of degrees of freedom is
            # the number of points less twice the number of pixels.
            n_points = int(chi.size) * int(transmissions[:, window].shape[1])
            total_dof += n_points - 2 * int(chi.size)
            densities.append(float(np.median(density)))
            amplitudes.append(float(np.median(amplitude)))
        entry = {
            "model": label,
            "chi_squared": total_chi,
            "chi_squared_per_dof": total_chi / total_dof,
            "median_areal_density": float(np.mean(densities)),
            "median_amplitude": float(np.mean(amplitudes)),
            "per_probe_areal_density": densities,
        }
        entry.update(kwargs)
        results.append(entry)
        return entry

    print("\n=== the total width of the instrument, measured directly ===")
    print(" This is the width of a single Gaussian applied to the")
    print(" transmission. The Doppler broadening of the foil is applied to")
    print(" the cross-section and is not part of it.")
    print(" width%   chi2/dof   median N.t   median amp")
    best_total = None
    for width in np.arange(0.0005, 0.0205, 0.00025):
        entry = evaluate(
            "total", detector_sigma=float(width), time_bin=0.0, total_only=True
        )
        if best_total is None or entry["chi_squared"] < best_total["chi_squared"]:
            best_total = entry
        if abs(round(width / 0.002) * 0.002 - width) < 1.0e-9:
            print(
                f" {100 * width:6.2f}  {entry['chi_squared_per_dof']:9.4f}"
                f"  {entry['median_areal_density']:11.5f}"
                f"  {entry['median_amplitude']:10.4f}"
            )
    print(
        f" best total width: {100 * best_total['detector_sigma']:.3f} %"
        f"  chi2/dof={best_total['chi_squared_per_dof']:.4f}"
    )

    # The width of the time-of-flight bin is known from the acquisition:
    # the data were binned at 1 us. With a single probe the bin width
    # and the width of the detector are degenerate, so the bin width is
    # held at its measured value, and only the width of the detector is
    # fitted.
    print(
        f"\n=== the detector width, with the binning held at"
        f" {1.0e6 * DEFAULT_TIME_BIN:.0f} us ==="
    )
    print(" det%    chi2/dof   median N.t   median amp")
    best_detector = None
    for detector in np.arange(0.0, 0.0151, 0.00025):
        entry = evaluate(
            "tof+detector",
            detector_sigma=float(detector),
            time_bin=DEFAULT_TIME_BIN,
        )
        if best_detector is None or entry["chi_squared"] < best_detector["chi_squared"]:
            best_detector = entry
        if abs(round(detector / 0.002) * 0.002 - detector) < 1.0e-9:
            print(
                f" {100 * detector:5.3f}  {entry['chi_squared_per_dof']:9.4f}"
                f"  {entry['median_areal_density']:11.5f}"
                f"  {entry['median_amplitude']:10.4f}"
            )
    print(
        f" best detector width: {100 * best_detector['detector_sigma']:.3f} %"
        f"  chi2/dof={best_detector['chi_squared_per_dof']:.4f}"
    )

    results.sort(key=lambda entry: entry["chi_squared"])
    print("\n=== the best models ===")
    for entry in results[:8]:
        print(" ", entry)

    # The headline number is the total width of the instrument at the
    # probe, measured directly as a single Gaussian. The split into the
    # known terms and the detector is worked out from it: the widths of
    # the time-of-flight bin, the moderator pulse and the analysis grid
    # are known, so the detector takes what is left over.
    total = float(best_total["detector_sigma"])
    rebin = _rebin_resolution()
    energy = PROBES[0][0]
    tof = tof_sigma(np.array([energy]), DEFAULT_TIME_BIN, moderator_pulse=0.0)[0]
    pulse = tof_sigma(np.array([energy]), 0.0, moderator_pulse=DEFAULT_MODERATOR_PULSE)[
        0
    ]
    doppler = float(
        _doppler_resolution(np.array([energy]), 197, DEFAULT_SAMPLE_TEMPERATURE)[0]
    )
    remainder = total**2 - tof**2 - pulse**2 - rebin**2
    detector = float(np.sqrt(remainder)) if remainder > 0.0 else 0.0
    if remainder <= 0.0:
        print(
            "\nThe measured total width is no larger than the known terms, "
            "so there is no room for a detector term."
        )

    print("\n=== the resolution at the probe ===")
    print(
        f"  {'E (eV)':>9s} {'total':>9s} {'tof':>8s} {'pulse':>8s}"
        f" {'rebin':>8s} {'detector':>9s} {'doppler*':>9s}"
    )
    print(
        f"  {energy:9.3f} {100 * total:8.3f} % {100 * tof:7.3f} %"
        f" {100 * pulse:7.3f} % {100 * rebin:7.3f} % {100 * detector:8.3f} %"
        f" {100 * doppler:8.3f} %"
    )
    print("  * on the cross-section, not part of the total")
    print(
        f"  the fitted detector width with the binning held fixed is"
        f" {100 * best_detector['detector_sigma']:.3f} %"
    )

    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": (
                    "resolution applied to the transmission; Doppler "
                    "broadening applied to the cross-section"
                ),
                "probes_eV": [energy for energy, _low, _high in PROBES],
                "pixels": int(selected.sum()),
                "fit_ranges_eV": [[low, high] for _energy, low, high in PROBES],
                "total_instrument_relative_width": total,
                "detector_relative_width": detector,
                "detector_relative_width_fitted": float(
                    best_detector["detector_sigma"]
                ),
                "tof_relative_width": float(tof),
                "moderator_pulse_relative_width": float(pulse),
                "moderator_pulse_seconds": DEFAULT_MODERATOR_PULSE,
                "doppler_relative_width": doppler,
                "sample_temperature_kelvin": DEFAULT_SAMPLE_TEMPERATURE,
                "rebin_relative_width": float(rebin),
                "best_total": best_total,
                "best_detector": best_detector,
                "results": results,
            },
            handle,
            indent=2,
        )
    print(f"\nwrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
