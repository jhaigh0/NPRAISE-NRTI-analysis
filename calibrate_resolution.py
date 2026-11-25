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

Run it with:

    python calibrate_resolution.py
"""

import json
import os

import numpy as np

from data_manipulation.fit_endf import (
    DEFAULT_FLIGHT_PATH,
    DEFAULT_MODERATOR_PULSE,
    DEFAULT_REBIN_WIDTH,
    DEFAULT_SAMPLE_TEMPERATURE,
    DEFAULT_TIME_BIN,
    _broaden_with_sigmas,
    _doppler_resolution,
    _rebin_resolution,
)
from endf_database_util.templates import build_fine_templates

EXAMPLE_DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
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

# The grids that the per-pixel fit searches.
DENSITY_GRID = np.geomspace(1.0e-4, 3.0, 90)
AMPLITUDE_GRID = np.linspace(0.80, 1.20, 41)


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


def build_design(
    fine_energies,
    raw,
    scale,
    measurement_energies,
    log_step,
    detector_sigma,
    time_bin,
    rebin_width=DEFAULT_REBIN_WIDTH,
    moderator_pulse=DEFAULT_MODERATOR_PULSE,
    doppler_mass=197,
    temperature=DEFAULT_SAMPLE_TEMPERATURE,
    total_only=False,
):
    """The broadened template, sampled onto the measurement grid.

    The resolution is the sum of four contributions, added in
    quadrature: the width of the time-of-flight binning, the width of
    the initial neutron pulse, the width of the analysis grid, and the
    resolution of the detector.

    The Doppler broadening of the gold foil is added on top of those.
    It is not part of the template, because the templates are
    reconstructed from the resolved resonance parameters of the ENDF
    evaluation, which are given at zero kelvin.

    When ``total_only`` is set, the template is broadened by a single
    Gaussian of the given width and nothing else. That measures the
    total width of the measured feature, which is what the resolution
    has to add up to, without assuming how it is split up.
    """
    if total_only:
        sigma = np.full(fine_energies.size, float(detector_sigma))
        broadened = _broaden_with_sigmas(raw, sigma, log_step)
        return np.interp(measurement_energies, fine_energies, broadened) / scale

    known = _rebin_resolution(rebin_width)
    if time_bin > 0.0:
        tof = tof_sigma(fine_energies, time_bin, moderator_pulse=moderator_pulse)
        known = np.sqrt(known**2 + tof**2)
    sigma = np.sqrt(detector_sigma**2 + known**2)
    if np.isscalar(sigma):
        sigma = np.full(fine_energies.size, float(sigma))
    if doppler_mass:
        doppler = _doppler_resolution(fine_energies, doppler_mass, temperature)
        sigma = np.sqrt(sigma**2 + doppler**2)
    broadened = _broaden_with_sigmas(raw, sigma, log_step)
    return np.interp(measurement_energies, fine_energies, broadened) / scale


def fit_pixels(design, transmissions, uncertainties):
    """Fit the amount of gold and the brightness of every pixel.

    The model is the transmission law with an overall brightness in
    front of it, and the two free parameters are the areal density of
    the gold and that brightness. The chi-squared is evaluated on a
    grid of both, and the best point is then refined locally. Every
    pixel is fitted at the same time.

    Parameters
    ----------
    design: The broadened template on the measurement grid.
    transmissions: The measured transmission of each pixel.
    uncertainties: The Poisson uncertainty of each pixel.

    Returns:
        The chi-squared of each pixel, its areal density and its
        brightness.
    """
    n_pixels = transmissions.shape[0]
    best_chi = np.full(n_pixels, np.inf)
    best_density = np.zeros(n_pixels)
    best_amplitude = np.zeros(n_pixels)

    for density in DENSITY_GRID:
        base = np.exp(-density * design)
        for amplitude in AMPLITUDE_GRID:
            residual = (amplitude * base[None, :] - transmissions) / uncertainties
            chi = np.sum(residual**2, axis=1)
            better = chi < best_chi
            best_chi[better] = chi[better]
            best_density[better] = density
            best_amplitude[better] = amplitude

    # Refine around the best grid point of each pixel.
    density_step = float(np.log(DENSITY_GRID[1] / DENSITY_GRID[0]))
    amplitude_step = float(AMPLITUDE_GRID[1] - AMPLITUDE_GRID[0])
    for _ in range(4):
        improved = np.zeros(n_pixels, dtype=bool)
        for offset in np.linspace(-density_step, density_step, 9):
            density = best_density * np.exp(offset)
            for shift in np.linspace(-amplitude_step, amplitude_step, 9):
                amplitude = best_amplitude + shift
                model = amplitude[:, None] * np.exp(-density[:, None] * design[None, :])
                residual = (model - transmissions) / uncertainties
                chi = np.sum(residual**2, axis=1)
                better = chi < best_chi
                best_chi[better] = chi[better]
                best_density[better] = density[better]
                best_amplitude[better] = amplitude[better]
                improved |= better
        if not improved.any():
            break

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
    fine_energies = templates.energies
    log_step = float(np.log(fine_energies[1]) - np.log(fine_energies[0]))
    raw = np.asarray(templates["Au"].cross_section, dtype=float)
    scale = float(raw.max())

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
        design = build_design(
            fine_energies,
            raw,
            scale,
            centres,
            log_step,
            **kwargs,
        )
        total_chi = 0.0
        total_dof = 0
        densities = []
        amplitudes = []
        for _energy, window in windows:
            chi, density, amplitude = fit_pixels(
                design[window],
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

    print("\n=== the total width, measured directly ===")
    print(" This is the width of a single Gaussian, with no other terms.")
    print(" It is the quantity that the fit actually needs.")
    print(" width%   chi2/dof   median N.t   median amp")
    best_total = None
    for width in np.arange(0.0, 0.0205, 0.0005):
        entry = evaluate("total", detector_sigma=width, time_bin=0.0, total_only=True)
        if best_total is None or entry["chi_squared"] < best_total["chi_squared"]:
            best_total = entry
        if abs(width % 0.002) < 1.0e-9:
            print(
                f" {100 * width:6.2f}  {entry['chi_squared_per_dof']:9.4f}"
                f"  {entry['median_areal_density']:11.5f}"
                f"  {entry['median_amplitude']:10.4f}"
            )
    print(
        f" best total width: {100 * best_total['detector_sigma']:.3f} %"
        f"  chi2/dof={best_total['chi_squared_per_dof']:.4f}"
    )

    print("\n=== the time-of-flight binning plus a detector resolution ===")
    print(" dt(us)  det%   chi2/dof   median N.t   median amp")
    for time_bin in (1.0e-6, 2.0e-6, 5.0e-6):
        for detector in (0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012):
            entry = evaluate(
                "tof+detector",
                detector_sigma=detector,
                time_bin=time_bin,
            )
            print(
                f" {1.0e6 * time_bin:6.1f} {100 * detector:5.2f}"
                f"  {entry['chi_squared_per_dof']:9.4f}"
                f"  {entry['median_areal_density']:11.5f}"
                f"  {entry['median_amplitude']:10.4f}"
            )

    # The width of the time-of-flight bin is known from the acquisition:
    # the data were binned at 1 us. The scan above is only a check that
    # this is the right value, because with a single probe the bin width
    # and the width of the detector are degenerate, and the fit will
    # happily trade one against the other. The bin width is therefore
    # held at its measured value, and only the width of the detector is
    # fitted.
    print(
        f"\n=== the detector width, with the binning held at"
        f" {1.0e6 * DEFAULT_TIME_BIN:.0f} us ==="
    )
    best_detector = None
    for detector in np.arange(0.0, 0.0151, 0.00025):
        entry = evaluate(
            "tof+detector",
            detector_sigma=float(detector),
            time_bin=DEFAULT_TIME_BIN,
        )
        results.append(entry)
        if best_detector is None or entry["chi_squared"] < best_detector["chi_squared"]:
            best_detector = entry
        if detector % 0.002 == 0.0:
            print(
                f" {100 * detector:5.3f}  {entry['chi_squared_per_dof']:9.4f}"
                f"  {entry['median_areal_density']:11.5f}"
                f"  {entry['median_amplitude']:10.4f}"
            )
    print(
        f" best detector width: {100 * best_detector['detector_sigma']:.3f} %"
        f"  chi2/dof={best_detector['chi_squared_per_dof']:.4f}"
    )

    # The models that hold the time-of-flight binning at its measured
    # width are the ones to trust. The models with a fitted bin width
    # are only a check, because with a single probe the bin width and
    # the width of the detector are degenerate, and the fit can trade
    # one against the other to no purpose.
    fixed = [
        entry
        for entry in results
        if entry["model"] == "tof+detector"
        and entry.get("time_bin") == DEFAULT_TIME_BIN
    ]
    results.sort(key=lambda entry: entry["chi_squared"])
    print("\n=== the best models ===")
    for entry in results[:8]:
        print(" ", entry)

    if fixed:
        best = min(fixed, key=lambda entry: entry["chi_squared"])
        print(
            f"\nusing the best model with the binning fixed at"
            f" {1.0e6 * DEFAULT_TIME_BIN:.0f} us:"
        )
        print(" ", best)
    else:
        best = results[0]

    # The headline number is the TOTAL width, measured directly as a
    # single Gaussian. It does not depend on how the resolution is
    # split up, and it is the quantity that the fit needs.
    #
    # The split into the known terms and the detector is then worked
    # out from it. The width of the time-of-flight bin is known from
    # the acquisition, the width of the moderator pulse is known from
    # the beamline, the width of the analysis grid is known from the
    # rebinning, and the Doppler broadening of the foil is known from
    # its temperature, so the detector takes what is left over. Doing it
    # this way round, rather than fitting the detector and adding the
    # known terms to it, keeps the total equal to the measured total.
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
    remainder = total**2 - tof**2 - pulse**2 - rebin**2 - doppler**2
    if remainder <= 0.0:
        raise ValueError(
            "The measured total width is smaller than the known terms "
            "alone, so the resolution model does not apply."
        )
    detector = float(np.sqrt(remainder))

    print("\n=== the resolution at each probe ===")
    print(
        f"  {'E (eV)':>9s} {'total':>9s} {'tof':>8s} {'pulse':>8s}"
        f" {'doppler':>8s} {'rebin':>8s} {'detector':>9s}"
    )
    totals = []
    for energy, _low, _high in PROBES:
        tof = tof_sigma(np.array([energy]), DEFAULT_TIME_BIN, moderator_pulse=0.0)[0]
        pulse = tof_sigma(
            np.array([energy]), 0.0, moderator_pulse=DEFAULT_MODERATOR_PULSE
        )[0]
        doppler = float(
            _doppler_resolution(np.array([energy]), 197, DEFAULT_SAMPLE_TEMPERATURE)[0]
        )
        totals.append(total)
        print(
            f"  {energy:9.3f} {100 * total:8.3f} % {100 * tof:7.3f} %"
            f" {100 * pulse:7.3f} % {100 * doppler:7.3f} %"
            f" {100 * rebin:7.3f} % {100 * detector:8.3f} %"
        )

    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "probes_eV": [energy for energy, _low, _high in PROBES],
                "pixels": int(selected.sum()),
                "fit_ranges_eV": [[low, high] for _energy, low, high in PROBES],
                "total_relative_width": float(total),
                "total_relative_width_per_probe": [float(t) for t in totals],
                "total_relative_width_measured": float(total),
                "detector_relative_width": (
                    float(detector) if detector is not None else None
                ),
                "tof_relative_width": float(
                    tof_sigma(
                        np.array([PROBES[0][0]]),
                        DEFAULT_TIME_BIN,
                        moderator_pulse=0.0,
                    )[0]
                ),
                "moderator_pulse_relative_width": float(
                    tof_sigma(
                        np.array([PROBES[0][0]]),
                        0.0,
                        moderator_pulse=DEFAULT_MODERATOR_PULSE,
                    )[0]
                ),
                "moderator_pulse_seconds": DEFAULT_MODERATOR_PULSE,
                "doppler_relative_width": float(
                    _doppler_resolution(
                        np.array([PROBES[0][0]]),
                        197,
                        DEFAULT_SAMPLE_TEMPERATURE,
                    )[0]
                ),
                "sample_temperature_kelvin": DEFAULT_SAMPLE_TEMPERATURE,
                "rebin_relative_width": float(rebin),
                "best_model": best["model"],
                "results": results,
            },
            handle,
            indent=2,
        )
    print(f"\nwrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
