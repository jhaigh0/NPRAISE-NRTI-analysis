"""Measure an instrument's energy resolution from the widths of single dips.

Each run is segmented, calibrated and fitted with the pipeline. Every
moderate dip (optical depth 0.03 to 1.5) of an element of a section's fit,
which no other element of the fit overlaps, is then refitted with its own
Gaussian width ``w`` of the instrument resolution, on top of the Doppler
broadening and the run's energy bins. The areal density and ``w`` are
scanned on grids, with a local level, slope and shift free, and the profile
of chi-squared in ``w`` gives the width and its error.

The widths of all the dips are fitted as

    w(E)^2 = a^2 + (2 tau / t)^2,    t = L / v

a constant relative width ``a`` (the instrument's ``detector_width``) and a
spread of times ``tau`` (its ``moderator_pulse``, with ``time_bin`` 0 when
the runs' energy bins are their only binning). Use standards with many
sharp, isolated dips across the range, such as gold, tantalum, indium and
mercury; a dip whose width is not bounded by the scan is left out.

Run it with:

    python scripts/measure_resolution.py SAMPLE,EMPTY [SAMPLE,EMPTY ...]
        [--instrument NAME] [--out widths.json]
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from nrti_analysis import NRTIAnalysis
from nrti_analysis.analysis.element_search import segmentation_centres, weighted_problem
from nrti_analysis.analysis.energy_calibration import rescale, used_flight_path_of
from nrti_analysis.analysis.forward_model import (
    instrument_resolution,
    resolve_transmission,
)
from nrti_analysis.analysis.synthesize import SyntheticGenerator
from nrti_analysis.instrument import get_instrument

# The half-width of the window around a dip, in bins.
HALF = 10
# The instrument widths tried at each dip, relative.
WIDTHS = np.linspace(0.0, 0.02, 81)
# The areal densities tried, as factors on the one the fit found.
DENSITY_FACTORS = np.geomspace(0.5, 2.0, 9)
# The dips used: their optical depth, and how much of it another element may add.
DEPTH_RANGE = (0.03, 1.5)
MAX_OVERLAP = 0.2
# The neutron mass over the electron charge, so that v = sqrt(2 E / MASS_RATIO).
MASS_RATIO = 1.67492749804e-27 / 1.602176634e-19


def flight_time(energies, length):
    """The time of flight in seconds of neutrons of some energies in eV."""
    return length / np.sqrt(2.0 * np.asarray(energies) / MASS_RATIO)


def template_density(generator, key):
    """The areal density of a fit's template, from its key ``'Au@1e-03'``.

    The exact density when the element's visible range gives the key again,
    and otherwise the rounded density in the key.
    """
    symbol, rounded = key.split("@")
    found = generator.visible_density_range(symbol)
    for density in np.geomspace(found[0] * 3.0, found[1], 4):
        if key == f"{symbol}@{density:.0e}":
            return float(density)
    return float(rounded)


def width_profile(chi):
    """The best width and its interval where chi-squared rises by 1 per unit scatter."""
    n = len(WIDTHS)
    i = int(np.argmin(chi))
    best = WIDTHS[i]
    if 0 < i < n - 1:
        curve = chi[i - 1] - 2 * chi[i] + chi[i + 1]
        if curve > 0:
            best += 0.5 * (chi[i - 1] - chi[i + 1]) / curve * (WIDTHS[1] - WIDTHS[0])
    limit = chi[i] + 1.0
    low, high = i, i
    while low > 0 and chi[low - 1] <= limit:
        low -= 1
    while high < n - 1 and chi[high + 1] <= limit:
        high += 1

    def cross(a, b):
        return WIDTHS[a] + (limit - chi[a]) / (chi[b] - chi[a]) * (
            WIDTHS[b] - WIDTHS[a]
        )

    lower = WIDTHS[0] if low == 0 else cross(low, low - 1)
    upper = None if high == n - 1 else cross(high, high + 1)
    return float(best), float(lower), upper if upper is None else float(upper)


def measure_run(sample, empty, instrument=None):
    """The width of every single dip of a run."""
    result = NRTIAnalysis(
        sample=sample, empty=empty, calibrate=True, fit=True, instrument=instrument
    ).run()
    instrument = get_instrument(instrument or result.instrument)
    data = result.arrays()
    edges = np.asarray(data["x_bins"], float)
    centres = segmentation_centres(edges)
    used = used_flight_path_of(data)
    spectra, errors = (
        rescale(
            np.asarray(data[name], float),
            1000.0 * centres,
            result.energy_scale,
            result.time_offset,
            used,
        )
        for name in ("spectra_samples", "spectra_uncertainties")
    )
    log_e = np.log(centres)
    dips = []
    for record in result.sections:
        fit = record.get("fit")
        if fit is None or not fit.steps:
            continue
        symbols = [step.element for step in fit.steps]
        generator = SyntheticGenerator.from_grid(
            edges, symbols, instrument=instrument, flight_path=used
        )
        length = generator.config.flight_path
        fine = generator.fine_energies
        problem = weighted_problem(
            spectra[record["region"]] - fit.floor,
            errors[record["region"]],
            centres,
            None,
            0.003,
        )
        # the fit again, to split the spectrum into each element's part
        density = {
            step.element: template_density(generator, step.template)
            for step in fit.steps
        }
        templates = [generator.transmission([e], [density[e]]) for e in symbols]
        design = np.column_stack(
            [problem.base] + [problem.column(t) for t in templates]
        )
        coef, *_ = np.linalg.lstsq(design, problem.target, rcond=None)
        n_base = problem.base.shape[1]
        scale = dict(zip(symbols, coef[n_base:]))
        depth = {
            e: -scale[e] * np.log(np.clip(t, 1e-6, None))
            for e, t in zip(symbols, templates)
        }
        total = sum(depth.values())
        weight = np.zeros(len(centres))
        weight[problem.used] = problem.weight
        data_ln = np.full(len(centres), np.nan)
        data_ln[problem.used] = (
            problem.target - problem.base @ coef[:n_base]
        ) / problem.weight
        for element in symbols:
            if scale[element] <= 0:
                continue
            own = depth[element]
            others = total - own
            peaks = []
            for i in range(HALF, len(own) - HALF):
                window = slice(i - HALF, i + HALF + 1)
                if own[i] != own[window].max():
                    continue
                if not DEPTH_RANGE[0] < own[i] < DEPTH_RANGE[1]:
                    continue
                if others[i] > MAX_OVERLAP * own[i]:
                    continue
                if max(own[i - HALF], own[i + HALF]) > 0.3 * own[i]:
                    continue  # the dip is wider than the window
                chosen = np.zeros(len(centres), bool)
                chosen[window] = True
                chosen &= problem.used
                if chosen.sum() >= 12:
                    peaks.append((i, chosen))
            if not peaks:
                continue
            # ln T of the element at each density and width
            sections = generator.fine_cross_section(element)
            densities = scale[element] * density[element] * DENSITY_FACTORS
            grid = np.empty((len(densities), len(WIDTHS), len(centres)))
            for b, width in enumerate(WIDTHS):
                resolution = instrument_resolution(
                    fine,
                    detector_width=width,
                    time_bin=0.0,
                    moderator_pulse=0.0,
                    rebin_width=generator.config.rebin_width,
                )
                rows = resolve_transmission(
                    np.exp(-densities[:, None] * sections[None, :]),
                    fine,
                    resolution,
                    centres,
                )
                grid[:, b] = np.log(np.clip(rows, 1e-6, None))
            slopes = np.gradient(grid, log_e, axis=2)
            for i, chosen in peaks:
                target = data_ln[chosen] + others[chosen]
                w = weight[chosen]
                x = log_e[chosen] - log_e[i]
                chi = np.empty((len(densities), len(WIDTHS)))
                for a in range(len(densities)):
                    for b in range(len(WIDTHS)):
                        columns = np.column_stack([w, w * x, w * slopes[a, b, chosen]])
                        left = (target - grid[a, b, chosen]) * w
                        p, *_ = np.linalg.lstsq(columns, left, rcond=None)
                        rest = left - columns @ p
                        chi[a, b] = rest @ rest
                profile = chi.min(axis=0)
                reduced = float(profile.min()) / max(int(chosen.sum()) - 5, 1)
                best, lower, upper = width_profile(profile / max(1.0, reduced))
                dips.append(
                    {
                        "section": int(record["region"]),
                        "element": element,
                        "energy": float(centres[i]),
                        "depth": float(own[i]),
                        "width": best,
                        "lower": lower,
                        "upper": upper,
                        "reduced_chi2": reduced,
                        "flight_path": float(length),
                    }
                )
    return dips, instrument


def fit_widths(dips):
    """The constant width and the spread of times that fit the dips' widths."""
    energies = np.array([d["energy"] for d in dips])
    widths = np.array([d["width"] for d in dips])
    errors = np.array([max((d["upper"] - d["lower"]) / 2, 5e-4) for d in dips])
    times = flight_time(energies, np.array([d["flight_path"] for d in dips]))

    def residuals(p):
        model = np.sqrt(p[0] ** 2 + 4.0 * (p[1] * 1e-6) ** 2 / times**2)
        return (model - widths) / errors

    found = least_squares(residuals, [0.005, 0.5], bounds=([0, 0], [0.05, 5]))
    scatter = float(found.fun @ found.fun) / max(len(dips) - 2, 1)
    cov = np.linalg.pinv(found.jac.T @ found.jac) * max(1.0, scatter)
    return found.x, np.sqrt(np.diag(cov)), scatter


def usable(dips):
    """The dips whose width the scan bounds."""
    return [d for d in dips if d["upper"] is not None and d["width"] < WIDTHS[-2]]


def describe(label, dips):
    (a, tau), (error_a, error_tau), scatter = fit_widths(dips)
    print(
        f"{label}: {len(dips)} dips, constant {100 * a:.3f} ± {100 * error_a:.3f} %, "
        f"spread of times {tau:.3f} ± {error_tau:.3f} us (scatter {scatter:.1f})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("runs", nargs="+", help="SAMPLE,EMPTY pairs of runs")
    parser.add_argument("--instrument", default=None, help="the instrument's name")
    parser.add_argument(
        "--out", type=Path, default=None, help="a JSON file of the dips"
    )
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    everything = []
    for run in args.runs:
        sample, empty = run.split(",")
        dips, instrument = measure_run(sample, empty, args.instrument)
        for dip in dips:
            dip["run"] = sample
        everything += dips
        for dip in sorted(dips, key=lambda d: d["energy"]):
            upper = "  -  " if dip["upper"] is None else f"{100 * dip['upper']:.2f}"
            print(
                f"  {dip['element']:>2} {dip['energy']:8.2f} eV, depth "
                f"{dip['depth']:.2f}: {100 * dip['width']:.2f} % "
                f"[{100 * dip['lower']:.2f}, {upper}]"
            )
        good = usable(dips)
        if len(good) >= 3:
            describe(Path(sample).name, good)
    if args.out is not None:
        args.out.write_text(json.dumps(everything, indent=1))
    good = usable(everything)
    if len(good) < 3:
        print("Too few dips to fit.")
        return 1
    describe("all runs", good)
    print(
        f"(the instrument has {100 * instrument.detector_width:.3f} %, "
        f"{1e6 * instrument.moderator_pulse:.3f} us and "
        f"{1e6 * instrument.time_bin:.3f} us bins)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
