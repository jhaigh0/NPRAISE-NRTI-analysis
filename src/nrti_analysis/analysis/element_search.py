"""Find which elements a spectrum contains by a greedy fit of ENDF templates.

A CNN only knows the elements it was trained on. This search tries every
candidate element with a resonance in range (by default the 59 of
:data:`~nrti_analysis.analysis.energy_calibration.ALL_CANDIDATES`), so it can
find an element nobody expected, such as the Hf in a piece of Zr.

The spectrum is fitted in log transmission, where the absorption of the
elements of a sample adds::

    ln T(E) = baseline(E) + sum_j k_j ln T_j(E)

- The baseline (a level, ``ln E``, ``(ln E)**2``, ``(ln E)**3`` and
  ``E**-1/2``) takes up everything without resonances: the level of the
  run (including a wrong exposure), scattering, 1/v absorption and slow
  trends. Without it, elements with no dips in range (Bi, Cd) get picked
  to bend the background.
- ``T_j`` is the ENDF transmission of an element at one of a few
  thicknesses (:func:`~nrti_analysis.analysis.energy_calibration.element_templates`),
  broadened like the measurement. A thin and a thick template differ in
  shape (black dips saturate), so the thickness closest in shape is used.
- ``k_j`` scales the template's optical depth and must be positive.

Each bin is weighted by ``T / sigma``, the inverse of the error of
``ln T``, so each trial is a small weighted linear least-squares fit.

The search is forward selection: starting from the baseline alone, it
adds whichever element lowers the chi-squared most (refitting those
already chosen with it), and stops when the best one left lowers it by
less than ``sigma**2`` times the reduced chi-squared (at least 1). The
scaling matters for strong spectra: when even the best model leaves a
reduced chi-squared of 40 (the ENDF dips never match the measured ones
exactly), the errors are effectively understated by sqrt(40), and
without it every strong spectrum collects spurious elements.

Those that still get through are flagged ``tentative``: an element added
while the fit was still poor (reduced chi-squared above
``mismatch_chi2``) that lowers chi-squared by less than
``tentative_fraction`` of the first element's improvement. These are
mostly the leftovers of a strong element's imperfect fit (Rh, Dy and Os
after In, whose 1.46 eV dip is next to Rh's 1.26 eV one).

Limitations:

- Elements without resonances between 1 and 500 eV (Fe, Ni, O, Si) go
  into the baseline and cannot be found.
- An element with few dips can be mistaken for another (the Cu standard,
  with about one dip below 500 eV, comes out as Ba).
- The greedy order matters when two elements share a dip: the first one
  chosen takes it.
- The amounts ``k_j`` are rough, because the broadening of the templates
  is not exact; use the search to say which elements, not how much.

The spectrum must be on the true energy axis: find the run's scale with
:mod:`nrti_analysis.analysis.energy_calibration` first (this module's command
line does).

Example::

    pixi run python -m nrti_analysis.analysis.element_search \\
        --segmentation regions.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.energy_calibration import (
    ALL_CANDIDATES,
    DEFAULT_FLIGHT_PATH_RANGE,
    DEFAULT_USED_FLIGHT_PATH,
    candidate_templates,
    estimate_scale,
    flight_path,
    rescale,
    scales_for,
)

# The energy range searched, in eV: the range the candidates were chosen
# for (each has a visible resonance in it).
DEFAULT_ENERGY_RANGE = (1.0, 500.0)

# Bins darker than this are left out: ln T of a black dip is only noise.
DEFAULT_MIN_TRANSMISSION = 0.003

# The significance an element must add, in sigma: chi-squared must fall
# by sigma**2 (scaled by the reduced chi-squared when that is above 1).
DEFAULT_SIGMA = 5.0

# The most elements the search adds.
DEFAULT_MAX_ELEMENTS = 6

# An element added while the reduced chi-squared is above this, and that
# improves the fit by less than DEFAULT_TENTATIVE_FRACTION of the first
# element's improvement, is flagged tentative.
DEFAULT_MISMATCH_CHI2 = 3.0
DEFAULT_TENTATIVE_FRACTION = 0.05


@dataclass
class SearchStep:
    """One element added by the search.

    Attributes:
        element: The element's symbol.
        template: The key of the template (element and thickness) chosen.
        delta_chi2: How much the element lowered the chi-squared.
        amount: The fitted ``k``, the template's optical depth multiplier,
            in the final fit.
        reduced_chi2_before: The reduced chi-squared before it was added.
        tentative: Whether it is probably the leftover of a poor fit of a
            stronger element rather than a real one.
    """

    element: str
    template: str
    delta_chi2: float
    amount: float
    reduced_chi2_before: float
    tentative: bool = False


@dataclass
class SearchResult:
    """The outcome of a search.

    Attributes:
        steps: The elements added, in the order they were found.
        reduced_chi2_start: The reduced chi-squared of the baseline alone.
        reduced_chi2_end: The reduced chi-squared of the final fit.
        n_bins: How many bins were fitted.
    """

    steps: list[SearchStep] = field(default_factory=list)
    reduced_chi2_start: float = float("nan")
    reduced_chi2_end: float = float("nan")
    n_bins: int = 0

    @property
    def elements(self) -> list[str]:
        """The elements found, without the tentative ones."""
        return [s.element for s in self.steps if not s.tentative]

    @property
    def tentative(self) -> list[str]:
        """The tentative elements."""
        return [s.element for s in self.steps if s.tentative]

    def summary(self) -> str:
        """The elements with their chi-squared improvements, e.g. ``Hf(8930) Zr(120)``."""
        if not self.steps:
            return "none"
        return " ".join(
            f"{s.element}({s.delta_chi2:.0f}){'?' if s.tentative else ''}"
            for s in self.steps
        )

    def to_dict(self) -> dict:
        """The result as plain values, for JSON."""
        return {
            "elements": self.elements,
            "tentative": self.tentative,
            "steps": [
                {
                    k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in asdict(s).items()
                }
                for s in self.steps
            ],
            "reduced_chi2_start": round(self.reduced_chi2_start, 3),
            "reduced_chi2_end": round(self.reduced_chi2_end, 3),
            "n_bins": self.n_bins,
        }


def baseline_columns(centres: np.ndarray) -> np.ndarray:
    """The smooth terms of the model, one column each, at the given energies (eV)."""
    log_e = np.log(np.asarray(centres, dtype=float))
    return np.column_stack(
        [np.ones_like(log_e), log_e, log_e**2, log_e**3, 1.0 / np.sqrt(np.exp(log_e))]
    )


def search_elements(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    *,
    energy_range: tuple[float, float] = DEFAULT_ENERGY_RANGE,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
    sigma: float = DEFAULT_SIGMA,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    mismatch_chi2: float = DEFAULT_MISMATCH_CHI2,
    tentative_fraction: float = DEFAULT_TENTATIVE_FRACTION,
) -> SearchResult:
    """Find the elements of one spectrum by forward selection of templates.

    Args:
        transmission: The spectrum, on the true energy axis. Its level
            does not matter.
        uncertainty: The standard error of each bin.
        centres: The bin centres, in eV.
        templates: Transmissions on the same bins, keyed ``'Symbol@...'``
            (as :func:`~nrti_analysis.analysis.energy_calibration.element_templates`
            gives); the symbol is the part before ``@``. Several keys of
            one element are alternative thicknesses, and at most one of
            them is used.
        energy_range: The energies fitted, in eV.
        min_transmission: Bins below this are left out.
        sigma: The significance an element must add.
        max_elements: The most elements to add.
        mismatch_chi2: The reduced chi-squared above which the fit counts
            as poor, for the tentative flag.
        tentative_fraction: The share of the first element's improvement
            below which an element added to a poor fit is tentative.

    Returns:
        The elements found, in order, with the fit's quality.

    Raises:
        ValueError: If the shapes do not match, there are no templates,
            or too few bins are usable.
    """
    transmission = np.asarray(transmission, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    centres = np.asarray(centres, dtype=float)
    if (
        not (transmission.shape == uncertainty.shape == centres.shape)
        or transmission.ndim != 1
    ):
        raise ValueError(
            "The transmission, uncertainty and centres must be 1D and the same length, "
            f"but they are {transmission.shape}, {uncertainty.shape} and {centres.shape}."
        )
    if not templates:
        raise ValueError("There are no templates to search.")
    keys = list(templates)
    for key in keys:
        if np.shape(templates[key]) != centres.shape:
            raise ValueError(
                f"The template {key!r} has {np.shape(templates[key])} bins, "
                f"but the spectrum has {centres.shape}."
            )
    symbols = np.array([key.split("@")[0] for key in keys])

    with np.errstate(invalid="ignore", divide="ignore"):
        used = (
            np.isfinite(transmission)
            & np.isfinite(uncertainty)
            & (uncertainty > 0)
            & (transmission > min_transmission)
            & (centres >= energy_range[0])
            & (centres <= energy_range[1])
        )
    baseline = baseline_columns(centres[used])
    if used.sum() <= baseline.shape[1] + max_elements + 1:
        raise ValueError(f"Only {int(used.sum())} bins are usable, too few to search.")

    weight = transmission[used] / uncertainty[used]
    target = np.log(transmission[used]) * weight
    base = baseline * weight[:, None]
    optical = (
        np.vstack(
            [
                np.log(np.clip(np.asarray(templates[k], dtype=float)[used], 1e-6, None))
                for k in keys
            ]
        )
        * weight[None, :]
    )
    n_bins = int(used.sum())

    def fit(columns: np.ndarray) -> tuple[float, np.ndarray]:
        coefficients, *_ = np.linalg.lstsq(columns, target, rcond=None)
        residual = target - columns @ coefficients
        return float(residual @ residual), coefficients

    chi2, _ = fit(base)
    result = SearchResult(
        reduced_chi2_start=chi2 / (n_bins - base.shape[1]), n_bins=n_bins
    )
    chosen: list[int] = []
    first_gain = None
    for _ in range(max_elements):
        taken = {symbols[i] for i in chosen}
        current = (
            np.column_stack([base] + [optical[i] for i in chosen]) if chosen else base
        )
        best = None
        for j in range(len(keys)):
            if symbols[j] in taken:
                continue
            trial_chi2, coefficients = fit(np.column_stack([current, optical[j]]))
            if coefficients[-1] <= 0:
                continue
            if best is None or trial_chi2 < best[0]:
                best = (trial_chi2, j)
        if best is None:
            break
        n_parameters = base.shape[1] + len(chosen) + 1
        reduced = best[0] / (n_bins - n_parameters)
        gain = chi2 - best[0]
        if gain < sigma**2 * max(1.0, reduced):
            break
        before = chi2 / (n_bins - n_parameters + 1)
        if first_gain is None:
            first_gain = gain
        tentative = before > mismatch_chi2 and gain < tentative_fraction * first_gain
        result.steps.append(
            SearchStep(
                element=str(symbols[best[1]]),
                template=keys[best[1]],
                delta_chi2=gain,
                amount=float("nan"),
                reduced_chi2_before=before,
                tentative=bool(tentative),
            )
        )
        chosen.append(best[1])
        chi2 = best[0]

    if chosen:
        _, coefficients = fit(np.column_stack([base] + [optical[i] for i in chosen]))
        for step, k in zip(result.steps, coefficients[base.shape[1] :]):
            step.amount = float(k)
    result.reduced_chi2_end = chi2 / (n_bins - base.shape[1] - len(chosen))
    return result


def search_sections(
    path: str | Path | Mapping[str, np.ndarray],
    templates: Mapping[str, np.ndarray],
    *,
    energy_scale: float = 1.0,
    skip_open_beam: bool = True,
    **options,
) -> list[dict]:
    """Search each section of a saved segmentation.

    Args:
        path: The ``.npz`` file written by ``save_segmentation``, or the
            arrays of ``segmentation_arrays``.
        templates: The candidate transmissions, on the segmentation's bins.
        energy_scale: The recorded energy divided by the true one.
        skip_open_beam: Whether to leave out sections flagged open beam.
        **options: Passed to :func:`search_elements`.

    Returns:
        One record per section: its region number, pixels, whether it is
        open beam, and (unless skipped) the fit (``"fit"``, a
        :class:`SearchResult`), or ``"fit_error"`` if it failed.
    """
    from nrti_analysis.analysis.segmentation import load_sections

    data = load_sections(path)
    for required in ("spectra_uncertainties", "x_bins"):
        if required not in data:
            raise KeyError(f"The segmentation has no {required!r}.")
    spectra = np.asarray(data["spectra_samples"], dtype=float)
    errors = np.asarray(data["spectra_uncertainties"], dtype=float)
    open_beam = np.asarray(data["open_beam"], dtype=bool)
    pixels = np.asarray(data["region_pixels"], dtype=int)
    edges = np.asarray(data["x_bins"], dtype=float)
    centres = segmentation_centres(edges)
    if energy_scale != 1.0:
        spectra = rescale(spectra, centres, energy_scale)
        errors = rescale(errors, centres, energy_scale)
    records = []
    for region, (spectrum, error) in enumerate(zip(spectra, errors)):
        record = {
            "region": region,
            "pixels": int(pixels[region]),
            "open_beam": bool(open_beam[region]),
        }
        if not (skip_open_beam and open_beam[region]):
            try:
                record["fit"] = search_elements(
                    spectrum, error, centres, templates, **options
                )
            except ValueError as exc:
                record["fit_error"] = str(exc)
        records.append(record)
    return records


def segmentation_centres(edges: np.ndarray) -> np.ndarray:
    """The bin centres in eV of a segmentation's ``x_bins`` (which are in meV)."""
    edges = np.asarray(edges, dtype=float)
    return np.sqrt(edges[1:] * edges[:-1]) / 1000.0


def main(argv: Sequence[str] | None = None) -> int:
    """Search the sections of one or more segmentations for their elements."""
    parser = argparse.ArgumentParser(
        description="Find the elements of each section of a segmentation by a greedy "
        "fit of ENDF templates of every candidate element.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--segmentation", required=True, nargs="+", type=Path)
    parser.add_argument(
        "--dictionary", type=Path, default=Path("dictionary_all_elements.npz")
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=list(ALL_CANDIDATES),
        help="The elements to try.",
    )
    parser.add_argument(
        "--flight-path",
        type=float,
        nargs="+",
        default=None,
        help="The true flight path of each run in metres (one for all, or one per file). "
        "Without it, each run's scale is found from its own dips.",
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Use the energy axis as recorded (ignored with --flight-path).",
    )
    parser.add_argument(
        "--used-flight-path",
        type=float,
        default=DEFAULT_USED_FLIGHT_PATH,
        help="The flight path the runs were converted to energy with, in metres.",
    )
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--max-elements", type=int, default=DEFAULT_MAX_ELEMENTS)
    parser.add_argument(
        "--output", type=Path, default=None, help="A JSON file of the results."
    )
    args = parser.parse_args(argv)
    if args.flight_path is not None and len(args.flight_path) not in (
        1,
        len(args.segmentation),
    ):
        parser.error("give one --flight-path, or one per segmentation file")

    try:
        templates, _generator = candidate_templates(args.dictionary, args.candidates)
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: could not build the candidates: {exc}", file=sys.stderr)
        return 2
    print(f"{len(templates)} templates of {len(args.candidates)} candidates")
    trial_scales = scales_for(DEFAULT_FLIGHT_PATH_RANGE, args.used_flight_path)

    results = {}
    for index, path in enumerate(args.segmentation):
        scale = 1.0
        try:
            if args.flight_path is not None:
                length = args.flight_path[0 if len(args.flight_path) == 1 else index]
                scale = (args.used_flight_path / length) ** 2
            elif not args.no_calibrate:
                with np.load(path) as data:
                    estimate = estimate_scale(
                        np.asarray(data["spectra_samples"], dtype=float),
                        np.asarray(data["spectra_uncertainties"], dtype=float),
                        segmentation_centres(data["x_bins"]),
                        templates,
                        scales=trial_scales,
                        used_flight_path=args.used_flight_path,
                        skip=np.asarray(data["open_beam"], dtype=bool),
                    )
                scale = estimate.scale
            records = search_sections(
                path,
                templates,
                energy_scale=scale,
                sigma=args.sigma,
                max_elements=args.max_elements,
            )
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: {path}: {exc}", file=sys.stderr)
            return 1
        print(
            f"\n{path.name}: energy scale {scale:.4f} "
            f"(flight path {flight_path(scale, args.used_flight_path):.2f} m)"
        )
        for record in records:
            head = f"  section {record['region']} ({record['pixels']} px)"
            if "fit" in record:
                found = record["fit"]
                print(
                    f"{head}: {found.summary()}   [reduced chi2 "
                    f"{found.reduced_chi2_start:.1f} -> {found.reduced_chi2_end:.1f}]"
                )
                record["fit"] = found.to_dict()
            elif "fit_error" in record:
                print(f"{head}: {record['fit_error']}")
            else:
                print(f"{head}: open beam")
        results[str(path)] = {
            "energy_scale": round(scale, 5),
            "flight_path": round(flight_path(scale, args.used_flight_path), 4),
            "sections": records,
        }
    print(
        "\n(? = tentative: probably the leftover of a stronger element's imperfect fit)"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
