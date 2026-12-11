r"""Find which elements a spectrum contains by a greedy fit of ENDF templates.

Every element that could be seen in the run's energy range is tried (see
:func:`~nrti_analysis.analysis.candidates.candidates_for`), so the search
can find elements that were not expected.

The spectrum is fitted in log transmission, where the absorption of the
elements of a sample adds:

.. math::

    \ln T(E) = b(E) + \sum_j k_j \ln T_j(E), \qquad k_j \ge 0

- The baseline :math:`b(E)` (a level, :math:`\ln E`, :math:`(\ln E)^2`,
  :math:`(\ln E)^3` and :math:`E^{-1/2}`) takes up everything without
  resonances: the level of the run, scattering, :math:`1/v` absorption and
  slow trends.
- :math:`T_j` is the ENDF transmission of an element at one of a few
  thicknesses, broadened like the measurement. Thin and thick templates
  differ in shape (black dips saturate), so the thickness closest in shape
  is used.
- :math:`k_j` scales the template's optical depth.

Each bin is weighted by :math:`T / \sigma_T`, the inverse of the error of
:math:`\ln T`.

The search is forward selection: starting from the baseline alone, it
adds whichever element lowers :math:`\chi^2` most (refitting those
already chosen), and stops when the best one left lowers it by less than
:math:`\sigma^2` times the reduced :math:`\chi^2` (at least 1). Scaling by
the reduced :math:`\chi^2` keeps a spectrum that the templates cannot
match exactly from collecting spurious elements.

An element is flagged ``tentative`` when it was added while the fit was
still poor (reduced :math:`\chi^2` above ``mismatch_chi2``) and lowers
:math:`\chi^2` by less than ``tentative_fraction`` of the first element's
improvement. These are usually the leftovers of a stronger element's
imperfect fit.

Limitations:

- An element with few dips in range can be mistaken for another.
- The greedy order matters when two elements share a dip: the first one
  chosen takes it.
- The amounts :math:`k_j` are rough; use this search to say which
  elements, not their relative amounts.

The spectrum must be on the true energy axis (see
:mod:`nrti_analysis.analysis.energy_calibration`). From the command line,
the search is ``nrti-classify --fit``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from nrti_analysis.analysis.energy_calibration import (
    GridTemplates,
    estimate_scale,
    flight_path,
    rescale,
    trial_scales,
    used_flight_path_of,
)

# The energy range searched, in eV, or None for the whole of the run.
DEFAULT_ENERGY_RANGE = None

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
        chi2_end: The chi-squared of the final fit.
    """

    steps: list[SearchStep] = field(default_factory=list)
    reduced_chi2_start: float = float("nan")
    reduced_chi2_end: float = float("nan")
    n_bins: int = 0
    chi2_end: float = float("nan")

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
            "chi2_end": round(self.chi2_end, 2),
        }


def baseline_columns(centres: np.ndarray) -> np.ndarray:
    """The smooth terms of the model, one column each, at the given energies (eV)."""
    log_e = np.log(np.asarray(centres, dtype=float))
    return np.column_stack(
        [np.ones_like(log_e), log_e, log_e**2, log_e**3, 1.0 / np.sqrt(np.exp(log_e))]
    )


class WeightedProblem(NamedTuple):
    """A spectrum set up for the fit in log transmission.

    Attributes:
        used: Which bins are fitted.
        weight: The weight of each fitted bin, the inverse of the error of
            its ``ln T``.
        target: The weighted ``ln T`` of the fitted bins.
        base: The weighted baseline columns.
    """

    used: np.ndarray
    weight: np.ndarray
    target: np.ndarray
    base: np.ndarray

    def column(self, transmission: np.ndarray) -> np.ndarray:
        """The weighted ``ln T`` of a template, on the fitted bins."""
        values = np.asarray(transmission, dtype=float)[self.used]
        return np.log(np.clip(values, 1e-6, None)) * self.weight


def weighted_problem(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    energy_range: tuple[float, float] | None = DEFAULT_ENERGY_RANGE,
    min_transmission: float = DEFAULT_MIN_TRANSMISSION,
) -> WeightedProblem:
    """Choose the bins of a spectrum to fit, and weight them.

    A bin is fitted when its transmission and error are finite, the error is
    positive, the transmission is above ``min_transmission``, and it is in
    ``energy_range`` (any energy when None).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        used = (
            np.isfinite(transmission)
            & np.isfinite(uncertainty)
            & (uncertainty > 0)
            & (transmission > min_transmission)
        )
        if energy_range is not None:
            used &= (centres >= energy_range[0]) & (centres <= energy_range[1])
    weight = transmission[used] / uncertainty[used]
    target = np.log(transmission[used]) * weight
    base = baseline_columns(centres[used]) * weight[:, None]
    return WeightedProblem(used, weight, target, base)


def search_elements(
    transmission: np.ndarray,
    uncertainty: np.ndarray,
    centres: np.ndarray,
    templates: Mapping[str, np.ndarray],
    *,
    energy_range: tuple[float, float] | None = DEFAULT_ENERGY_RANGE,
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
        energy_range: The energies fitted, in eV, or None for every bin.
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

    problem = weighted_problem(
        transmission, uncertainty, centres, energy_range, min_transmission
    )
    used, _, target, base = problem
    if used.sum() <= base.shape[1] + max_elements + 1:
        raise ValueError(f"Only {int(used.sum())} bins are usable, too few to search.")
    optical = np.vstack([problem.column(templates[k]) for k in keys])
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
    result.chi2_end = chi2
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
        "--candidates",
        nargs="+",
        default=None,
        help="The elements to try (default: every element that could be seen in "
        "the run's energy range).",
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
        default=None,
        help="The flight path the runs were converted to energy with, in metres "
        "(default: the one saved with each segmentation).",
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

    templates_of = GridTemplates(args.candidates)

    results = {}
    for index, path in enumerate(args.segmentation):
        scale = 1.0
        try:
            used = args.used_flight_path or used_flight_path_of(path)
            templates, _generator = templates_of.of_segmentation(path)
            if args.flight_path is not None:
                length = args.flight_path[0 if len(args.flight_path) == 1 else index]
                scale = (used / length) ** 2
            elif not args.no_calibrate:
                with np.load(path) as data:
                    estimate = estimate_scale(
                        np.asarray(data["spectra_samples"], dtype=float),
                        np.asarray(data["spectra_uncertainties"], dtype=float),
                        segmentation_centres(data["x_bins"]),
                        templates,
                        scales=trial_scales(used),
                        used_flight_path=used,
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
            f"(flight path {flight_path(scale, used):.2f} m)"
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
            "flight_path": round(flight_path(scale, used), 4),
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
