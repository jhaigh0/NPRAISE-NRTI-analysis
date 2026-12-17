"""Identify the elements of each section found by the segmentation.

The sections come from :mod:`nrti_analysis.analysis.segmentation`. There are
two ways of identifying them, which can be used on their own or together:

- the **CNN** (``--cnn-model``): a network trained by
  :mod:`nrti_analysis.analysis.training`;
- the **fit** (``--fit``): a greedy fit of the ENDF cross-section templates
  of every candidate element (:mod:`nrti_analysis.analysis.element_search`).

Sections flagged ``open_beam`` (no dips: open beam, or an even absorber
such as a holder) have nothing to identify and are skipped.

A single-label CNN is a closed-set classifier: it always answers with one
of the elements it was trained on. A section of anything else gets the
nearest of those, often with a high probability, so check the answer
against the spectrum.

A multi-label CNN (the kind :mod:`nrti_analysis.analysis.training` trains)
says yes or no to each element on its own, so a section can come out as
``Gd+Ta``, or as ``none`` when no element passes the threshold.

A faint element on top of a strong one is hard to see in the whole
spectrum. When a section is another section with something on top (a Gd
foil on Ta), dividing the two transmissions cancels what they share and
leaves the layer, which is classified on its own (:func:`find_layers`).

Unlike the CNN, the fit is not limited to the elements the network was
trained on, so the two together give a second opinion: the fit for what is
there, the CNN to confirm the elements it knows.

Example::

    pixi run python -m nrti_analysis.analysis.segmentation \\
        --sample sample.nxs --empty empty.nxs --output regions.npz
    pixi run -e ml nrti-classify \\
        --segmentation regions.npz --cnn-model cnn.safetensors --fit
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.cnn import (
    binning_error,
    instrument_warning,
    load_model,
    member_probabilities,
    predict,
)
from nrti_analysis.analysis.element_search import (
    DEFAULT_FLOOR,
    SearchResult,
    search_sections,
)
from nrti_analysis.analysis.energy_calibration import (
    GridTemplates,
    describe_calibration,
    instrument_name_of,
    rescale,
    run_instrument,
    segmentation_scale,
    time_offset_of,
    used_flight_path_of,
)
from nrti_analysis.analysis.isotopes import (
    IsotopeTemplates,
    check_sections,
    plain_checks,
)
from nrti_analysis.analysis.segmentation import load_sections


def _combine(values: np.ndarray, variances: np.ndarray, binning: int):
    """Inverse-variance means of groups of ``binning`` adjacent bins."""
    n = values.size // binning * binning
    w = 1.0 / variances[:n].reshape(-1, binning)
    v = values[:n].reshape(-1, binning)
    total = w.sum(axis=1)
    return (w * v).sum(axis=1) / total, 1.0 / total


def deepest_dip(
    depth: np.ndarray, variance: np.ndarray, binning: int = 5, window: int = 31
) -> float:
    """How far below its surroundings the deepest dip of a spectrum is, in sigma.

    The spectrum is given as ``ln T`` with its variance. Bins are combined
    first, about the width of a resolved resonance, and each is compared
    with a running median, which follows slow changes but not a dip, as
    ``segmentation.has_dips`` does with counts. Bumps are ignored.

    Args:
        depth: ``ln T`` in each bin. Bins that are not finite are skipped.
        variance: The variance of ``ln T`` in each bin.
        binning: How many adjacent bins to combine.
        window: The width of the running median, in combined bins.

    Returns:
        The largest ``(median - value) / sigma``, or 0 when there are too
        few bins.
    """
    from scipy import ndimage

    used = np.isfinite(depth) & np.isfinite(variance) & (variance > 0)
    if used.sum() < 3 * binning:
        return 0.0
    values, variances = _combine(depth[used], variance[used], binning)
    baseline = ndimage.median_filter(
        values, size=min(window, values.size), mode="nearest"
    )
    return float(np.max((baseline - values) / np.sqrt(variances)))


def separate_layer(
    top: np.ndarray,
    top_error: np.ndarray,
    base: np.ndarray,
    base_error: np.ndarray,
    *,
    clip: float = 3.0,
    iterations: int = 5,
) -> dict:
    """Divide a section's spectrum by another's, leaving what lies on top.

    Transmissions of layers multiply, so a section that is another
    section's material with something on top has

    .. math::

        \\ln T_{top} = c + k \\ln T_{base} + \\ln T_{layer}

    where ``k`` allows the shared material to be thicker or thinner and
    ``c`` takes up any change of level. ``c`` and ``k`` are fitted by
    weighted least squares, and bins more than ``clip`` sigma from the fit
    are left out and the fit repeated, so the dips of the layer itself do
    not pull ``k``. What is left is the layer.

    Args:
        top: The transmission of the section to explain.
        top_error: Its uncertainty.
        base: The transmission of the section that might lie under it.
        base_error: Its uncertainty.
        clip: The outlier cut, in sigma.
        iterations: How many times to refit after cutting outliers.

    Returns:
        ``layer`` (the transmission of what is left, NaN where unusable),
        ``depth`` (``ln`` of it, without the level) and ``variance``,
        ``k``, ``explained`` (the share of the top's shape, as a
        chi-squared about its mean, that the base accounts for) and
        ``dip`` (the deepest dip of the layer, in sigma).
    """
    top, base = np.asarray(top, float), np.asarray(base, float)
    used = (
        np.isfinite(top)
        & np.isfinite(base)
        & (top > 0)
        & (base > 0)
        & np.isfinite(top_error)
        & np.isfinite(base_error)
        & (top_error > 0)
        & (base_error > 0)
    )
    y = np.where(used, np.log(np.where(used, top, 1.0)), np.nan)
    x = np.where(used, np.log(np.where(used, base, 1.0)), np.nan)
    vy = np.where(used, (top_error / np.where(used, top, 1.0)) ** 2, np.nan)
    vx = np.where(used, (base_error / np.where(used, base, 1.0)) ** 2, np.nan)

    nan = np.full(top.shape, np.nan)
    empty = {
        "layer": nan,
        "depth": nan,
        "variance": nan,
        "k": 0.0,
        "explained": 0.0,
        "dip": 0.0,
    }
    if used.sum() < 10:
        return empty

    k, keep = 1.0, used.copy()
    for _ in range(iterations):
        w = np.where(keep, 1.0 / (vy + k * k * vx), 0.0)
        sw = w.sum()
        mx, my = (w * np.nan_to_num(x)).sum() / sw, (w * np.nan_to_num(y)).sum() / sw
        dx, dy = np.nan_to_num(x - mx), np.nan_to_num(y - my)
        sxx = (w * dx * dx).sum()
        k = max(float((w * dx * dy).sum() / sxx), 0.0) if sxx > 0 else 0.0
        c = my - k * mx
        residual = y - c - k * x
        sigma = np.sqrt(vy + k * k * vx)
        new = used & (np.abs(residual) <= clip * sigma)
        if new.sum() < 10 or np.array_equal(new, keep):
            break
        keep = new

    depth = y - c - k * x
    variance = vy + k * k * vx

    def shape(values, var):
        w = 1.0 / var[used]
        v = values[used]
        return float((w * (v - (w * v).sum() / w.sum()) ** 2).sum())

    own = shape(y, vy)
    explained = 1.0 - shape(depth, variance) / own if own > 0 else 0.0
    return {
        "layer": np.exp(depth),
        "depth": depth,
        "variance": variance,
        "k": k,
        "explained": explained,
        "dip": deepest_dip(depth, variance),
    }


def find_layers(
    spectra: np.ndarray,
    errors: np.ndarray,
    open_beam: np.ndarray,
    *,
    sigma: float = 5.0,
    min_explained: float = 0.75,
) -> dict[int, dict]:
    """Find the sections that are another section with a layer on top.

    Each section that is not open beam is divided by every other one
    (:func:`separate_layer`). The base is the one that accounts for most
    of the section's shape. The section is reported as a layer over it
    when the base accounts for at least ``min_explained`` of the shape,
    so that the two really share a material, and what is left still has
    a dip of at least ``sigma``.

    Args:
        spectra: The transmission of each section.
        errors: Their uncertainties.
        open_beam: Which sections are open beam; they are neither tops
            nor bases.
        sigma: The depth of dip the layer must have.
        min_explained: The share of the shape the base must account for.

    Returns:
        For each section with a layer, its base and the result of
        :func:`separate_layer`.
    """
    found = {}
    candidates = [r for r in range(len(spectra)) if not open_beam[r]]
    for top in candidates:
        best = None
        for base in candidates:
            if base == top:
                continue
            result = separate_layer(
                spectra[top], errors[top], spectra[base], errors[base]
            )
            if best is None or result["explained"] > best[1]["explained"]:
                best = (base, result)
        if best is None:
            continue
        base, result = best
        if result["explained"] >= min_explained and result["dip"] >= sigma:
            found[top] = {"base": base, **result}
    return found


def section_records(source: str | Path | Mapping[str, np.ndarray]) -> list[dict]:
    """One record per section of a segmentation, before anything is identified.

    Args:
        source: The ``.npz`` file written by ``save_segmentation``, or the
            arrays of ``segmentation_arrays``.

    Returns:
        For each section its region number, pixels, whether it is open
        beam, and its weights as a mix of other sections (if it is one).
    """
    data = load_sections(source)
    mixture = data.get("mixture_of_region")
    records = []
    for region, pixels in enumerate(data["region_pixels"]):
        record = {
            "region": region,
            "pixels": int(pixels),
            "open_beam": bool(data["open_beam"][region]),
        }
        if mixture is not None and np.any(mixture[region] > 0):
            record["mix_of"] = {
                int(j): round(float(w), 3)
                for j, w in enumerate(mixture[region])
                if w > 0
            }
        records.append(record)
    return records


def _resamplable(edges: np.ndarray | None, trained: np.ndarray | None) -> bool:
    """Whether spectra on ``edges`` can be interpolated onto a network's bins.

    They can when the bins differ but have the same width in ln E (within
    2 %), and they cover the network's range.
    """
    if edges is None or trained is None:
        return False
    if edges.shape == trained.shape and np.allclose(edges, trained, rtol=1.0e-6):
        return False
    step = np.median(np.diff(np.log(edges)))
    trained_step = np.median(np.diff(np.log(trained)))
    return bool(
        abs(step / trained_step - 1.0) < 0.02
        and edges[0] <= trained[0] * (1.0 + 1.0e-6)
        and edges[-1] >= trained[-1] * (1.0 - 1.0e-6)
    )


def classify_sections(
    path: str | Path | Mapping[str, np.ndarray],
    model,
    classes: Sequence[str],
    top: int = 3,
    threshold: float | Sequence[float] | None = None,
    layers: bool = True,
    layer_sigma: float = 5.0,
    energy_scale: float = 1.0,
    time_offset: float = 0.0,
    test: Sequence[str] = (),
) -> list[dict]:
    """Classify the sections of a saved segmentation.

    The network was trained on ENDF energies, so a run converted with the
    wrong flight path or times must be moved to the true energy axis
    first, by ``energy_scale`` and ``time_offset`` (see
    :mod:`nrti_analysis.analysis.energy_calibration`).

    A run binned with the network's step over a wider range than it was
    trained on is interpolated onto the network's bins.

    With ``layers``, a section that is another section with something on
    top (:func:`find_layers`) also has the layer on its own classified,
    which is far easier than finding a faint element under a strong one.
    It needs the uncertainties of the spectra in the file.

    Args:
        path: The ``.npz`` file written by ``save_segmentation``, or the
            arrays of ``segmentation_arrays``.
        model: The trained network.
        classes: The names of its classes.
        top: How many of the most likely elements to report.
        threshold: The probability above which a multi-label network
            calls an element present: one value or one per class. By default
            the thresholds saved with the network, or 0.5.
        layers: Whether to look for layers.
        layer_sigma: The depth of dip, in sigma, a layer must have.
        energy_scale: The recorded energy divided by the true one.
        time_offset: The true time of flight minus the one the energies
            were converted with, in seconds.
        test: Classes whose probability is reported whatever it is.

    Returns:
        One record per section: its region number, pixels, whether it is
        open beam, its weights as a mix of other sections (if it is one),
        and for the others the CNN's answer under ``"cnn"``: the predicted
        ``element``, the ``top`` most likely elements with their
        ``probabilities`` and ``spread``, the ``tested`` classes (each
        with its ``probability``, ``spread``, ``threshold`` and whether it
        is ``seen``), and the ``layer`` on top of another section, when it
        is one.

    Raises:
        ValueError: If the sections are not binned like the spectra the
            network was trained on, or a tested element is not one of its
            classes.
    """
    unknown = [name for name in test if name not in classes]
    if unknown:
        raise ValueError(
            f"The network does not know {', '.join(unknown)}; it knows "
            f"{', '.join(classes)}."
        )
    data = load_sections(path)
    spectra = np.asarray(data["spectra_samples"], dtype=float)
    open_beam = np.asarray(data["open_beam"], dtype=bool)
    errors = data.get("spectra_uncertainties")
    errors = None if errors is None else np.asarray(errors, dtype=float)
    edges = data.get("x_bins")
    edges = None if edges is None else np.asarray(edges, dtype=float)
    trained = getattr(model, "x_bins", None)
    at = None
    if _resamplable(edges, trained):
        at = np.sqrt(trained[1:] * trained[:-1])
    else:
        problem = binning_error(model, edges, spectra.shape[1])
        if problem is not None:
            raise ValueError(problem)

    if at is not None or energy_scale != 1.0 or time_offset != 0.0:
        if edges is None:
            raise ValueError(
                "The file has no x_bins, so its energy axis cannot be rescaled."
            )
        centres = np.sqrt(edges[1:] * edges[:-1])
        used = used_flight_path_of(data)
        spectra = rescale(spectra, centres, energy_scale, time_offset, used, at)
        if errors is not None:
            errors = rescale(errors, centres, energy_scale, time_offset, used, at)

    records = section_records(data)
    if threshold is None:
        threshold = getattr(model, "thresholds", None)
        if threshold is None:
            threshold = 0.5
    thresholds = np.broadcast_to(np.asarray(threshold, dtype=float), (len(classes),))

    def tested(p, s):
        """The probabilities of the tested classes."""
        found = {}
        for name in dict.fromkeys(test):
            i = classes.index(name)
            found[name] = {
                "probability": round(float(p[i]), 3),
                "spread": round(float(s[i]), 3),
                "threshold": round(float(thresholds[i]), 3),
                "seen": bool(p[i] > thresholds[i]),
            }
        return found

    wanted = [r for r in range(len(spectra)) if not open_beam[r]]
    if wanted:
        rows = spectra[wanted]
        # Bins with no counts are NaN; give them the level of the spectrum.
        fill = np.nanmedian(rows, axis=1, keepdims=True)
        rows = np.where(np.isfinite(rows), rows, fill)
        predictions, probabilities = predict(model, rows, classes, threshold)
        spreads = member_probabilities(model, rows).std(axis=0)
        for region, name, p, s in zip(wanted, predictions, probabilities, spreads):
            order = np.argsort(p)[::-1][:top]
            records[region]["cnn"] = {
                "element": name,
                "probabilities": {classes[i]: round(float(p[i]), 3) for i in order},
                "spread": {classes[i]: round(float(s[i]), 3) for i in order},
            }
            if test:
                records[region]["cnn"]["tested"] = tested(p, s)

    if layers and errors is not None:
        found = find_layers(spectra, errors, open_beam, sigma=layer_sigma)
        if found:
            tops = sorted(found)
            # unusable bins of a layer are set to its level, which is 1
            rows = np.vstack([np.nan_to_num(found[t]["layer"], nan=1.0) for t in tops])
            predictions, probabilities = predict(model, rows, classes, threshold)
            spreads = member_probabilities(model, rows).std(axis=0)
            for t, name, p, s in zip(tops, predictions, probabilities, spreads):
                order = np.argsort(p)[::-1][:top]
                base = int(found[t]["base"])
                # Scaling ln T by k is exact only before the resolution
                # broadens the dips, so a thicker piece of the same
                # material leaves a residue shaped like the base's
                # resonances. A layer that looks like its base is most
                # likely that, not a new material.
                base_element = records[base].get("cnn", {}).get("element", "")
                same = set(name.split("+")) <= set(base_element.split("+"))
                records[t].setdefault("cnn", {})["layer"] = {
                    "over": base,
                    "k": round(float(found[t]["k"]), 3),
                    "explained": round(float(found[t]["explained"]), 3),
                    "dip_sigma": round(float(found[t]["dip"]), 1),
                    "element": name,
                    "probabilities": {classes[i]: round(float(p[i]), 3) for i in order},
                    "spread": {classes[i]: round(float(s[i]), 3) for i in order},
                    "same_as_base": bool(same and name != "none"),
                }
                if test:
                    records[t]["cnn"]["layer"]["tested"] = tested(p, s)
    return records


def _format(record: dict) -> str:
    """The probabilities of a record, with the spread of an ensemble."""
    spread = record.get("spread", {})
    return ", ".join(
        f"{k} {v:.2f}" + (f"±{spread[k]:.2f}" if spread.get(k, 0.0) > 0 else "")
        for k, v in record["probabilities"].items()
    )


def _tested(record: dict) -> str:
    """The tested classes of a record, e.g. ``'; tested Cu 0.04 (not seen)'``."""
    if not record.get("tested"):
        return ""
    return "; tested " + ", ".join(
        f"{name} {t['probability']:.2f}"
        + (f"±{t['spread']:.2f}" if t["spread"] > 0 else "")
        + ("" if t["seen"] else " (not seen)")
        for name, t in record["tested"].items()
    )


def describe_record(record: dict) -> list[str]:
    """A section's record as lines of text: what the CNN and the fit found.

    The record is one of those :func:`classify_sections` or
    :func:`section_records` gives, with the fit's answer as ``"fit"`` (a
    ``SearchResult`` or its ``to_dict()``) or ``"fit_error"``.
    """
    head = f"  section {record['region']} ({record['pixels']} px)"
    if record["open_beam"]:
        return [f"{head}: open beam, not classified"]
    mix = ""
    if "mix_of" in record:
        mix = (
            " [looks like "
            + " + ".join(f"{w:.2f} x section {j}" for j, w in record["mix_of"].items())
            + "]"
        )
    lines = [f"{head}{mix}"]
    cnn = record.get("cnn", {})
    if "element" in cnn:
        lines.append(f"    CNN: {cnn['element']} ({_format(cnn)}{_tested(cnn)})")
    if "layer" in cnn:
        layer = cnn["layer"]
        lines.append(
            f"    CNN, layer on top of section {layer['over']} "
            f"(k {layer['k']:.2f}, explains {layer['explained']:.0%}, "
            f"dip {layer['dip_sigma']:.0f} sigma): "
            f"{layer['element']} ({_format(layer)}{_tested(layer)})"
            + (
                " - the base's own element, so most likely a thickness difference"
                if layer["same_as_base"]
                else ""
            )
        )
    found = record.get("fit")
    if found is not None:
        if isinstance(found, dict):
            elements = [f"{e}" for e in found["elements"]] + [
                f"{e}?" for e in found["tentative"]
            ]
            summary = " ".join(elements) or "none"
            start, end = found["reduced_chi2_start"], found["reduced_chi2_end"]
            floor = found.get("floor", 0.0)
        else:
            summary = found.summary()
            start, end = found.reduced_chi2_start, found.reduced_chi2_end
            floor = found.floor
        floor_text = f", floor {floor:.3f}" if floor > 0 else ""
        lines.append(
            f"    fit: {summary} (reduced chi2 {start:.1f} -> {end:.1f}{floor_text})"
        )
    if "fit_error" in record:
        lines.append(f"    fit failed: {record['fit_error']}")
    for check in record.get("isotopes", {}).values():
        if hasattr(check, "summary"):
            lines.append(f"    {check.summary()}")
    return lines


def _check_isotopes(
    path, records, templates, used_flight_path, scale, offset, floor
) -> list[dict]:
    """Add the isotope checks of the elements found in a segmentation's sections."""
    elements = sorted(
        {
            e
            for r in records
            if isinstance(r.get("fit"), SearchResult)
            for e in r["fit"].elements
        }
    )
    isotopes = IsotopeTemplates(
        load_sections(path)["x_bins"],
        elements,
        instrument=run_instrument(path),
        flight_path=used_flight_path,
    )
    if isotopes.generator is None:
        return records
    return check_sections(
        path,
        records,
        templates,
        isotopes.transmission,
        isotopes.seen,
        energy_scale=scale,
        time_offset=offset,
        floor=floor,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Classify the sections of one or more segmentations."""
    parser = argparse.ArgumentParser(
        description="Identify the elements of each section of a segmentation with "
        "the CNN and/or the fit of the ENDF templates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--segmentation",
        required=True,
        nargs="+",
        type=Path,
        help="The segmentation .npz files.",
    )
    parser.add_argument(
        "--cnn-model",
        "--model",
        dest="cnn_model",
        type=Path,
        default=None,
        help="Classify with this network (from nrti-train-cnn), or 'default' "
        "for the one shipped with the package for each run's instrument.",
    )
    parser.add_argument(
        "--cnn-test",
        nargs="+",
        default=[],
        metavar="ELEMENT",
        help="With --cnn-model, elements whose probability is reported whatever it is.",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Find the elements by a greedy fit of the ENDF templates of every "
        "candidate element (element_search), which is not limited to the "
        "network's classes.",
    )
    parser.add_argument(
        "--floor",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FLOOR,
        help="With --fit, fit a floor, the share of the beam that misses the "
        "sample, as where a section only partly covers it.",
    )
    parser.add_argument(
        "--known",
        nargs="+",
        default=[],
        metavar="ELEMENT",
        help="With --fit, elements or isotopes (Ag-109) known to be in the sample: "
        "they are fitted first, and the fit looks for others.",
    )
    parser.add_argument(
        "--test",
        nargs="+",
        default=[],
        metavar="ELEMENT",
        help="With --fit, elements or isotopes to test: each is added on its own "
        "to the fit, and its significance is given.",
    )
    parser.add_argument(
        "--search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --fit, search for elements other than the known ones.",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="With --fit, fit only these sections (default: all).",
    )
    parser.add_argument(
        "--isotopes",
        action="store_true",
        help="With --fit, check whether the isotopes of each element found are in "
        "their natural proportions.",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="A JSON file of the results."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="The probability above which a multi-label network calls an element "
        "present (default: the thresholds saved with the network, or 0.5).",
    )
    parser.add_argument(
        "--no-layers",
        action="store_true",
        help="Do not look for sections that are another section with a layer on top.",
    )
    parser.add_argument(
        "--layer-sigma",
        type=float,
        default=5.0,
        help="The depth of dip, in sigma, the layer on top of a section must have.",
    )
    energy = parser.add_mutually_exclusive_group()
    energy.add_argument(
        "--calibrate",
        action="store_true",
        help="Find each run's energy scale from its own dips "
        "(energy_calibration) and move it to the true energy axis before classifying.",
    )
    parser.add_argument(
        "--time-offset",
        action="store_true",
        help="With --calibrate, fit a time offset with the energy scale.",
    )
    energy.add_argument(
        "--flight-path",
        type=float,
        nargs="+",
        default=None,
        help="The true flight path of each run in metres (one for all, or one per file).",
    )
    parser.add_argument(
        "--used-flight-path",
        type=float,
        default=None,
        help="The flight path the runs were converted to energy with, in metres "
        "(default: the one saved with each segmentation).",
    )
    args = parser.parse_args(argv)
    if args.cnn_model is None and not args.fit:
        parser.error("give --cnn-model, --fit, or both")
    if args.cnn_test and args.cnn_model is None:
        parser.error("--cnn-test needs --cnn-model")
    if args.isotopes and not args.fit:
        parser.error("--isotopes needs --fit")
    for given, name in (
        (args.known, "--known"),
        (args.test, "--test"),
        (args.sections, "--sections"),
    ):
        if given and not args.fit:
            parser.error(f"{name} needs --fit")
    if args.flight_path is not None and len(args.flight_path) not in (
        1,
        len(args.segmentation),
    ):
        parser.error("give one --flight-path, or one per segmentation file")

    # one network per instrument: "default" names each instrument's own
    try:
        instruments = [instrument_name_of(path) for path in args.segmentation]
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: could not read a segmentation: {exc}", file=sys.stderr)
        return 1
    networks, classes = {}, []
    if args.cnn_model is not None:
        try:
            for instrument in dict.fromkeys(instruments):
                networks[instrument] = load_model(args.cnn_model, instrument)
        except (OSError, KeyError, RuntimeError) as exc:
            print(f"Error: could not load the model: {exc}", file=sys.stderr)
            return 2
        classes = list(dict.fromkeys(c for _, own in networks.values() for c in own))
        print(f"the CNN's classes: {', '.join(classes)}")

    # every element that could be seen in the run, not just the network's
    # classes: an element the network does not know would otherwise be
    # lined up with one it does, at an absurd scale
    templates_of = GridTemplates(extra=classes + args.known + args.test)

    results = {}
    scales = {}
    for index, path in enumerate(args.segmentation):
        scale, offset = 1.0, 0.0
        templates = None
        try:
            used = args.used_flight_path or used_flight_path_of(path)
            offset = time_offset_of(path)
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: could not read {path}: {exc}", file=sys.stderr)
            return 1
        if args.calibrate or args.fit:
            try:
                templates, _ = templates_of.of_segmentation(path)
            except (OSError, KeyError, ValueError) as exc:
                print(f"Error: could not build the templates: {exc}", file=sys.stderr)
                return 2
        model, own_classes = networks.get(instruments[index], (None, []))
        if model is not None:
            warning = instrument_warning(model, instruments[index])
            if warning is not None:
                print(f"Warning: {path}: {warning}", file=sys.stderr)
        if args.flight_path is not None:
            length = args.flight_path[0 if len(args.flight_path) == 1 else index]
            scale = (used / length) ** 2
        elif args.calibrate:
            try:
                estimate = segmentation_scale(
                    path,
                    templates,
                    used_flight_path=used,
                    fit_time_offset=args.time_offset,
                )
            except (OSError, KeyError, ValueError) as exc:
                print(f"Error: could not calibrate {path}: {exc}", file=sys.stderr)
                return 1
            scale, offset = estimate.scale, estimate.time_offset
        if scale != 1.0 or offset != 0.0:
            scales[str(path)] = {
                "energy_scale": round(scale, 5),
                "flight_path": round(used / np.sqrt(scale), 4),
                "time_offset": offset,
            }
        try:
            if model is not None:
                records = classify_sections(
                    path,
                    model,
                    own_classes,
                    threshold=args.threshold,
                    layers=not args.no_layers,
                    layer_sigma=args.layer_sigma,
                    energy_scale=scale,
                    time_offset=offset,
                    test=args.cnn_test,
                )
            else:
                records = section_records(path)
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: could not classify {path}: {exc}", file=sys.stderr)
            return 1
        if args.fit:
            try:
                fits = search_sections(
                    path,
                    templates,
                    energy_scale=scale,
                    time_offset=offset,
                    floor=args.floor,
                    known=args.known,
                    test=args.test,
                    search=args.search,
                    sections=args.sections,
                )
            except (OSError, KeyError, ValueError) as exc:
                print(f"Error: could not fit {path}: {exc}", file=sys.stderr)
                return 1
            for record, found in zip(records, fits, strict=True):
                for key in ("fit", "fit_error"):
                    if key in found:
                        record[key] = found[key]
            if args.isotopes:
                try:
                    records = _check_isotopes(
                        path, records, templates, used, scale, offset, args.floor
                    )
                except (OSError, KeyError, ValueError) as exc:
                    print(
                        f"Error: could not check the isotopes of {path}: {exc}",
                        file=sys.stderr,
                    )
                    return 1
        print(f"\n{path.name}")
        if scale != 1.0 or offset != 0.0:
            print(f"  {describe_calibration(scale, offset, used)}")
        for record in records:
            print("\n".join(describe_record(record)))
            if "fit" in record:
                record["fit"] = record["fit"].to_dict()
            if "isotopes" in record:
                record["isotopes"] = plain_checks(record["isotopes"])
        results[str(path)] = records

    if args.output is not None:
        if scales:
            # kept apart from the per-file lists of sections, so that
            # readers of the older layout still work
            results["energy_scales"] = scales
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
