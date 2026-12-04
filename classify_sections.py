"""Identify the element of each section found by the segmentation.

The sections come from :mod:`data_manipulation.segmentation`, and each one
that has resonance dips is passed to a CNN trained by ``train_cnn.py``.
Sections flagged ``open_beam`` (no dips: open beam, or an even absorber
such as a holder) have nothing to identify and are skipped.

A single-label CNN is a closed-set classifier: it always answers with one
of the elements it was trained on. A section of anything else gets the
nearest of those, often with a high probability, so check the answer
against the spectrum.

A multi-label CNN (``train_cnn.py --max-elements 2``) says yes or no to
each element on its own, so a section can come out as ``Gd+Ta``, or as
``none`` when no element passes the threshold.

Example::

    pixi run python -m data_manipulation.segmentation \\
        --sample sample.nxs --empty empty.nxs --output regions.npz
    pixi run -e ml python classify_sections.py \\
        --segmentation regions.npz --model cnn.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from train_cnn import load_model, predict


def classify_sections(
    path: str | Path,
    model,
    classes: Sequence[str],
    top: int = 3,
    threshold: float = 0.5,
) -> list[dict]:
    """Classify the sections of a saved segmentation.

    Args:
        path: The ``.npz`` file written by ``save_segmentation``.
        model: The trained network.
        classes: The names of its classes.
        top: How many of the most likely elements to report.
        threshold: The probability above which a multi-label network
            calls an element present.

    Returns:
        One record per section: its region number, pixels, whether it is
        open beam, its weights as a mix of other sections (if it is one),
        and for the others the predicted element and the ``top`` most
        likely elements with their probabilities.
    """
    with np.load(path) as data:
        spectra = np.asarray(data["spectra_samples"], dtype=float)
        open_beam = np.asarray(data["open_beam"], dtype=bool)
        pixels = np.asarray(data["region_pixels"], dtype=int)
        mixture = data["mixture_of_region"] if "mixture_of_region" in data else None

    records = []
    for region in range(len(spectra)):
        record = {
            "region": region,
            "pixels": int(pixels[region]),
            "open_beam": bool(open_beam[region]),
        }
        if mixture is not None and np.any(mixture[region] > 0):
            record["mix_of"] = {
                int(j): round(float(w), 3) for j, w in enumerate(mixture[region]) if w > 0
            }
        records.append(record)

    wanted = [r for r in range(len(spectra)) if not open_beam[r]]
    if wanted:
        rows = spectra[wanted]
        # Bins with no counts are NaN; give them the level of the spectrum.
        fill = np.nanmedian(rows, axis=1, keepdims=True)
        rows = np.where(np.isfinite(rows), rows, fill)
        predictions, probabilities = predict(model, rows, classes, threshold)
        for region, name, p in zip(wanted, predictions, probabilities):
            order = np.argsort(p)[::-1][:top]
            records[region]["element"] = name
            records[region]["probabilities"] = {classes[i]: round(float(p[i]), 3) for i in order}
    return records


def main(argv: Sequence[str] | None = None) -> int:
    """Classify the sections of one or more segmentations."""
    parser = argparse.ArgumentParser(
        description="Identify the element of each section of a segmentation with a CNN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--segmentation", required=True, nargs="+", type=Path, help="The segmentation .npz files."
    )
    parser.add_argument("--model", required=True, type=Path, help="The network from train_cnn.py.")
    parser.add_argument("--output", type=Path, default=None, help="A JSON file of the results.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="The probability above which a multi-label network calls an element present.",
    )
    args = parser.parse_args(argv)

    try:
        model, classes = load_model(args.model)
    except (OSError, KeyError, RuntimeError) as exc:
        print(f"Error: could not load the model: {exc}", file=sys.stderr)
        return 2
    print(f"the classes: {', '.join(classes)}")

    results = {}
    for path in args.segmentation:
        try:
            records = classify_sections(path, model, classes, threshold=args.threshold)
        except (OSError, KeyError, ValueError) as exc:
            print(f"Error: could not classify {path}: {exc}", file=sys.stderr)
            return 1
        results[str(path)] = records
        print(f"\n{path.name}")
        for record in records:
            head = f"  section {record['region']} ({record['pixels']} px)"
            if record["open_beam"]:
                print(f"{head}: open beam, not classified")
                continue
            probabilities = ", ".join(f"{k} {v:.2f}" for k, v in record["probabilities"].items())
            mix = ""
            if "mix_of" in record:
                mix = " [looks like " + " + ".join(
                    f"{w:.2f} x section {j}" for j, w in record["mix_of"].items()
                ) + "]"
            print(f"{head}: {record['element']} ({probabilities}){mix}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
