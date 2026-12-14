"""Train a 1D CNN on the dictionary's grid and test it on the measured standards.

The research counterpart of :mod:`nrti_analysis.analysis.training` (which
this uses): the network is trained on **synthetic** spectra on the grid of a
dictionary of measured standards, with their brightness, and is scored on
those **measured** standards, against a linear baseline.

The network is deliberately small. The spectra are 1246 bins long and
the features that matter are a handful of resonance dips, so a wide
network would only overfit the synthetic data.

The trained network can be saved with ``--model`` and used again
without retraining it::

    pixi run -e ml python scripts/train_cnn.py \\
        --dictionary dictionary_all_elements.npz --model cnn.safetensors

Example::

    pixi run -e ml python scripts/train_cnn.py --dictionary dictionary_all_elements.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nrti_analysis.analysis.cnn import (
    FEATURES,
    Ensemble,
    _features,
    predict,
    save_model,
)
from nrti_analysis.analysis.dictionary import Dictionary
from nrti_analysis.analysis.synthesize import SynthesisConfig, SyntheticGenerator
from nrti_analysis.analysis.training import (
    AUGMENTATION,
    build_dataset,
    build_mixture_dataset,
    train,
)

__all__ = ["linear_baseline", "main"]

# The measured standard of each element, in the dictionary. Each one sets
# the brightness of its element's synthetic spectra and is in the test set.
STANDARD_OF = {
    "Ag": "Ag/Ag",
    "Au": "Au/Au_1foil",
    "Cu": "Cu/Cu",
    "In": "In/In",
    "Nb": "Nb/Nb_disk_right",
    "Zn": "Zn/Zn",
}

# Measured spectra that are only tested on, labelled by what they show
# rather than by what they were sold as. Fe has no resonances between 1
# and 500 eV, so the only dip of the Fe standard is the 341 eV resonance
# of the Mn in it, and it is a test of Mn. Its element is trained from the
# ENDF data alone, and the spectrum is kept out of the synthesis entirely.
TEST_ONLY = {
    "Mn": "Fe/Fe_7f",
}


def linear_baseline(
    train_spectra: np.ndarray,
    train_labels: np.ndarray,
    test_spectra: np.ndarray,
    test_labels: np.ndarray,
    classes: Sequence[str] | None = None,
    features: str = "ratio",
) -> tuple[float, list[str]]:
    """Fit a logistic regression on the same synthetic data.

    The linear model is the baseline the network has to beat. On this
    data it is at least as good as the network, which is worth knowing
    before spending effort on the architecture.

    With 2D 0/1 targets it fits one yes/no regression per element, the
    linear counterpart of the multi-label network, and scores a standard
    as right only when its element is the only one predicted.

    Args:
        train_spectra: The synthetic training spectra.
        train_labels: The label of each training spectrum, or a 0/1 row
            of targets per spectrum.
        test_spectra: The measured standards.
        test_labels: The label of each measured standard.
        classes: The element of each column of 2D targets.
        features: The kind of features to fit on, see :func:`_features`.

    Returns:
        The accuracy and the prediction for each measured standard.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train_labels = np.asarray(train_labels)
    if train_labels.ndim == 2:
        model = make_pipeline(
            StandardScaler(), OneVsRestClassifier(LogisticRegression(max_iter=5000))
        )
        model.fit(_features(train_spectra, features), train_labels.astype(int))
        present = model.predict(_features(test_spectra, features))
        predictions = np.asarray(
            [
                "+".join(classes[i] for i in np.flatnonzero(row)) or "none"
                for row in present
            ]
        )
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(_features(train_spectra, features), train_labels)
        predictions = model.predict(_features(test_spectra, features))
    accuracy = float(np.mean(predictions == test_labels))
    return accuracy, [str(value) for value in predictions]


def main(argv: Sequence[str] | None = None) -> int:
    """Train the network on synthetic data and test it on the real data.

    Returns:
        ``0`` on success, non-zero on failure.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train a 1D CNN on synthetic spectra made from the ENDF "
            "cross-sections, and test it on the measured standards."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dictionary",
        required=True,
        type=Path,
        help="Path to the dictionary .npz file of measured spectra.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=50,
        help="How many synthetic spectra to make for each element.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="How many times to go through the training set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="The seed of the random number generator.",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=3,
        help=(
            "How many times to repeat the whole thing with different "
            "seeds. The accuracy varies by about one element between "
            "the seeds, so a single run is not a reliable number."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path of the JSON file to write the results to.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Path of the file to save the trained network to. The "
            "network of the last seed is saved, so that it can be used "
            "on new spectra without retraining it."
        ),
    )
    parser.add_argument(
        "--unmeasured",
        nargs="*",
        default=[],
        help=(
            "Elements with no measured standard to train on as well, from "
            "the ENDF cross-sections alone (e.g. Gd Ta). They cannot be "
            "scored, because there is nothing measured to test them on."
        ),
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=64,
        help="How many bins the pooling of the network leaves.",
    )
    parser.add_argument(
        "--multilabel",
        action="store_true",
        help=(
            "Train one yes/no output per element instead of one choice "
            "among them, so a spectrum can hold several elements, or none "
            "of those trained on. Implied by --max-elements above 1."
        ),
    )
    parser.add_argument(
        "--max-elements",
        type=int,
        default=1,
        help=(
            "The most elements mixed in one training spectrum. Every "
            "combination up to this size gets --n-samples spectra."
        ),
    )
    parser.add_argument(
        "--detect-sigma",
        type=float,
        default=5.0,
        help=(
            "Multi-label only: an element of a training spectrum is labelled "
            "present when its own shape is this many sigma from flat."
        ),
    )
    parser.add_argument(
        "--max-density",
        type=float,
        default=0.3,
        help="Multi-label only: the thickest sample of any element, in atoms per barn.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="The probability above which the multi-label network calls an element present.",
    )
    parser.add_argument(
        "--ensemble",
        type=int,
        default=1,
        help=(
            "How many networks to train for each seed, each on its own "
            "synthetic data. Their probabilities are averaged, and they are "
            "saved together as one model."
        ),
    )
    parser.add_argument(
        "--features",
        choices=FEATURES,
        default="ratio",
        help=(
            "What the network reads: the transmission over its median "
            "('ratio'), or the optical depth relative to it ('depth'), in "
            "which a mixture is the sum of its parts."
        ),
    )
    parser.add_argument(
        "--count-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help=(
            "The counts per bin of the synthetic sample runs (default: the "
            "synthesizer's). The sections of a segmentation are sums over "
            "many pixels, so they can have far more counts than one standard, "
            "and the top of the range also sets how faint an element can be "
            "and still be trained on."
        ),
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help=(
            "Add the effects of a real measurement that the model leaves "
            "out to every synthetic spectrum: a small energy shift, a wider "
            "or narrower resolution, a flat background and a slow baseline "
            "wave (see AUGMENTATION)."
        ),
    )
    args = parser.parse_args(argv)
    if args.ensemble < 1:
        parser.error("--ensemble must be at least 1")
    multilabel = args.multilabel or args.max_elements > 1
    settings = dict(AUGMENTATION) if args.augment else {}
    if args.count_range is not None:
        settings["count_range"] = tuple(args.count_range)
    config = SynthesisConfig(**settings)

    try:
        dictionary = Dictionary.load(args.dictionary)
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: could not load dictionary: {exc}", file=sys.stderr)
        return 2

    profiles = {entry.name: entry.profile for entry in dictionary.entries}
    symbols = [symbol for symbol, name in STANDARD_OF.items() if name in profiles]
    if not symbols:
        print(
            "Error: the dictionary holds none of the measured standards.",
            file=sys.stderr,
        )
        return 2

    test_only = [(label, name) for label, name in TEST_ONLY.items() if name in profiles]
    unmeasured = list(
        dict.fromkeys(args.unmeasured + [label for label, _ in test_only])
    )
    unmeasured = [s for s in unmeasured if s not in symbols]
    try:
        generator = SyntheticGenerator.from_dictionary(
            args.dictionary,
            config=config,
            unmeasured=unmeasured,
            exclude=list(TEST_ONLY.values()),
        )
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"the elements: {', '.join(symbols)}")
    if unmeasured:
        print(f"the elements with no measured standard: {', '.join(unmeasured)}")
    for label, name in test_only:
        print(f"tested only: {name} as {label}")
    test_spectra = np.vstack(
        [profiles[STANDARD_OF[s]] for s in symbols]
        + [profiles[name] for _, name in test_only]
    )
    test_labels = np.asarray(symbols + [label for label, _ in test_only])
    print(f"the measured test set: {test_spectra.shape}")

    cnn_accuracies: list[float] = []
    baseline_accuracies: list[float] = []
    histories: list[list[float]] = []
    model = None
    classes: list[str] = []
    member_accuracies: list[list[float]] = []
    for trial in range(args.n_seeds):
        seed = args.seed + trial
        members = []
        trial_member_accuracies = []
        first_data = None
        for member in range(args.ensemble):
            # each member gets its own synthetic data as well as its own
            # initial weights; an ensemble of one keeps the old seeds
            member_seed = seed if args.ensemble == 1 else 1000 * seed + member
            if multilabel:
                classes = sorted(symbols + unmeasured)
                try:
                    train_spectra, train_labels = build_mixture_dataset(
                        generator,
                        classes,
                        n_samples=args.n_samples,
                        max_elements=args.max_elements,
                        detect_sigma=args.detect_sigma,
                        max_density=args.max_density,
                        seed=member_seed,
                    )
                except ValueError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 2
                if member == 0:
                    rates = ", ".join(
                        f"{name} {rate:.2f}"
                        for name, rate in zip(classes, train_labels.mean(axis=0))
                    )
                    print(
                        f"the share of training spectra each element is seen in: {rates}"
                    )
                    print(
                        "the share in which nothing is seen: "
                        f"{float(np.mean(train_labels.sum(axis=1) == 0)):.2f}"
                    )
            else:
                train_spectra, train_labels = build_dataset(
                    generator,
                    symbols + unmeasured,
                    n_samples=args.n_samples,
                    seed=member_seed,
                )
                classes = sorted(set(train_labels))
            if first_data is None:
                first_data = (train_spectra, train_labels)
            print(
                f"\nthe seed {seed}, network {member + 1} of {args.ensemble}: "
                f"the synthetic training set {train_spectra.shape}"
            )

            network, history = train(
                train_spectra,
                train_labels,
                test_spectra,
                test_labels,
                epochs=args.epochs,
                seed=member_seed,
                pool=args.pool,
                classes=classes if multilabel else None,
                threshold=args.threshold,
                features=args.features,
            )
            histories.append(history)
            members.append(network)
            trial_member_accuracies.append(history[-1])

        model = members[0] if args.ensemble == 1 else Ensemble(members)
        member_accuracies.append(trial_member_accuracies)
        predictions, _ = predict(model, test_spectra, classes, args.threshold)
        if args.ensemble > 1:
            print(
                "  the accuracy of each network: "
                + ", ".join(f"{a:.3f}" for a in trial_member_accuracies)
            )
        for label, name in zip(test_labels, predictions):
            mark = "ok" if name == label else "WRONG"
            print(f"  the CNN: {label:3s} -> {name:3s} {mark}")
        cnn_accuracies.append(float(np.mean(np.asarray(predictions) == test_labels)))

        train_spectra, train_labels = first_data
        baseline, baseline_predictions = linear_baseline(
            train_spectra,
            train_labels,
            test_spectra,
            test_labels,
            classes if multilabel else None,
            features=args.features,
        )
        for label, prediction in zip(test_labels, baseline_predictions):
            mark = "ok" if prediction == label else "WRONG"
            print(f"  the linear: {label:3s} -> {prediction:3s} {mark}")
        baseline_accuracies.append(baseline)

    accuracy = float(np.mean(cnn_accuracies))
    baseline = float(np.mean(baseline_accuracies))
    print()
    print(
        f"the CNN over {args.n_seeds} seeds: the accuracy {accuracy:.3f} "
        f"(the range {min(cnn_accuracies):.3f} to {max(cnn_accuracies):.3f})"
    )
    print(
        f"the linear baseline over {args.n_seeds} seeds: the accuracy "
        f"{baseline:.3f} "
        f"(the range {min(baseline_accuracies):.3f} to "
        f"{max(baseline_accuracies):.3f})"
    )

    if args.model is not None and model is not None:
        path = save_model(
            model,
            args.model,
            classes,
            x_bins=dictionary.x_bins,
            metadata={
                "accuracy": accuracy,
                "seed": args.seed + args.n_seeds - 1,
                "n_samples": args.n_samples,
                "epochs": args.epochs,
                "symbols": symbols,
                "unmeasured": unmeasured,
                "max_elements": args.max_elements,
                "detect_sigma": args.detect_sigma,
                "max_density": args.max_density,
                "count_range": list(config.count_range),
                "augment": args.augment,
                "features": args.features,
                "threshold": args.threshold,
                "ensemble": args.ensemble,
            },
        )
        print(f"wrote {path}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "symbols": symbols,
                    "n_samples": args.n_samples,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "n_seeds": args.n_seeds,
                    "accuracy": accuracy,
                    "cnn_accuracies": cnn_accuracies,
                    "baseline_accuracy": baseline,
                    "baseline_accuracies": baseline_accuracies,
                    "ensemble": args.ensemble,
                    "member_accuracies": member_accuracies,
                    "history": histories,
                },
                indent=2,
            )
        )
        print(f"wrote {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
