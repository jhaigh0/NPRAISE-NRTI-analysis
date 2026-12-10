"""Train a 1D CNN to identify the element of a neutron spectrum.

The network is trained on **synthetic** spectra made from the ENDF
cross-sections by :mod:`nrti_analysis.analysis.synthesize`, and is tested on
the **measured** standards. The point of the exercise is to see
whether a network trained on theory can identify the real samples, and
how it compares with the dictionary fit.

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
    build_model,
    predict,
    save_model,
)
from nrti_analysis.analysis.dictionary import Dictionary
from nrti_analysis.analysis.synthesize import SynthesisConfig, SyntheticGenerator

# The effects of a real measurement that --augment adds to the
# synthetic spectra: an energy scale off by up to 0.5 %, a resolution
# 0.8 to 1.25 times the measured width, a flat background of up to 5 %
# and a slow baseline wave of up to 1 %.
AUGMENTATION = {
    "energy_shift": 0.005,
    "width_range": (0.8, 1.25),
    "background_range": (0.0, 0.05),
    "wave_amplitude": 0.01,
}

__all__ = [
    "build_dataset",
    "build_mixture_dataset",
    "calibrate_thresholds",
    "linear_baseline",
    "main",
    "train",
]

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


def build_dataset(
    generator: SyntheticGenerator,
    symbols: Sequence[str],
    *,
    n_samples: int = 50,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic training set.

    Each element gets its own seed, so that the elements do not share
    the same noise realisation.

    Args:
        generator: The generator the spectra come from.
        symbols: The elements to generate spectra for.
        n_samples: How many spectra to generate for each element.
        seed: The seed of the random number generator.

    Returns:
        The spectra and the label of each one.
    """
    spectra: list[np.ndarray] = []
    labels: list[str] = []
    for index, symbol in enumerate(symbols):
        result = generator.generate(symbol, n_samples=n_samples, seed=seed + index)
        spectra.append(result.spectra)
        labels.extend([symbol] * result.spectra.shape[0])
    return np.vstack(spectra), np.asarray(labels)


def build_mixture_dataset(
    generator: SyntheticGenerator,
    symbols: Sequence[str],
    *,
    n_samples: int = 50,
    max_elements: int = 2,
    detect_sigma: float = 5.0,
    max_density: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic training set of single elements and mixtures.

    Every combination of up to ``max_elements`` elements gets
    ``n_samples`` spectra, so the output layer stays one yes/no per
    element however many combinations there are.

    Each element of a spectrum draws its own areal density, log-uniformly
    over the range in which it can be seen at all
    (:meth:`SyntheticGenerator.visible_density_range`). One range for
    every element would leave the weak absorbers (Cu, Fe, Nb, Zn) flat:
    Fe only shows from about 0.16 atoms per barn, where Au is black.

    An element is labelled present only when its own part of the
    spectrum is ``detect_sigma`` from flat at that spectrum's counts
    (:meth:`SyntheticGenerator.significance`), so the outputs mean
    "detectably present". Labelling an element that cannot be seen
    teaches the network to hedge. A spectrum in which nothing can be
    seen has no label, which is the answer ``none``.

    Args:
        generator: The generator the spectra come from.
        symbols: The elements to generate spectra for.
        n_samples: How many spectra to generate for each combination.
        max_elements: The most elements in one spectrum.
        detect_sigma: The significance at which an element counts as
            present.
        max_density: The thickest sample of any element, in atoms per
            barn.
        seed: The seed of the random number generator.

    Returns:
        The spectra, and one row per spectrum of 0/1 targets, one column
        per element of ``symbols``.

    Raises:
        ValueError: If ``max_elements`` is below 1, ``detect_sigma`` is
            not positive, or an element cannot be seen at any density.
    """
    import itertools

    if max_elements < 1:
        raise ValueError(f"max_elements must be at least 1, but it is {max_elements}.")
    if detect_sigma <= 0.0:
        raise ValueError(f"detect_sigma must be positive, but it is {detect_sigma}.")

    ranges = {}
    for symbol in symbols:
        found = generator.visible_density_range(
            symbol, sigma=detect_sigma, max_density=max_density
        )
        if found is None:
            raise ValueError(
                f"'{symbol}' cannot be seen at {detect_sigma} sigma below "
                f"{max_density} atoms per barn, so it cannot be trained on."
            )
        ranges[symbol] = np.log(found)

    rng = np.random.default_rng(seed)
    spectra: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for size in range(1, min(max_elements, len(symbols)) + 1):
        for combination in itertools.combinations(range(len(symbols)), size):
            names = [symbols[i] for i in combination]
            for _ in range(n_samples):
                densities = np.exp([rng.uniform(*ranges[name]) for name in names])
                result = generator.generate_mixture(
                    names,
                    densities,
                    n_samples=1,
                    seed=int(rng.integers(2**31)),
                    density=float(densities.sum()),
                )
                total = generator.transmission(names, densities)
                target = np.zeros(len(symbols))
                for index, name, density in zip(combination, names, densities):
                    own = generator.transmission([name], [density])
                    z = generator.significance(own, result.counts[0], total)
                    target[index] = float(z >= detect_sigma)
                spectra.append(result.spectra)
                targets.append(target)
    return np.vstack(spectra), np.vstack(targets)


def train(
    train_spectra: np.ndarray,
    train_labels: np.ndarray,
    test_spectra: np.ndarray,
    test_labels: np.ndarray,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 0,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 1.0e-2,
    pool: int = 64,
    verbose: bool = True,
    classes: Sequence[str] | None = None,
    threshold: float = 0.5,
    features: str = "ratio",
) -> tuple[object, list[float]]:
    """Train the network and test it on the measured standards.

    With a 1D array of labels the network picks one element per spectrum
    (softmax and cross-entropy). With a 2D array of 0/1 targets, one
    column per element of ``classes``, it says yes or no to each element
    (sigmoid and binary cross-entropy), so a spectrum can hold several
    elements or none of them. A standard then counts as right only when
    its element is the only one above ``threshold``.

    Args:
        train_spectra: The synthetic training spectra.
        train_labels: The label of each training spectrum, or a 0/1 row
            of targets per spectrum for the multi-label network.
        test_spectra: The measured standards.
        test_labels: The label of each measured standard.
        epochs: How many times to go through the training set.
        batch_size: How many spectra to train on at a time.
        seed: The seed of the random number generator.
        learning_rate: The learning rate of the optimiser.
        weight_decay: The weight decay of the optimiser. It is needed,
            because there are only a few hundred training spectra and
            the network overfits them without it.
        pool: How many bins the pooling leaves.
        verbose: Whether to print the progress.
        classes: The element of each column of the targets. Needed for
            the multi-label network only.
        threshold: The probability above which the multi-label network
            calls an element present.
        features: The kind of features to train on, see :func:`_features`.

    Returns:
        The trained network and the accuracy after each epoch.

    Raises:
        ValueError: If the targets are 2D but ``classes`` does not match
            their columns.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_labels = np.asarray(train_labels)
    multilabel = train_labels.ndim == 2
    if multilabel:
        if classes is None or len(classes) != train_labels.shape[1]:
            raise ValueError("The multi-label targets need one class per column.")
        classes = list(classes)
    else:
        classes = sorted(set(train_labels))
    index = {name: position for position, name in enumerate(classes)}

    x_train = torch.tensor(_features(train_spectra, features), dtype=torch.float32)
    x_test = torch.tensor(_features(test_spectra, features), dtype=torch.float32)
    y_test = torch.tensor([index[label] for label in test_labels], dtype=torch.long)
    if multilabel:
        y_train = torch.tensor(train_labels, dtype=torch.float32)
        # the standard holds its own element and nothing else
        test_targets = torch.nn.functional.one_hot(y_test, len(classes)).bool()
    else:
        y_train = torch.tensor(
            [index[label] for label in train_labels], dtype=torch.long
        )

    # the features are standardised, so that the network does not have
    # to learn the scale of each bin
    mean = x_train.mean(dim=0)
    scale = x_train.std(dim=0) + 1.0e-8

    model = build_model(
        len(classes),
        x_train.shape[1],
        pool=pool,
        multilabel=multilabel,
        features=features,
    )
    model.set_normalisation(mean, scale)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()

    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    history: list[float] = []
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimiser.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimiser.step()

        model.eval()
        with torch.no_grad():
            outputs = model(x_test)
            if multilabel:
                present = torch.sigmoid(outputs) > threshold
                right = (present == test_targets).all(dim=1)
            else:
                right = outputs.argmax(dim=1) == y_test
            accuracy = float(right.float().mean())
        history.append(accuracy)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  the epoch {epoch + 1:3d}: the accuracy {accuracy:.3f}")

    return model, history


def calibrate_thresholds(
    probabilities: np.ndarray,
    targets: np.ndarray,
    false_positive_rate: float = 0.02,
) -> np.ndarray:
    """One threshold per element, set by its false-positive rate.

    Run the network on held-out synthetic spectra whose labels are
    known. For each element, the threshold is the ``1 -
    false_positive_rate`` quantile of its outputs on the spectra where
    it is not detectably present, so every element is called falsely at
    the same rate. A weak absorber, whose outputs stay low when it is
    absent, gets a low threshold; one the network often confuses with
    another gets a high one. Tuning for accuracy would instead depend on
    how often each element appears in the mixtures, which is a choice of
    the training set, not physics.

    Args:
        probabilities: The outputs, one row per spectrum and one column
            per element.
        targets: The 0/1 labels, of the same shape.
        false_positive_rate: The share of the spectra without an element
            in which it may be called.

    Returns:
        One threshold per element.

    Raises:
        ValueError: If the shapes differ, the rate is not in (0, 1), or
            an element is present in every spectrum.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets)
    if probabilities.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError(
            f"The probabilities {probabilities.shape} and the targets "
            f"{targets.shape} must have the same 2D shape."
        )
    if not 0.0 < false_positive_rate < 1.0:
        raise ValueError(
            f"false_positive_rate must be in (0, 1), but it is {false_positive_rate}."
        )
    thresholds = np.empty(probabilities.shape[1])
    for column in range(probabilities.shape[1]):
        absent = probabilities[targets[:, column] == 0, column]
        if absent.size == 0:
            raise ValueError(f"Element {column} is present in every spectrum.")
        thresholds[column] = np.quantile(absent, 1.0 - false_positive_rate)
    return thresholds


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
