"""Train a 1D CNN to identify the element of a neutron spectrum.

The network is trained on **synthetic** spectra made from the ENDF
cross-sections by :mod:`data_manipulation.synthesize`, and is tested on
the **measured** standards. The point of the exercise is to see
whether a network trained on theory can identify the real samples, and
how it compares with the dictionary fit.

The network is deliberately small. The spectra are 1246 bins long and
the features that matter are a handful of resonance dips, so a wide
network would only overfit the synthetic data.

The trained network can be saved with ``--model`` and used again
without retraining it::

    pixi run -e ml python train_cnn.py \\
        --dictionary dictionary_all_elements.npz --model cnn.pt

Example::

    pixi run -e ml python train_cnn.py --dictionary dictionary_all_elements.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from data_manipulation.dictionary import Dictionary
from data_manipulation.synthesize import SynthesisConfig, SyntheticGenerator

__all__ = [
    "build_dataset",
    "build_model",
    "load_model",
    "main",
    "predict",
    "save_model",
    "train",
]

# The measured standard of each element, in the dictionary.
STANDARD_OF = {
    "Ag": "Ag/Ag",
    "Au": "Au/Au_1foil",
    "Cu": "Cu/Cu",
    "Fe": "Fe/Fe_7f",
    "In": "In/In",
    "Nb": "Nb/Nb_disk_right",
    "Zn": "Zn/Zn",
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


def _features(spectra: np.ndarray) -> np.ndarray:
    """The features of the spectra.

    The level of each spectrum is removed, so that the network cannot
    use the brightness of the sample to identify it. The transmission
    is used rather than the cross-section, because the transmission is
    what the instrument measures: the cross-section is a peak and the
    measurement is a dip.

    Args:
        spectra: The spectra, one row per spectrum.

    Returns:
        The features, the same shape as the input.
    """
    return spectra / np.median(spectra, axis=1, keepdims=True)


def build_model(n_classes: int, n_features: int, pool: int = 64):
    """Build the network.

    The network is three convolutional blocks followed by an average
    pooling and a linear layer. The pooling keeps the network from
    depending on exactly where in the spectrum a resonance sits, which
    is the main nuisance parameter of the measurement.

    A larger pool keeps more of the positional information, at the cost
    of more parameters in the head. A pool of 64 was the best of the
    values tried.

    Args:
        n_classes: How many elements there are.
        n_features: How many bins each spectrum has.
        pool: How many bins the pooling leaves.

    Returns:
        The network, ready to be trained.
    """
    import torch
    from torch import nn

    class Block(nn.Module):
        """A convolution, a normalisation and an activation."""

        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 7, padding=3),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
            )

        def forward(self, x):
            return self.layers(x)

    class SpectrumCNN(nn.Module):
        """A 1D CNN for neutron spectra.

        The standardisation of the features is part of the network, so
        that the same normalisation is used when the network is
        trained and when it is used to predict.
        """

        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                Block(1, 32),
                Block(32, 64),
                Block(64, 128),
            )
            self.pool = nn.AdaptiveAvgPool1d(pool)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * pool, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, n_classes),
            )
            self.register_buffer("mean", torch.zeros(1, n_features))
            self.register_buffer("scale", torch.ones(1, n_features))

        def set_normalisation(self, mean, scale):
            """Set the mean and the scale of the features.

            Args:
                mean: The mean of each feature.
                scale: The standard deviation of each feature.
            """
            self.mean.copy_(mean.reshape(1, -1))
            self.scale.copy_(scale.reshape(1, -1))

        def forward(self, x):
            x = (x - self.mean) / self.scale
            x = self.features(x.unsqueeze(1))
            x = self.pool(x)
            return self.head(x)

    return SpectrumCNN()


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
) -> tuple[object, list[float]]:
    """Train the network and test it on the measured standards.

    Args:
        train_spectra: The synthetic training spectra.
        train_labels: The label of each training spectrum.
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

    Returns:
        The trained network and the accuracy after each epoch.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    classes = sorted(set(train_labels))
    index = {name: position for position, name in enumerate(classes)}

    x_train = torch.tensor(_features(train_spectra), dtype=torch.float32)
    y_train = torch.tensor([index[label] for label in train_labels], dtype=torch.long)
    x_test = torch.tensor(_features(test_spectra), dtype=torch.float32)
    y_test = torch.tensor([index[label] for label in test_labels], dtype=torch.long)

    # the features are standardised, so that the network does not have
    # to learn the scale of each bin
    mean = x_train.mean(dim=0)
    scale = x_train.std(dim=0) + 1.0e-8

    model = build_model(len(classes), x_train.shape[1], pool=pool)
    model.set_normalisation(mean, scale)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.CrossEntropyLoss()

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
            predictions = model(x_test).argmax(dim=1)
            accuracy = float((predictions == y_test).float().mean())
        history.append(accuracy)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  the epoch {epoch + 1:3d}: the accuracy {accuracy:.3f}")

    return model, history


def save_model(
    model,
    path: str | Path,
    classes: Sequence[str],
    *,
    metadata: dict | None = None,
) -> Path:
    """Save a trained network to a file.

    The file holds the weights of the network, the names of the classes
    it was trained on, and the settings needed to rebuild it. The
    standardisation of the features is part of the network, so it is
    saved with the weights and does not need to be recomputed.

    Args:
        model: The trained network.
        path: Where to write the file.
        classes: The names of the classes, in the order the network
            outputs them.
        metadata: Anything else worth keeping, such as the accuracy.

    Returns:
        The path that was written.
    """
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "classes": [str(name) for name in classes],
        "pool": int(model.pool.output_size),
        "n_features": int(model.mean.shape[-1]),
        "metadata": dict(metadata or {}),
    }
    torch.save(checkpoint, path)
    return path


def load_model(path: str | Path):
    """Load a network that was saved by :func:`save_model`.

    Args:
        path: The file to read.

    Returns:
        The network, ready to predict, and the names of its classes.
    """
    import torch

    checkpoint = torch.load(path, weights_only=False)
    model = build_model(
        len(checkpoint["classes"]),
        checkpoint["n_features"],
        pool=checkpoint["pool"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, list(checkpoint["classes"])


def predict(model, spectra: np.ndarray, classes: Sequence[str]):
    """Predict the element of each spectrum.

    Args:
        model: The trained network.
        spectra: The spectra, one row per spectrum.
        classes: The names of the classes, in the order the network
            outputs them.

    Returns:
        The predicted label of each spectrum and the probability of
        each class.
    """
    import torch

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(_features(spectra), dtype=torch.float32))
        probabilities = torch.softmax(logits, dim=1).numpy()
    predictions = [classes[int(index)] for index in probabilities.argmax(axis=1)]
    return predictions, probabilities


def linear_baseline(
    train_spectra: np.ndarray,
    train_labels: np.ndarray,
    test_spectra: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[float, list[str]]:
    """Fit a logistic regression on the same synthetic data.

    The linear model is the baseline the network has to beat. On this
    data it is at least as good as the network, which is worth knowing
    before spending effort on the architecture.

    Args:
        train_spectra: The synthetic training spectra.
        train_labels: The label of each training spectrum.
        test_spectra: The measured standards.
        test_labels: The label of each measured standard.

    Returns:
        The accuracy and the prediction for each measured standard.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(_features(train_spectra), train_labels)
    predictions = model.predict(_features(test_spectra))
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
        "--pool",
        type=int,
        default=64,
        help="How many bins the pooling of the network leaves.",
    )
    args = parser.parse_args(argv)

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

    try:
        generator = SyntheticGenerator.from_dictionary(
            args.dictionary, config=SynthesisConfig()
        )
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"the elements: {', '.join(symbols)}")
    test_spectra = np.vstack([profiles[STANDARD_OF[s]] for s in symbols])
    test_labels = np.asarray(symbols)
    print(f"the measured test set: {test_spectra.shape}")

    cnn_accuracies: list[float] = []
    baseline_accuracies: list[float] = []
    histories: list[list[float]] = []
    model = None
    classes: list[str] = []
    for trial in range(args.n_seeds):
        seed = args.seed + trial
        train_spectra, train_labels = build_dataset(
            generator, symbols, n_samples=args.n_samples, seed=seed
        )
        print(f"\nthe seed {seed}: the synthetic training set {train_spectra.shape}")

        model, history = train(
            train_spectra,
            train_labels,
            test_spectra,
            test_labels,
            epochs=args.epochs,
            seed=seed,
            pool=args.pool,
        )
        histories.append(history)

        import torch

        model.eval()
        with torch.no_grad():
            predictions = model(
                torch.tensor(_features(test_spectra), dtype=torch.float32)
            ).argmax(dim=1)
        classes = sorted(set(train_labels))
        for label, prediction in zip(test_labels, predictions):
            name = classes[int(prediction)]
            mark = "ok" if name == label else "WRONG"
            print(f"  the CNN: {label:3s} -> {name:3s} {mark}")
        cnn_accuracies.append(history[-1])

        baseline, baseline_predictions = linear_baseline(
            train_spectra, train_labels, test_spectra, test_labels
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
                    "history": histories,
                },
                indent=2,
            )
        )
        print(f"wrote {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
