"""The 1D CNN that identifies the elements of a neutron spectrum.

This module holds what is needed to use a trained network: building it,
saving and loading it, and predicting with it. Training it is done by
``scripts/train_cnn.py``, which is not part of the installed package.

PyTorch is imported only when a network is built or used, so the rest of
the package works without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

__all__ = [
    "FEATURES",
    "Ensemble",
    "build_model",
    "load_model",
    "member_probabilities",
    "predict",
    "save_model",
]


# The kinds of features a network can be trained on, see _features.
FEATURES = ("ratio", "depth")

# The smallest transmission, relative to the level of the spectrum, that
# the optical depth is taken of. Black resonances and empty bins would
# otherwise give an infinite or noise-dominated depth.
MIN_RELATIVE_TRANSMISSION = 1.0e-3


def _features(spectra: np.ndarray, kind: str = "ratio") -> np.ndarray:
    """The features of the spectra.

    The level of each spectrum is removed, so that the network cannot
    use the brightness of the sample to identify it. Two kinds are
    available:

    - ``'ratio'``: the transmission divided by its median. A dip in the
      measurement is a dip in the features.
    - ``'depth'``: the optical depth relative to the median,
      ``-ln(T / median(T))``. The optical depths of the elements of a
      mixture add (the transmissions multiply), so a mixture is the sum
      of its parts, which suits convolutions and linear models better
      than a product. The transmission is clipped at
      ``MIN_RELATIVE_TRANSMISSION`` of the level first.

    Args:
        spectra: The spectra, one row per spectrum.
        kind: One of :data:`FEATURES`.

    Returns:
        The features, the same shape as the input.

    Raises:
        ValueError: If ``kind`` is not known.
    """
    ratio = spectra / np.median(spectra, axis=1, keepdims=True)
    if kind == "ratio":
        return ratio
    if kind == "depth":
        return -np.log(np.clip(ratio, MIN_RELATIVE_TRANSMISSION, None))
    raise ValueError(f"The features must be one of {FEATURES}, not '{kind}'.")


def build_model(
    n_classes: int,
    n_features: int,
    pool: int = 64,
    multilabel: bool = False,
    features: str = "ratio",
):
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
        multilabel: Whether each output is an independent yes/no for
            its element (a sigmoid) rather than one of a set of
            exclusive classes (a softmax). The layers are the same; the
            flag decides how the outputs are trained and read.
        features: The kind of features the network reads, see
            :func:`_features`. It is kept with the network, so that a
            saved network is always given the features it was trained on.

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

    model = SpectrumCNN()
    model.multilabel = bool(multilabel)
    if features not in FEATURES:
        raise ValueError(f"The features must be one of {FEATURES}, not '{features}'.")
    model.feature_kind = features
    return model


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

    members = model.members if isinstance(model, Ensemble) else [model]
    first = members[0]
    checkpoint = {
        "classes": [str(name) for name in classes],
        "pool": int(first.pool.output_size),
        "n_features": int(first.mean.shape[-1]),
        "multilabel": bool(getattr(first, "multilabel", False)),
        "features": getattr(first, "feature_kind", "ratio"),
        "metadata": dict(metadata or {}),
    }
    if isinstance(model, Ensemble):
        checkpoint["members"] = [member.state_dict() for member in members]
    else:
        checkpoint["state_dict"] = model.state_dict()
    torch.save(checkpoint, path)
    return path


class Ensemble:
    """Several networks of the same kind whose probabilities are averaged.

    Networks trained with different seeds, on different synthetic data,
    disagree most where they are extrapolating, which is exactly where the
    measured spectra differ from the synthetic ones. The average is
    steadier than any one of them, and the spread between them
    (:func:`member_probabilities`) says how far to trust it.

    Attributes:
        members: The networks.
        multilabel: Whether they say yes or no to each element.
        feature_kind: The kind of features they read.
    """

    def __init__(self, members: Sequence):
        members = list(members)
        if not members:
            raise ValueError("An ensemble needs at least one network.")
        kinds = {
            (
                bool(getattr(m, "multilabel", False)),
                getattr(m, "feature_kind", "ratio"),
                int(m.mean.shape[-1]),
            )
            for m in members
        }
        if len(kinds) != 1:
            raise ValueError(
                "The networks of an ensemble must have the same outputs, "
                "features and number of bins."
            )
        self.members = members
        self.multilabel = bool(getattr(members[0], "multilabel", False))
        self.feature_kind = getattr(members[0], "feature_kind", "ratio")

    def eval(self):
        """Put every member into evaluation mode."""
        for member in self.members:
            member.eval()
        return self


def load_model(path: str | Path):
    """Load a network or an ensemble that was saved by :func:`save_model`.

    Args:
        path: The file to read.

    Returns:
        The network (or :class:`Ensemble`), ready to predict, and the
        names of its classes.
    """
    import torch

    checkpoint = torch.load(path, weights_only=False)

    def build(state_dict):
        model = build_model(
            len(checkpoint["classes"]),
            checkpoint["n_features"],
            pool=checkpoint["pool"],
            multilabel=checkpoint.get("multilabel", False),
            # networks saved before the choice existed were trained on ratios
            features=checkpoint.get("features", "ratio"),
        )
        model.load_state_dict(state_dict)
        model.eval()
        return model

    if "members" in checkpoint:
        model = Ensemble([build(state) for state in checkpoint["members"]])
    else:
        model = build(checkpoint["state_dict"])
    return model, list(checkpoint["classes"])


def member_probabilities(model, spectra: np.ndarray) -> np.ndarray:
    """The probabilities each network of a model gives.

    Args:
        model: A network or an :class:`Ensemble`.
        spectra: The spectra, one row per spectrum.

    Returns:
        An array of shape (networks, spectra, classes). A single network
        is an ensemble of one.
    """
    import torch

    members = model.members if isinstance(model, Ensemble) else [model]
    x = torch.tensor(
        _features(spectra, getattr(members[0], "feature_kind", "ratio")),
        dtype=torch.float32,
    )
    result = []
    with torch.no_grad():
        for member in members:
            member.eval()
            logits = member(x)
            if getattr(member, "multilabel", False):
                result.append(torch.sigmoid(logits).numpy())
            else:
                result.append(torch.softmax(logits, dim=1).numpy())
    return np.stack(result)


def predict(
    model,
    spectra: np.ndarray,
    classes: Sequence[str],
    threshold: float | Sequence[float] = 0.5,
):
    """Predict the element of each spectrum.

    For a multi-label network each probability is that element's own
    yes/no, so they do not sum to one. The prediction is then every
    element above ``threshold``, joined with ``+`` (e.g. ``'Gd+Ta'``),
    or ``'none'`` when no element is. For an :class:`Ensemble` the
    probabilities are the mean over its networks.

    Args:
        model: The trained network, or an ensemble.
        spectra: The spectra, one row per spectrum.
        classes: The names of the classes, in the order the network
            outputs them.
        threshold: The probability above which a multi-label network
            calls an element present: one value for every element, or
            one per class (see ``calibrate_thresholds`` in ``scripts/train_cnn.py``).

    Returns:
        The predicted label of each spectrum and the probability of
        each class.
    """
    probabilities = member_probabilities(model, spectra).mean(axis=0)
    if getattr(model, "multilabel", False):
        limits = np.broadcast_to(np.asarray(threshold, dtype=float), (len(classes),))
        predictions = [
            "+".join(classes[i] for i in np.flatnonzero(row > limits)) or "none"
            for row in probabilities
        ]
    else:
        predictions = [classes[int(index)] for index in probabilities.argmax(axis=1)]
    return predictions, probabilities
