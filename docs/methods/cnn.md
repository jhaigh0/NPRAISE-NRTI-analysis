# The CNN

{meth}`~nrti_analysis.NRTIAnalysis.classify_cnn` (`cnn_model=`, or
`nrti-classify --cnn-model`) gives each section's spectrum to a trained
one-dimensional convolutional network. It needs PyTorch and safetensors
(see [Getting started](../getting_started.md#installing)).

## The network

The network has three convolutional blocks, an average pooling that keeps
it from depending on exactly where a resonance sits, and a small dense head.
It reads the spectrum divided by its median, so only its shape is used, on
the energy bins it was trained on. A run must therefore be binned the same
way, and it is moved onto the calibrated energy axis first when the
calibration was run.

The networks are trained on spectra made from the ENDF cross-sections, with
random thicknesses, counting noise and mixtures, and the training is done
by the developers (see [Developing](../developing.md#training-the-cnn)).

:::{warning}
A network only knows the elements it was trained on. An element it was not
trained on is either missed or reported as one it knows. Use the
[fit](fit.md) to look for anything else.
:::

A network is also trained for one instrument's resolution and binning,
which is saved with it. A run from another instrument gives a warning.

## The answer

Each output is the independent probability that one element is present, so
a section can be one element, several (`Gd+Ta`), or `none`. An element is
called when its probability is above its threshold: by default the
thresholds saved with the network, or 0.5. Give `cnn_threshold=`
(`--threshold`) to use one of your own for every element.

A model can be an **ensemble** of networks trained with different seeds.
Their probabilities are averaged, and the spread between them is shown
after each one:

```text
CNN: Gd+Ta (Ta 0.78±0.14, Gd 0.53±0.07, Mn 0.13±0.04)
```

A large spread means the networks disagree, so the call is less certain.
The summary lists the `cnn_top` (3) most likely elements.

## Layers

Transmissions of layers multiply. So when a section is another section with
something on top, dividing the two cancels what they share and leaves the
layer. Each section is fitted against every other section that is not open
beam:

$$
\ln T_\text{section} = c + k \ln T_\text{base} + \ln T_\text{layer}
$$

with bins more than $3\sigma$ off cut and the fit repeated, so the layer's
own dips do not pull $k$. The base that explains most of the section's shape
is kept. When it explains at least 75 % of the shape and the layer still has
a dip of at least `cnn_layer_sigma` ($5\sigma$), the layer is classified on
its own:

```text
CNN, layer on top of section 1 (k 1.08, explains 93%, dip 12 sigma): Gd+Hg (Gd 0.68±0.06, ...)
```

A layer of the base's own element most likely means the two sections differ
in thickness. Scaling $\ln T$ by $k$ is exact only before the resolution
broadens the dips, so a thicker piece of a strong absorber leaves a residue
shaped like its own resonances. Set `cnn_layers=False` (`--no-layers`) to
turn the layer test off.

## Model files

A network is a `.safetensors` file. It holds the weights, the classes, the
settings needed to rebuild the network, how it reads a spectrum, and its
thresholds. Unlike a pickled PyTorch checkpoint, loading it cannot run
code. See {mod}`~nrti_analysis.analysis.cnn` for loading one and predicting
with it directly.
