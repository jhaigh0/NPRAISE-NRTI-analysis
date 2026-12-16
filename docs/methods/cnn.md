# The CNN

{meth}`~nrti_analysis.NRTIAnalysis.classify_cnn` (`cnn_model=`, or
`nrti-classify --cnn-model`) gives each section's spectrum to a trained
one-dimensional convolutional network. It needs PyTorch and safetensors
(see [Getting started](../getting_started.md#installing)).

## The network

The network reads the spectrum divided by its median, so only its shape is
used, on the energy bins it was trained on. A run must therefore be binned
the same way, and it is moved onto the calibrated energy axis first when the
calibration was run.

Four convolutional blocks turn each bin into features that describe the
spectrum around it, such as the edge or the bottom of a dip. The network is
then told where each element's dips are: each element has two templates,
its own optical depth at a thin and a thick sample with the smooth trend
taken off, made from the ENDF cross-sections on the network's bins. The
features are averaged under each template, weighted by the depth of its
dips, and one small dense head, shared by every element, turns those
averages and the average over the whole spectrum into that element's
probability. The head only has to learn what dips look like, not where each
element's are, so what it learns on one element helps with the others.

The networks are trained on spectra made from the ENDF cross-sections, with
random thicknesses, counting noise and mixtures (see
[Training a network](#training-a-network)).

:::{warning}
A network only knows the elements it was trained on. An element it was not
trained on is either missed or reported as one it knows. Use the
[fit](fit.md) to look for anything else.
:::

A network is also trained for one instrument's resolution and one set of
energy bins, which are saved with it. A run from another instrument gives a
warning, and a run binned differently is refused.

## The shipped network

The package includes one network, `default` (`cnn_model="default"`, or
`--cnn-model default`): an ensemble of 3 networks for 40 elements, trained
for nGEM runs binned on the 1246 bins from 1 to 500 eV with
`train_network`'s defaults. The elements are Ag, As, Au, Br, Cd, Co, Cs,
Cu, Dy, Er, Eu, Fe, Gd, Hf, Hg, I, In, Ir, La, Lu, Mn, Mo, Nb, Nd, Ni, Os,
Pd, Pt, Re, Rh, Sb, Sm, Sn, Ta, Tl, Tm, W, Yb, Zn and Zr. For other
elements or another binning, train a network (see
[Training a network](#training-a-network)).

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

To check particular elements, give them as `cnn_test`
(`nrti-classify --cnn-test Cu Tm`). Their probabilities are reported
whatever they are, marked *not seen* when below their threshold:

```text
CNN: Au+In (Au 1.00, In 0.94±0.05, La 0.85±0.09; tested Cu 0.25±0.17 (not seen), Tm 0.41±0.14 (not seen))
```

Only the network's own classes can be tested. In Python, they are in
`section["cnn"]["tested"]`.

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

## Training a network

A network can be trained for the bins, instrument and flux of a run, and for
the elements expected in it. Training needs PyTorch and safetensors, as the
CNN does, and uses the ENDF database. From a segmentation saved by
`nrti-segment`:

```bash
nrti-train-cnn --segmentation regions.npz --elements Au In Ag Gd Ta --output cnn.safetensors
```

or in Python, from a segmentation:

```python
from nrti_analysis import NRTIAnalysis
from nrti_analysis.analysis.training import train_network

sections = NRTIAnalysis(sample="sample.nxs", empty="empty.nxs").segment()
network = train_network(
    sections.x_bins,
    ["Au", "In", "Ag", "Gd", "Ta"],
    flux=sections.flux,
    instrument=sections.instrument,
    flight_path=sections.used_flight_path,
)
network.save("cnn.safetensors")
```

The training spectra are made on the run's bins, with the instrument's
resolution and the run's flux for the counting noise:

- Each network gets `per_element` (275) spectra per element. Each spectrum
  holds each element with the same chance, `mean_elements` (2) of them on
  average and at most `max_elements` (4); a spectrum can hold none. Each
  element's areal density is drawn log-uniformly from the thinnest sample
  that is `detect_sigma` (5σ) from flat at the highest counts, to the
  thickest whose median transmission is 5 %, at most $10^4$ times the
  thinnest and `max_density` (0.3 atoms per barn).
- An element is labelled present only when its own absorption is
  `detect_sigma` from flat at that spectrum's counts, which are drawn
  log-uniformly over `count_range` (300 to 300 000 per bin).
- With `augment` (on), each spectrum also gets an energy-scale error of up
  to 0.5 %, a resolution width of 0.8 to 1.25 times the instrument's, a flat
  background of up to 5 % and a baseline wave of up to 1 %.
- `ensemble` (3) networks are trained for `epochs` (10) passes, each on its
  own spectra from its own starting weights, and their probabilities are
  averaged. Each element's spectra with it are weighted by how rare they
  are (`balance`).
- Each element's threshold is set so that it is called in
  `false_positive_rate` (2 %) of held-out synthetic spectra without it, and
  saved with the network.

The time grows in proportion to the number of elements: 40 elements take
about 45 minutes on a laptop's CPU. `layout="full"` (`--layout full`)
trains the older network without templates, whose dense head learns where
each element's dips are. Run `nrti-train-cnn --help` for every option.

## Model files

A network is a `.safetensors` file. It holds the weights, the classes, the
settings needed to rebuild the network (with its elements' templates), how it reads a spectrum, its
thresholds, its instrument and energy bins, and the training settings. Unlike a pickled PyTorch checkpoint, loading it cannot run
code. See {mod}`~nrti_analysis.analysis.cnn` for loading one and predicting
with it directly.
