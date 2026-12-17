# Synthetic spectra from the ENDF cross-sections

A summary of [`src/nrti_analysis/analysis/synthesize.py`](../../src/nrti_analysis/analysis/synthesize.py):
what it generates, how, and what it is for.

---

## 1. Why

The measured spectra are expensive. Every sample needs a run on the
instrument, and there are only a handful of standards, so a classifier
trained on them would see a few dozen examples per element. That is
not enough to train a network, and not enough to cover the range of
compositions that matter.

The generator makes spectra from theory instead. The cross-section of
an element comes from the ENDF database, and the spectrum of a sample
is the transmission law applied to it.

---

## 2. What it makes

For a sample of elements with Doppler-broadened cross-sections `σ̃ᵢ(E)`
and areal densities `Nᵢ` (atoms per barn), the instrument measures

```
T(E) = R ⊗ exp(-Σᵢ Nᵢ σ̃ᵢ(E))
```

where `R` is the resolution of the instrument. The physics lives in
[`forward_model.py`](../../src/nrti_analysis/analysis/forward_model.py).

The resolution acts on the **transmission**, not on the cross-section.
Each neutron in a time bin is transmitted with the probability for its
own true energy, so what is measured is the average of the
transmission over the resolution. Smoothing the cross-section first,
`exp(-N R⊗σ)`, is only right for thin samples: at an optical depth of
ten at the peak of a narrow resonance it brings the dip's transmission close to zero,
and a fit with it gets the areal density low by a factor of two. Only
the Doppler broadening belongs on `σ`, because it comes from the motion
of the nuclei of the sample.

The synthetic spectrum is that transmission, scaled to the brightness
of the element, with a background floor and the noise of the
measurement. The noise follows the shape of the neutron flux, taken
from the empty-beam run 26225
([`open_beam_flux.npz`](../../src/nrti_analysis/analysis/open_beam_flux.npz)),
which falls by a factor of about twenty from 1 eV to 500 eV, and both
the sample and the empty-beam runs are Poisson counts.

Two details make the synthetic spectra look like the measured ones
rather than like the cross-sections:

* the **transmission law** is applied, so the resonances appear as
  **dips** in the same way as they do in the data, and
* the **brightness** of each spectrum is taken from the measured data,
  so the synthetic spectra sit at the same level as the real ones.

:::{important}
The input to a classifier must be the **transmission**, not the
cross-section. A cross-section is a peak and a measurement is a dip,
so correlating them directly gives **-0.7 to -0.98**. Through the
transmission law the correlation is **+0.98 to +0.998**.
:::

---

## 3. The recipe

| step | what it does |
| --- | --- |
| 1 | The ENDF template, Doppler-broadened for the temperature of the sample |
| 2 | The transmission law `exp(-N σ̃)` on the fine grid, with `N` drawn log-uniformly |
| 3 | The instrument resolution applied to the transmission, sampled onto the measurement grid |
| 4 | A background floor, `f + (1 - f) T`, and the brightness of the element |
| 5 | Poisson counts for the sample and the empty beam, following the flux, and their ratio |
| 6 | The classifier input is the raw transmission |

The instrument resolution is the quadrature sum of a constant relative
width, a spread of times of flight (which gives a width growing as
$\sqrt{E}$), the time-of-flight binning and the rebinning, with the
instrument's values (see `nrti_analysis.instrument`). For nGEM these are
0.20 % and 0.25 µs, measured from the widths of single dips in the
standards. The fitting code in [`fit_endf.py`](fit_endf.md) uses the same
resolution but still smooths the cross-section.

### The nuisance parameters

Each spectrum gets its own values of the parameters that are not known
for a real sample, so that the set covers the range of samples the
instrument can measure.

| parameter | range | where it comes from |
| --- | --- | --- |
| areal density `N` | 5e-6 to 1e-2 atoms per barn | the densities the measured standards need |
| counts per bin | 300 to 30000, at the median of the flux | the measured standards span 380 to 70000 |
| brightness | 0.7 to 1.4 times the measured | a nuisance parameter of the measurement |
| background | 0 by default (`--background-max`) | the floor left by the background subtraction |
| empty-beam counts | 1 times the sample counts (`--open-beam-ratio`) | the noise of the normalisation |

The ranges were set from the measured standards, not guessed. The
measured spectra have between about 380 and 70000 counts per bin
depending on the element, and the best fit densities run from 5e-6 for
the thinnest standard to 8.5e-3 for the thickest.

---

## 4. Using it

### From Python

```python
from nrti_analysis.analysis.synthesize import SyntheticGenerator

generator = SyntheticGenerator.from_dictionary("dictionary_all_elements.npz")
result = generator.generate("Ag", n_samples=100, seed=0)

result.spectra    # (100, 1246) the synthetic spectra
result.x_bins     # (1247,) the bin edges, in meV
result.densities  # (100,) the areal density of each spectrum
```

Mixtures are supported, and are exact because the transmission law is
linear in the cross-sections:

```python
result = generator.generate_mixture(["Ag", "Au"], [0.5, 0.5], n_samples=100)
```

### From the command line

```bash
pixi run python -m nrti_analysis.analysis.synthesize \
    --dictionary dictionary_all_elements.npz \
    --output-dir synthetic/ \
    --n-samples 100
```

The files are written in the same format as the existing training data,
so `fit_abundances.py` can read them directly.

---

## 5. What it is good for

### It works for a closed set

Training a classifier on synthetic data and testing it on the **real**
measured standards gives **7 out of 7 correct**, with a plain logistic
regression. The accuracy does not depend on the brightness of the
sample, so the classifier is using the shape of the spectrum and not
the level.

The synthetic data saturates at about 350 rows (50 per element). More
data does not help.

### It does NOT work for an open set

This is the important limitation. Leave-one-element-out, training on
six elements and testing on the seventh real standard, gives **0 out of
7 correct**. A closed-set classifier always assigns an unseen element
to one it has seen.

The ENDF model itself always identifies the right element, because it
compares against the library directly rather than learning a decision
boundary. So the physics-based fit in `fit_endf.py` can recognise an
element it was never trained on, and a learned classifier cannot.

:::{warning}
A network trained on synthetic data **cannot** identify an element it
was not trained on. This is fatal for the real use case, which is to
identify the composition of an **unknown** sample.
:::

---

## 6. The gaps in the ENDF data

Three of the measured standards are not described well by the ENDF
evaluation, and this is why they fail with a pure ENDF model.

| element | the problem |
| --- | --- |
| **Cu** | **zero** resolved resonances below 500 eV, but the measurement shows real dips at 69.9, 111.7 and 230.2 eV |
| **Fe** | the observed dips are at 334.6 and 341.4 eV, 5 to 7 % from the ENDF values of 230.0 and 358.9 eV |
| **Nb** | the positions match (+0.5 %), but the model depth is 0.024 against a measured 0.107 |

The tabulated MF=3/MT=1 fallback is **worse**, not better: its grid is
too coarse in the resonance region, so every element's model comes out
flat and the classification drops to 1 out of 7.

The gap is **element-specific**, not a single smooth instrument
response that could be divided out globally. The residuals of different
elements correlate with each other by less than 0.34.

### The correction mode

The generator has an optional correction mode, which makes up for the
gap. The correction is the difference between the optical depth of the
measured spectrum and the optical depth of the best fit ENDF model,
smoothed with a running median and added back onto the model.

It works, but it must be used carefully:

:::{caution}
The correction is derived from the measured spectrum of the element,
so the synthetic spectra of that element carry the shape of its own
measurement. It is a calibration tool for generating data for
mixtures and for elements that are **not** measured, and it must not
be used to score how well a classifier identifies the measured
standard it was derived from.
:::

It is off by default. Turn it on with `--correction-window 61`.

---

## 7. The comparison with the dictionary fit

| method | the reference | the accuracy on the real standards |
| --- | --- | --- |
| the dictionary fit (NNLS) | the measured spectra | 7/7 |
| a logistic regression on synthetic data | the ENDF cross-sections | 0.952 |
| a 1D CNN on synthetic data | the ENDF cross-sections | 0.952 |

The accuracies are the mean of three seeds. The accuracy varies by one
element between the seeds, so a single run is not a reliable number.

The dictionary fit is the baseline to beat, because it needs no
training and it is interpretable. The synthetic data route is worth
having because it scales to elements that have never been measured,
which the dictionary fit cannot do.

### The CNN does not beat the linear model

This is the headline result of the neural network work, and it is not
what was hoped for.

| model | the accuracy on the real standards | the range over 3 seeds |
| --- | --- | --- |
| a logistic regression | 0.952 | 0.857 to 1.000 |
| a 1D CNN | 0.952 | 0.857 to 1.000 |

The two models are **indistinguishable**. They even fail on the same
seed, and the element that fails is **Fe**, for the same reason: the
ENDF evaluation of iron does not describe the dips that the instrument
sees. The CNN is not making a different mistake from the linear model,
it is making the same one less well.

The CNN also **underfits**: it reaches only 0.90 accuracy on its own
synthetic training set, so it is not even fitting the data it was
given. The problem is the size of the training set, not the capacity
of the network. There are 350 synthetic spectra of 1246 bins each, and
the useful signal is a handful of resonance dips.

The architecture was tuned over the pooling size, the weight decay and
the number of epochs. The best configuration was a pool of 64 bins and
a weight decay of 1e-2, which gave 0.857 on the measured standards
against 0.714 for the original pool of 16.

:::{note}
The honest conclusion is that **the CNN is not the bottleneck and is
not the right tool for this problem**. The physics-based fit in
`fit_endf.py` already does the job, it is interpretable, and it can
recognise an element it was never trained on. The synthetic data
generator is still worth having, because it is reusable for the
dictionary method and it scales to elements that have never been
measured.
:::

### The features matter more than the architecture

The features are the transmission with the level of each spectrum
removed, so that the network cannot use the brightness of the sample
to identify it. The optical depth, `-log(T)`, works just as well.

What does **not** work is feeding the cross-section to the classifier.
A cross-section is a peak and a measurement is a dip, so correlating
them directly gives -0.7 to -0.98.

---

## 8. The environment

PyTorch lives in its own pixi environment, so that the default
environment stays small and the Mantid install is not disturbed:

```bash
pixi run -e ml python scripts/train_cnn.py --dictionary dictionary_all_elements.npz
```

The CPU build of PyTorch is used, because the CUDA builds of PyTorch
2.10 and later need a GPU of compute capability 7.5 or better, and the
GTX 1050 Ti in the analysis machine is a Pascal card (6.1). On a
machine with a newer GPU, replace `pytorch-cpu` with `pytorch` and the
matching CUDA runtime.
