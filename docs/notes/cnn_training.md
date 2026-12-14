# Training a 1D CNN on the synthetic data

`scripts/train_cnn.py` trains a small 1D CNN on the synthetic spectra and tests it
on the **measured** standards. PyTorch lives in its own pixi environment, so
that the default environment stays small and the Mantid install is not
disturbed by it:

```bash
pixi run -e ml python scripts/train_cnn.py --dictionary dictionary_all_elements.npz
```

The trained network can be saved with `--model`, and used again without
retraining it:

```bash
pixi run -e ml python scripts/train_cnn.py \
    --dictionary dictionary_all_elements.npz --model cnn.safetensors
```

```python
from nrti_analysis.analysis.cnn import load_model, predict

model, classes = load_model("cnn.safetensors")
predictions, probabilities = predict(model, spectra, classes)
```

The network is saved in the [safetensors](https://huggingface.co/docs/safetensors)
format: the weights, with the classes, the settings needed to rebuild the
network, the training metadata and (for a multi-label network) its
per-class thresholds in the file's header. Unlike a pickled PyTorch
checkpoint, loading it cannot run code. The thresholds saved with a
network are used when no `--threshold` / `cnn_threshold` is given.

Networks saved earlier as `.pt` checkpoints still load (their plain data
only), and can be converted, with their thresholds:

```bash
pixi run -e ml python scripts/convert_model.py cnn.pt cnn.safetensors --thresholds thresholds.npy
```

Elements with no measured standard can be added to the training set with
`--unmeasured`. Their spectra come from the ENDF cross-sections alone,
with the median brightness of the measured elements (the level is divided
out before the network sees a spectrum, so only the noise depends on it):

```bash
pixi run -e ml python scripts/train_cnn.py \
    --dictionary dictionary_all_elements.npz --unmeasured Gd Ta --model cnn.safetensors
```

They cannot be scored, because there is nothing measured to test them on,
and adding them made the network less sure of the weak absorbers: its
accuracy on the seven standards fell from 0.857 to 0.714 (Cu, Fe, Nb and
Zn are confused with each other), while the linear baseline stayed at
0.952.

## A yes/no per element (multi-label)

With `--max-elements 2` (or `--multilabel`) the network has one sigmoid
output per element, trained with binary cross-entropy, so the output
layer stays the same size however many combinations are trained on. Every
combination of up to that many elements gets `--n-samples` spectra. A
spectrum is called every element above `--threshold` (0.5), e.g.
`Gd+Ta`, or `none`:

```bash
pixi run -e ml python scripts/train_cnn.py --dictionary dictionary_all_elements.npz \
    --unmeasured Gd Ta --max-elements 2 --model cnn_multi.safetensors
```

Two things make the multi-label training set work:

- **Each element has its own density range.** One range in atoms per barn
  for every element cannot work: Au is visible from 5e-7 and its strongest
  resonance saturates (T near 0) well before 1e-2, while Fe only shows from about 0.16. Each element draws its
  density log-uniformly over the range in which it can be seen
  (`SyntheticGenerator.visible_density_range`), from the density where its
  shape is 5σ from flat with the most counts, up to 1e4 times that, a
  median transmission of 5 % or `--max-density` (0.3 atoms per barn,
  about 3.5 cm of Fe), whichever comes first.
- **An element is labelled only when it is detectable.** Its own part of
  the spectrum must be `--detect-sigma` (5) from flat at that spectrum's
  counts, with the noise set by the whole sample
  (`SyntheticGenerator.significance`). The level is removed first, as the
  network removes it, so flat absorption counts for nothing. The outputs
  therefore mean "detectably present". About 9 % of the training spectra
  show nothing and are labelled `none`.

**The "Fe" standard is a test of Mn.** ENDF Fe has no resonances between
1 and 500 eV: its cross-section is a smooth 0.7 to 0.9 barns, and its
first large resonance is at 1.15 keV. The only dip in `Fe/Fe_7f` is at
about 341 eV. That is the single large Mn resonance in this window. A fit
of ENDF Fe+Mn puts it at about 1.5e-5 atoms per barn of Mn, roughly
0.01 to 0.02 % of the atoms, which is typical of commercial iron. The
standard also has a slow wave of about ±0.5 % and a rise above 100 eV
that neither model explains. It is therefore listed in `TEST_ONLY` as a
test of Mn, Mn is trained from ENDF alone, and the spectrum is kept out
of the synthesis (`from_dictionary(exclude=...)`), so it gives no
brightness, no correction and no template. Fe is no longer a class.

**The count range.** The measured standards have up to about 70000
counts per bin. The sections of a segmentation are sums over hundreds of
pixels, so they have more still. The default count range stops at 30000.
The top of the range also sets the faintest density an element is
trained at, and the Mn in the standard is only 9.6σ even at 30000
counts. `--count-range 300 300000` covers both.

A standard scores only if its element is the only one called. Mean of
three seeds:

| training set | CNN | one-vs-rest linear model |
| --- | --- | --- |
| one density range, every element labelled (Fe standard as Fe) | 0.429 | 0.571 |
| visible ranges, detectable labels (Fe standard as Fe) | 0.571 | 0.810 |
| as above, the Fe standard as Mn, test only | 0.524 | 0.762 |
| as above, `--count-range 300 300000` | 0.714 | 0.714 |

With the wider count range:

- **CNN:** gets Ag, Au, In and Zn on every seed, and Cu or Nb on each.
- **Mn standard:** the CNN gives it at most Mn 0.37 (on one seed it calls
  it Gd), and the linear model calls it Mn on one seed of three. The
  standard's slow wave is larger than its Mn dip (6.6 % peak to peak
  against 5.2 %), and nothing like it is in the training set.

On the sections (the last network):

- **In-Au and gold:** the Au and In sections are right.
- **Gold corner:** called `Au+In`, which matches the segmentation finding
  it is a mix of the Au and In sections.
- **Holder strip:** called **Mn (0.82)**. Its dip near 340 eV is the Mn
  resonance, so the holder is probably iron or steel.
- **Gd-Ta:** every section is Ta. Gd reaches 0.36 in the Gd section,
  below the threshold and far below 0.5 on a retrain (0.10 to 0.43
  across runs). Au sits at about 0.4 in every Gd-Ta section, which is a
  false positive.
- **Elements that are absent:** their outputs are mostly below 0.2.
  Before the visible ranges and detectable labels they were about 0.22,
  the share of the training set that held them.

**Optical depth as the input (`--features depth`).** The network can read
−ln(T/median) instead of T/median. Optical depths add, so a mixture is
the sum of its parts. The choice is saved with the network, and `predict`
uses it. On the same settings (`--max-elements 2 --count-range 300
300000`, three seeds) it is worse:

| features | CNN | linear | Gd layer (below) | Au in the Gd-Ta sections |
| --- | --- | --- | --- | --- |
| `ratio` (default) | 0.714 | 0.714 | Gd 0.62 | 0.35 to 0.43 |
| `depth` | 0.619 | 0.476 | `none` (Gd 0.43) | 0.47 to 0.52 |

The log stretches the saturated dips (T near 0) and the low-count bins,
which are the noisiest parts of a spectrum. The linear model suffers most:
it calls In as In plus up to four other elements. The false Au in the
Ta sections also grows. Ta's large resonance near 4.3 eV is close to
Au's at 4.9 eV, and the depth input gives the bottoms of those dips more
weight (a guess, not checked).

## Classifying the sections of a segmentation

`nrti-classify --cnn-model` passes each section found by the segmentation
to a trained network, and skips the sections flagged `open_beam`:

```bash
pixi run -e ml nrti-classify \
    --segmentation regions.npz --cnn-model cnn.safetensors --output classes.json
```

On the example runs, with Gd and Ta in the training set, the Au and In
sections of the In-Au and gold runs are identified correctly (0.94 to
1.00), and every section of the Gd-Ta foils is Ta (0.90 to 0.97). The Gd
section also has the Gd resonances at about 2.7 eV, but on top of the Ta,
and the network gives one label only, so it says Ta. The holder strip of
the gold run, whose only dip is near 340 eV (perhaps the 337 eV resonance
of Mn), is given to Fe with a low probability (0.38). (That was the
single-label network; see above for the multi-label one.)

**Layers.** Transmissions of layers multiply. So when a section is
another section with something on top, dividing the two cancels what
they share and leaves the layer. `nrti-classify` fits

    ln T_section = c + k ln T_base + ln T_layer

against every other section that is not open beam, with bins more than
3σ off cut and the fit repeated, so the layer's own dips do not pull
`k`. It keeps the base that explains most of the section's shape. It
then classifies the layer on its own when the base explains at least
75 % of the shape and the layer still has a dip of at least
`--layer-sigma` (5); turn this off with `--no-layers`. With the
multi-label network (`ratio` features):

- **Gd-Ta:** the Gd section over the Ta section under it (k 1.03,
  explains 90 %, dip 13σ) is **Gd 0.62**. On the whole spectrum Gd was
  only 0.36, because the Ta resonances dominate.
- **In-Au:** the In core over the In rim (k 1.04) is In. This is flagged
  as the base's own element, so most likely a thickness difference.
  Scaling ln T by `k` is exact only before the resolution broadens the
  dips, so a thicker piece of a strong absorber leaves a residue shaped
  like its own resonances.
- **Gd-Ta, the two Ta sections (k 0.84):** a dip at 21σ, called `none`
  (Ta 0.46, Au 0.39). This is the same kind of residue.
- **Gold:** no layers. The corner section is at most 63 % explained by
  any one section, as expected of edge pixels shared between sections
  rather than stacked layers.

**Averaging several networks (`--ensemble N`).** Retraining the same
network changed the Gd probability from 0.10 to 0.62, so `--ensemble N`
trains N networks, each on its own synthetic data and with its own
starting weights, saves them in one checkpoint, and averages their
probabilities. `nrti-classify` prints the spread between the
members after each probability (`Gd 0.67±0.15`); a large spread means
the networks disagree, so the call is less certain. Three ensembles of 5
networks (seeds 0, 1 and 2, the same settings as above):

| | single networks | 5-network ensembles |
| --- | --- | --- |
| accuracy on the standards | 0.571 to 0.857 | 0.571, 0.714, 0.571 |
| Cu standard, P(Cu) | 0.39 (one network) | 0.47, 0.52, 0.47 |
| Nb standard, P(Nb) | 0.56 | 0.40, 0.40, 0.39 |
| Fe standard, P(Mn) | 0.10 to 0.37 | 0.28, 0.24, 0.22 |
| Gd layer over Ta, P(Gd) | 0.43 to 0.62 | 0.76, 0.67, 0.80 |
| Gd-Ta section, P(Gd) | 0.10 to 0.43 | 0.61, 0.44, 0.67 |
| Au in the Ta sections | 0.35 to 0.43 | 0.11 to 0.20 |
| Ag in the In-Au Au section | below 0.2 | 0.38, 0.59, 0.53 |

The ensembles agree with each other to within about 0.05 on every
standard. The accuracy still differs because Cu sits at 0.47 to 0.52,
on the threshold. What is left is therefore a bias, not noise: the
weak absorbers (Cu, Nb, the Mn in the Fe standard) are less certain on
real data than on synthetic data, and Ag is half-called on the large Au
section (Ag's 5.2 eV resonance is next to Au's 4.9 eV one).

**A threshold per element (`calibrate_thresholds`).** `predict` and
`classify_sections` take one threshold per class as well as one for all.
`calibrate_thresholds` sets each element's threshold so that it is
called in 2 % of the held-out synthetic spectra where it is not
detectably present (9000 spectra, 200 per combination, a seed no network
was trained on). On the three ensembles:

- **The networks are underconfident on synthetic data.** No absent
  element ever reaches 0.5, and the thresholds come out at 0.10 to 0.32.
  With them, the synthetic exact-set accuracy rises from 0.58 to 0.72,
  and Cu's true-positive rate from about 0.35 to 0.76.
- **On the real standards the accuracy does not change (0.571).** Cu, Nb
  and the Mn of the Fe standard are now found, but absent elements are
  called too: Au+Ta for the Au standard, Ag+Au for Ag, Gd in the In
  sections, and Gd and Ta with the Mn.
- So the outputs of absent elements are higher on real spectra (0.15 to
  0.4) than on synthetic ones. That difference measures the
  simulated-to-real gap directly. The thresholds are not tuned on the
  standards instead, because the standards are the test set. The
  default stays 0.5.

**The energy scale of each run.** Every example run was converted to
energy with the same geometry (source at z = 22.8 m, detector at
z = 0.63 m). The measured dips, compared with the ENDF resonances, are
shifted up by:

| run | resonances checked | shift |
| --- | --- | --- |
| gold | Au 4.906, 60.29 eV | 0 to +0.8 % |
| In-Au | In 1.457, 3.85, 9.07 eV | +1.8 to +2.5 % |
| HgS | Hg 23.06, 33.50, 175.1 eV | +2.4 to +3.3 % |
| Gd-Ta | Ta 4.28, 10.36, 13.95 eV | +3.1 to +3.7 % |

So the flight path (or the time offset) differs between experiments. A
shift of 2 % moves Au's 4.906 eV dip most of the way to Ag's 5.19 eV
dip. Resampling each run's sections onto the corrected axis (dividing
the energies by 1.020, 1.034 and 1.025) and classifying them again with
the three ensembles:

- **In-Au, the Au section:** the false Ag falls from 0.38 to 0.14, and
  every ensemble says Au alone.
- **Gd-Ta:** the false Au in the Ta sections falls from 0.20 to 0.13.
  On the Gd section Gd rises from 0.61 to 0.74, and all three ensembles
  call Gd+Ta.

The energy calibration of a run therefore matters as much as the
network does.

**Finding the flight path (`src/nrti_analysis/analysis/energy_calibration.py`).**
The paper sets L per campaign from the Gd and Ta resonances (23.44 m
there). The nGEM position log in the standards folder has 23.01 to
23.45 m for cycles 23_02 to 26_01. When L is not known for a run, it
can be found from the run's own dips:

```bash
pixi run python -m nrti_analysis.analysis.energy_calibration --segmentation regions.npz
pixi run -e ml nrti-classify --calibrate --segmentation regions.npz --cnn-model cnn.safetensors
pixi run -e ml nrti-classify --flight-path 23.17 --segmentation regions.npz --cnn-model cnn.safetensors
```

Each section's spectrum is slid along the energy axis. At every trial
scale it is fitted in ln T by `c + b ln E + k ln T_ENDF` for every
candidate element at four thicknesses, and the profiles of the sections
are summed, since they share one axis. The search covers flight paths
of 22.8 to 23.7 m (`--flight-path-range`).

The candidates are **every** element that could be seen in the run's
energy range (see [candidate elements](../methods/calibration.md#candidate-elements)), not only the network's
classes. With only the classes, the Hg run lined Hg's dips up with
another element's at 24.05 m, and the Gd-Ta run did the same at
24.17 m.

| run | scale | flight path | best candidate in each section | nGEM log |
| --- | --- | --- | --- | --- |
| gold | 1.0030 ± 0.0025 | 23.40 m | Au, In, Mn, Au | 23.42 to 23.45 m (cycles 23 to 24) |
| In-Au | 1.0217 ± 0.0023 | 23.18 m | Au, In, In | 23.17 / 23.19 m (25_03 / 26_01) |
| Gd-Ta | 1.0378 ± 0.0001 | 23.00 m | Ta, Ta, Ta | 23.01 m (25_01) |
| HgS | 1.0273 | 23.12 m | Hg, Hg | |

The error is the scatter between the sections. Within one run, lower
dips come out slightly lower (In 1.018 against Au 1.022 in the In-Au
run, Au 1.003 against Mn 1.008 in the gold run). That would fit a time
offset of about a microsecond on top of the flight path; it is not
fitted. With `--calibrate`, every section of the three known runs is
classified correctly by all three ensembles, and the Gd layer is 0.79
to 0.91.

**Measurement effects in training (`--augment`).**
`SynthesisConfig` has three options, all off by default:

- `energy_shift`: the energy scale is off by up to this fraction;
- `width_range`: the resolution width is multiplied by a factor in this
  range;
- `wave_amplitude`: a slow wave in the baseline.

`scripts/train_cnn.py --augment` switches them on with the values in
`AUGMENTATION`: a shift of up to 0.5 %, a width of 0.8 to 1.25 times
the measured one, a background of up to 5 % and a wave of up to 1 %.
Each spectrum draws its own values.

Three augmented ensembles (5 networks each, with Hg added from ENDF via
`--unmeasured Gd Ta Hg`) give these results:

| | at 0.5 | at the per-element thresholds |
| --- | --- | --- |
| the standards, CNN | 0.571 in all 3 (Cu, Nb, Mn missed) | 0.714 to 0.857 (an extra Au on Ag) |
| the standards, linear | 0.857 to 1.000 | |
| the HgS powder (`--calibrate`) | Hg in all 3 | Hg, plus Cu, In or Ag |
| the Gd section of Gd-Ta | Gd+Ta in 2 of 3 | Gd+Ta in all 3 |
| the gold holder | Mn in all 3 | Mn+Hg |

Without augmentation the thresholds did not help on the standards
(0.571), so augmentation narrows the gap between simulated and measured
spectra. The gap is not closed: absent elements in measured spectra
still score above the thresholds, which were set from simulated spectra.
On the measured runs, 0.5 gives cleaner results, while the thresholds
find more of the weak absorbers.

The checkpoint holds the weights, the class names, the pooling size and the
feature normalisation, so the network can be rebuilt exactly. The
standardisation is part of the network itself, so it cannot get out of step
with the weights.

The result is that the CNN does **not** beat a plain logistic regression on
the same synthetic data. The accuracies are the mean of three seeds:

| model | the accuracy on the measured standards | the range over 3 seeds |
| --- | --- | --- |
| a logistic regression | 0.952 | 0.857 to 1.000 |
| a 1D CNN | 0.952 | 0.857 to 1.000 |

The two models are indistinguishable, and they fail on the same element,
iron, because the ENDF evaluation of iron does not describe the dips the
instrument sees. The CNN also underfits its own training set, so the limit
is the size of the training set rather than the capacity of the network.

:::{warning}
A classifier trained on synthetic data is a **closed-set** classifier. It
identifies the elements it was trained on and nothing else: leave-one-
element-out gives 0 out of 7 correct, because an unseen element is always
assigned to one of the seen ones. The physics-based fit in `fit_endf.py`
does not have this limitation, because it compares against the ENDF
library directly rather than learning a decision boundary.
:::
