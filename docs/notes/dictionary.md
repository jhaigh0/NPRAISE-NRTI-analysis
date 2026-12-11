# Identifying samples with a dictionary

Rather than classifying a spectrum with a neural network, the contents of a
sample can be found by fitting it against a dictionary of known spectra.
Because the mixture of two isotopes is exactly linear in their spectra, this
recovers the abundance of each known component directly.

`src/nrti_analysis/analysis/dictionary.py` builds the dictionary from the generated
data files, and `src/nrti_analysis/analysis/fit_abundances.py` fits spectra against
it.

```python
from nrti_analysis.analysis.dictionary import build_dictionary_from_files
from nrti_analysis.analysis.fit_abundances import fit_spectrum

dictionary = build_dictionary_from_files(
    ["Ag_Ag_n50_noise0.1_l2x4.npz", "Au_Au_n50_noise0.1_l2x4.npz"]
)
dictionary.save("dictionary.npz")

result = fit_spectrum(spectrum, dictionary)
print(result.dominant)            # the entry that makes up the largest fraction
print(result.fractions)           # the fraction of the region each entry covers
print(result.residual_fraction)   # how much the dictionary cannot explain
```

The dictionary entries are built from *measured* data, not from the ENDF
total cross-sections, since the measured spectrum is the differential
response convolved with the detector response and the background.

From the command line:

```bash
python -m nrti_analysis.analysis.fit_abundances \
    --dictionary dictionary.npz \
    --input Ag_Ag_n50_noise0.1_l2x4.npz \
    --detect-unknown \
    --output fits.csv
```

Pass `--detect-unknown` to look for a component the dictionary does not
describe. The residual is decomposed with NMF, and is only reported when it
is larger than `--unknown-threshold` (0.003 by default).

## Building the dictionary from raw selection files

A new element can be added to the dictionary without first generating any
training data for it. The dictionary can instead be built directly from the
raw `.nxs` selection workspaces, using the same TOF-to-energy conversion and
rebinning as the training data:

```bash
python -m nrti_analysis.analysis.build_dictionary \
    --config configs/example_dictionary.yaml \
    --output dictionary.npz
```

The configuration lists the selection workspaces to use, and which isotopes
each one contains:

```yaml
l2_values: [0.62, 0.63, 0.64, 0.65]

selections:
  - name: Ag/Ag
    selection: Ag_Ag_selection.nxs
    isotopes: [Ag-107, Ag-109]
    workspace: Ag
  - name: Ag/background
    selection: Ag_bg_selection.nxs
    isotopes: []
    workspace: Ag
```

Each selection becomes one dictionary entry. A selection with no isotopes is
treated as a background entry, so background should be listed once per
background region rather than once for the whole experiment.

The same configuration can also list generated data files, which are built
with the `files:` key and use the same format as the training data output.
The two sources can be combined in one configuration.

:::{note}
On the generated `29-10` data, a dictionary built from the raw selection
files identified **360/360** spectra correctly, and one built from the
generated data files identified **359/360**. The two routes are therefore
equivalent in practice, and the selection route is preferable when adding
a new element to the dictionary.
:::

:::{note}
`generate_training_data_poc.py` is the original proof of concept, kept for
reference. It requires workspaces to already be loaded in Mantid.
:::

## Plotting the dictionary entries

The reference spectra held in a dictionary can be plotted to inspect their
shape, and in particular the Bragg peaks and absorption dips that tell one
element from another:

```bash
python scripts/plot_dictionary.py dictionary.npz --view grid --output dictionary.png
```

Four views are available:

| View | What it shows |
| --- | --- |
| `overlay` | Every entry on one pair of axes, for direct comparison |
| `grid` | One panel per entry, each on its own scale |
| `peaks` | One panel per entry, with a smooth baseline removed |
| `difference` | Every entry minus a reference entry |

The entries are measured on very different count scales, so plotting them
raw hides the smaller ones. The `--normalise` option rescales them so
they can be compared:

| Normalisation | Effect |
| --- | --- |
| `none` | The raw counts are plotted |
| `sum` | Each entry is divided by its total counts |
| `baseline` | Each entry is divided by its smoothed profile, which keeps the absorption dips and Bragg peaks at their true relative depth |

Other options are `--entries` to plot only some of the entries,
`--x-min` and `--x-max` to restrict the energy range, and
`--exclude-background` to leave out the entries that hold no isotope.

For example, to compare the element entries on a common scale:

```bash
python scripts/plot_dictionary.py dictionary.npz \
    --view overlay --normalise baseline --exclude-background \
    --output elements.png
```
