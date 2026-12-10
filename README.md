# NPRAISE-NRTI-analysis

## Layout

The installable package is `nrti_analysis` (conda/pip name `nrti-analysis`), under `src/`:

| Path | What it holds |
|---|---|
| `src/nrti_analysis/loading/` | Loading and normalising the sample and empty runs |
| `src/nrti_analysis/analysis/` | Segmentation, the dictionary and ENDF fits, synthesis, the CNN model, classification |
| `src/nrti_analysis/endf_data/` | Reading and reconstructing ENDF cross-sections |
| `scripts/` | Research and training tools that are not part of the package (`train_cnn.py`, `generate_training_data.py`, ...) |

The pixi environments install the package in editable mode, so the
`nrti-segment` and `nrti-classify` commands and
`pixi run python -m nrti_analysis.analysis.<module> ...` work from any
directory, and `scripts/` can be run directly
(`pixi run python scripts/train_cnn.py ...`). The tests run with
`pixi run python -m unittest discover -s tests`.

### Building the conda package

The `[package]` section of `pixi.toml` builds `nrti-analysis` as one
noarch conda package (about 1 MB) that runs on every platform:

```bash
pixi publish --path . --target-dir dist          # just the .conda file
pixi publish --path . --to path/to/local-channel # an indexed channel to install from
```

It depends on `mantid` (not `mantidworkbench`) and the scientific
libraries, so install it with the `conda-forge` and `mantid` channels.
The CNN also needs `pytorch-cpu` (or `pytorch`) and `safetensors`, which
conda cannot declare as optional, so install them alongside it to use
`cnn_model=`. The ENDF database is downloaded on first use (see
"Locating the database"). Change the version in both `pixi.toml` and
`src/nrti_analysis/__init__.py`.

## Running the analysis

The analysis of an imaging run has three steps: segment the image into
sections with distinct spectra, optionally find the run's true flight path,
and identify the elements of each section with the CNN and/or the ENDF
element search. Each step is described in detail further down.

### From a script (or Mantid Workbench)

There are two ways of identifying the elements of a section, which do the
same job independently and can be used on their own or together:

- **the CNN** (`cnn_model=`): a network trained by `scripts/train_cnn.py`.
  It only knows the elements it was trained on.
- **the fit** (`fit=True`): a greedy fit of the ENDF cross-section
  templates of every element that could be seen in the run's energy
  range. It adds the element that improves the fit most, until none
  improves it significantly.

The candidate elements of the calibration and the fit follow the run's
energy range. An element is a candidate when a sample of it up to 0.3
atoms per barn thick would give the spectrum a shape clearly (5σ) not
flat, which counts the wings of strong resonances outside the range as
well as dips inside it (Ti, Cr, Ni and Fe are seen between 1 and 500 eV
that way). The test is looked up in a table shipped with the package
(`analysis/visible_cross_sections.npz`) of every element's broadened
ENDF cross-section from 0.1 eV to 20 keV, so it takes about a second.
Noble gases and elements without a stable isotope (except Th and U)
are left out. `scripts/build_visibility_table.py` rebuilds the table.
`candidates=` (or `--candidates`) gives a list of your own.

`NRTIAnalysis` takes every setting as a keyword and runs the steps in
memory:

```python
from nrti_analysis import NRTIAnalysis

result = NRTIAnalysis(
    sample="sample.nxs",     # a file, a workspace, or a workspace's name
    empty="empty.nxs",
    calibrate=True,          # find the true flight path first
    fit=True,                # identify the elements by the fit
    cnn_model="cnn.safetensors",      # and/or by the CNN (needs the `ml` environment)
    pool=3,                  # any segmentation setting, e.g. merge_sigma=5.0
).run()

print(result.summary())      # the sections and what was found in each
figure = result.plot()       # the regions, section map, spectra and share maps
result.save("regions.npz")   # readable by nrti-classify and the other tools
result.save_json("result.json")
```

- A run already divided by its empty run is given as `normalised=` instead
  of `sample=` and `empty=`.
- Only the segmentation always runs. Calibration and the fit use the ENDF
  database alone, which is downloaded the first time it is needed (see
  [Locating the database](#locating-the-database)). Their templates are
  made on the run's own energy bins, so any binning works: the
  cross-sections are worked out once on a fixed fine grid (a few minutes,
  the first time ever) and only the instrument resolution is applied for
  each binning (under a minute).
- `cnn_model` is a `.safetensors` file from `scripts/train_cnn.py`, or
  `"default"` for the network shipped with the package (none is shipped
  yet; see `src/nrti_analysis/models/`).
- The settings of each method start with its name: `cnn_threshold`,
  `cnn_top`, ... and `fit_sigma`, `fit_max_elements`, ...
- `result.sections` holds a record per section, with the CNN's answer
  under `"cnn"` and the fit's under `"fit"`. `result.section_map` labels
  each pixel with its section, `result.spectrum(i)` gives a section's
  transmission and uncertainty on `result.energies` (eV), and
  `result.segmentation` holds everything the segmentation found.
- `help(NRTIAnalysis)` lists every setting.

The steps can also be run one at a time. Each one returns a new result and
leaves the one it was given as it was, so you can segment once and then try
each method with different settings:

```python
analysis = NRTIAnalysis(sample="sample.nxs", empty="empty.nxs", cnn_model="cnn.safetensors")

sections = analysis.segment()                     # segment once
sections = analysis.calibrate_energy(sections)    # optional
by_cnn = analysis.classify_cnn(sections)
by_fit = analysis.classify_fit(sections)

# the fit again with another setting, without segmenting again
strict = analysis.with_settings(fit_sigma=10.0).classify_fit(sections)
```

A step uses the settings of the `NRTIAnalysis` it is called on;
`with_settings` makes a copy that reuses the loaded network and ENDF
templates, so only the step itself is re-run. To have both answers in one
result, run one method on the other's result
(`analysis.classify_fit(by_cnn)`): each keeps the other's answers.
`calibrate_energy` changes the energy axis, so it clears both: run it
first.

### From the command line

```bash
pixi run nrti-segment --sample sample.nxs --empty empty.nxs --output regions.npz --plot regions.png
pixi run -e ml nrti-classify --segmentation regions.npz --calibrate --cnn-model cnn.safetensors --fit
```

`nrti-classify` runs the CNN with `--cnn-model`, the fit with `--fit`, or
both.

## Accessing data on IDAaaS

To run the loading code on IDAaaS,

1. Enter `smb://isis.cclrc.ac.uk/shares/` into the file browser search bar to mount the shares dir
2. Create a symlink (mantid does not cope with the path) to `~/nGEM-data/DATA` with the command `ln -s ~/.gvfs/'smb-share:server=isis.cclrc.ac.uk,share=shares'/nGEM-Imaging/DATA ~/nGEM-data/DATA`

You will have to repeat step 1 with each new IDAaaS instance.

## Generating training data

`scripts/generate_training_data.py` builds training data for the 1D CNN from a YAML
file listing the workspaces to process. For every workspace it loads the full
detector workspace and its *selection workspace* (a cropped region holding a
single isotope or a mix of isotopes), converts the spectra from TOF to energy,
samples summed spectra from the selection region, and saves them to `.npz`
files.

### Configuration file

Paths are resolved relative to the configuration file, so the config can live
alongside the data it describes. See
[`configs/example_training_data.yaml`](configs/example_training_data.yaml).

Each workspace has a `workspace` file and a list of `selections`. A selection
is a cropped region of the detector, given by a selection workspace file that
holds a subset of the detector IDs of the full workspace. Each selection lists
the `isotopes` present in it; an empty list means the region contains
background only.

```yaml
defaults:
  l2: 0.6          # sample-detector distance used for the TOF -> energy conversion
  l2_values: [0.62, 0.63, 0.64, 0.65] # optional: spread the samples over several distances
  noise_level: 0.1 # fraction of each sample drawn from outside the selection region
  n_sets: 10       # number of summed spectra per configuration
  n_samples: [10, 20, 50, 100]


workspaces:
  - name: Sn_letters_Bronze_sheet
    workspace: data/Sn_letters_Bronze_sheet_normMonitor.nxs
    selections:
      - name: tin
        selection: data/sel_tin.nxs
        isotopes: [Sn-118, Sn-120]
        label: 0
      - name: background
        selection: data/sel_background.nxs
        isotopes: []   # background only, no isotope present
        label: 1
```

A workspace with only one region can use the shorter `selection:` form
instead of `selections:`, with the `isotopes` given at the workspace level.

A selection inherits the workspace `label` unless it defines its own. Use
`label: null` to explicitly clear it.

> [!NOTE]
> The sample-detector distance is a **global** setting, given in `defaults`
> or with `--l2` / `--l2-values`. A workspace may not override it, because a
> mixed region can take parts from several workspaces and they all have to
> share the same energy axis.

### Mixed regions

A region may be a mixture of other regions, given by a `mix` list instead of
a `selection` file. Each part either names a selection file directly, or
refers to another region by its `name`:

```yaml
    selections:
      - name: gold
        selection: data/sel_gold.nxs
        isotopes: [Au-197]
      - name: silver
        selection: data/sel_silver.nxs
        isotopes: [Ag-107, Ag-109]
      - name: alloy
        mix:
          - region: gold
            fraction: 0.7
          - region: silver
            fraction: 0.3
```

The fractions give the share of the region covered by each part. The mixture
is sampled as a single detector region, so each spectrum of a summed sample
lands in a part with the probability given by that part's fraction. This
keeps the total counts of a summed sample at the same scale as an unmixed
region, and makes parts of very different sizes comparable.

The isotopes of a mixed region are derived from its parts, unless they are
given explicitly.

### Mixtures across workspaces

A part may come from a **different workspace**, by naming it with the
`workspace` key. This allows a mixture to be made from samples that were
measured separately, which is what is needed to build training data for
mixtures of isotopes that were never mounted together:

```yaml
workspaces:
  - name: gold_run
    workspace: data/gold.nxs
    selections:
      - name: gold
        selection: data/sel_gold.nxs
        isotopes: [Au-197]
      - name: alloy
        mix:
          - region: gold
            fraction: 0.5
          - workspace: silver_run
            region: silver
            fraction: 0.5

  - name: silver_run
    workspace: data/silver.nxs
    selections:
      - name: silver
        selection: data/sel_silver.nxs
        isotopes: [Ag-107, Ag-109]
```

Each part is read from its own workspace, and the parts must all share the
same energy binning, which they do because every workspace is converted onto
the same fixed grid. The noise of a part is drawn from the detectors of that
part's own workspace that lie outside the region.

> [!NOTE]
> The sample-detector distance is a global setting, so every workspace is
> converted at the same L2 values and the parts of a mixture always share the
> same energy axis.

### Usage

```bash
python scripts/generate_training_data.py \
    --config configs/example_training_data.yaml \
    --n-sets 10 \
    --n-samples 10 20 50 100 \
    --noise 0.1 \
    --l2-values 0.62 0.63 0.64 0.65 \
    --output-dir training_data
```

Command line arguments take precedence over the configuration file, which in
turn takes precedence over the built in defaults. Add `--seed` for
reproducible data and `--overwrite` to regenerate files that already exist.

### Output

One file is written per selection and per `n_samples` value, named
`<workspace>_<selection>_n<n_samples>_noise<noise>_l2<l2>.npz`. When several
L2 values are used the name ends in `_l2x<n>` instead:

| Key | Description |
| --- | --- |
| `spectra_samples` | Array of shape `(n_sets, n_bins)` of summed spectra |
| `x_bins` | Energy bin edges |
| `name` | Workspace name from the config |
| `selection_name` | Name of the selection region |
| `isotopes` | Isotopes contained in the selection region |
| `is_background_only` | `True` when the region contains no isotope |
| `is_mixed` | `True` when the region mixes several other regions |
| `mix_fractions`, `mix_names`, `mix_workspaces` | The parts of a mixed region |
| `label` | Label for the region (numeric labels keep their type) |
| `label_is_null` | `True` when no label was given |
| `n_samples`, `n_sets`, `noise_level` | Settings used for the file |
| `l2_values` | The sample-detector distances used |
| `spectra_l2` | The distance each sample was taken at |

## Finding the regions of an image

Before a sample can be identified, the image has to be split into the
areas whose spectra differ: the dark area outside the beam, open beam, and
each material of the sample. `src/nrti_analysis/analysis/segmentation.py` does this
from a sample run and its empty run, both as raw counts per pixel:

```bash
pixi run python -m nrti_analysis.analysis.segmentation \
    --sample Gd_Ta_foils_6_25041_energy.nxs \
    --empty Gd_Ta_foils_6_empty_run_25040_energy.nxs \
    --output gd_ta_regions.npz --plot gd_ta_regions.png
```

The runs may also be arrays in an `.npz` file (`--sample-key`,
`--empty-key`). The transmissions are divided by the exposure of the
sample run relative to the empty run, which is the ratio of their
`good_frames` logs; give `--exposure` when the runs come from `.npz` files
or the frames are not logged. The In-Au holes sample run, for example, has
half the frames of its empty run. The steps are:

1. The beam is found from the empty run alone; pixels outside it are dark.
   Its dim edge (less than a fifth of the typical flux,
   `--penumbra-fraction`), where background is a large share of the
   counts, is set aside as a boundary. Do not raise this much: in the
   In-Au holes data the only open beam lies between a fifth and a half of
   the typical flux.
2. Every pixel is compared with the average transmission, using the
   binomial noise of its sample counts out of its total counts, so pure
   noise has unit variance whatever the flux.
3. Blocks of 3x3 pixels are decomposed with an SVD, and the spectral
   directions with an eigenvalue above the largest that noise can give
   (the Marchenko-Pastur edge) are kept. Their number comes from the data.
4. Each pixel is projected onto those directions, the score maps are
   smoothed, and the scores are clustered with a Gaussian mixture.
5. Regions whose summed spectra are statistically the same, or are the
   same material at another thickness (`T_a = T_b ** k`), are merged.
   The thickness test also allows one region a little more background
   (`(T_b ** k + beta * T_open) / (1 + beta)`, with `beta` up to
   `--max-background`, 0.15). The rim of a foil picks up a long-range blur
   of the nearby open beam, which fills in the black resonances where the
   flux is low; without this a foil splits into a core and a rim. The same
   model describes a foil with fine holes, so the two allowances together
   are also the limit below which a mix counts as the same section: on
   synthetic data a mix of material A with 10 % of material B is already a
   section of its own, but A with open beam needs about 30 % (10 % with
   either allowance turned off).
   Regions whose spectra are a mix of two others *and* that are thin
   strips between those two, such as the blurred edge of a foil, are
   labelled boundaries and left out. The spatial test matters: a thin
   layer of a weak absorber also looks like a mix spectrally.
6. Each region is eroded by a pixel, and the counts of each run are summed
   and divided. A region with no resonance dips (no bin more than 5
   standard deviations below a running median of its spectrum) is flagged
   `open_beam`: open beam, or an even absorber such as a holder. Bumps are
   ignored, because open beam next to a foil picks up the neutrons the foil
   scatters at its resonances. These regions have nothing to identify, and
   `nrti-classify` skips them.
7. Every pixel is mapped to the sections at full resolution (see below).

### Maps that are already normalised

Some data are kept only as normalised maps: the sample divided by the
empty run, one transmission and its uncertainty per pixel and bin, such as
the files in `Normalised nGEM data/2Dmaps`. `--normalised` segments these
instead of `--sample` and `--empty`:

```bash
pixi run python -m nrti_analysis.analysis.segmentation \
    --normalised "SnPbSb/SnPbSb_3f_1f_normMonitor.nxs" \
    --output snpbsb_regions.npz --plot snpbsb_regions.png
```

A map in time of flight is converted to energy with the same conversion as
the selections (`--l2`, 0.63 m by default). The steps above need counts,
so the counts are put back from the uncertainties (`pseudo_counts`): for a
ratio of two Poisson counts, `sigma**2 = T (1 + T) / O`, which gives the
empty counts `O` and then `S = T O`. That fails where `T` is near zero (a
black resonance) or the error is zero (outside the beam), so `O` is fitted
as a pixel level times a flux spectrum, by medians over the bins where `T`
is above 0.2. The transmissions are kept exactly; only the noise model is
rebuilt, and on the 2Dmaps files a pixel's chi-squared per degree of
freedom against its section comes out at 1.0 to 1.2, as it should.

Around the beam of these maps there is a dim halo, with about 1/50 of the
beam's flux and a transmission of 0.05 to 0.4 that changes smoothly with
energy, which comes from the fall-off of the flux, not from a material.
Pixels with less than 5 % of the bright beam's flux are put outside the
beam. Results on the 2Dmaps files:

| map | sections found |
| --- | --- |
| Sn letters on a bronze sheet | the letters "NS" and the top band (one section), the sheet (open beam) |
| SnPbSb, 3 foils and 1 foil | the main area, the left and top strips, and a small patch of Au (109 pixels, CNN Au 0.78) |
| SrTiO powder | the powder (open beam), the vertical strip (a dip near 3.5 eV) |
| Cu and bronze | the main area and the top band, both flagged open beam (the Cu dips are weak) |

In every map a thin strip along the edge of the beam square is also a
section of its own, with a smooth, low spectrum: the edge of the aperture,
not a material. Its flux is about a fifth of the beam's, too close to that
of real strips near the edge (about 0.4) to cut it by flux.

### Sections, not pure materials

A section is any area whose summed spectrum is distinct, whatever it is
made of: a foil, a foil with fine holes in it, or an alloy whose parts also
appear on their own. A region whose spectrum happens to be a mix of other
regions is kept, and only reported (`mixture_of_region`, and a line such
as `region 1 looks like 0.91 x region 0 + 0.09 x region 2`). Whether a
mix is distinct is decided by the statistics of the merge test, so a small
share of a second component is merged and a larger one is not, at a share
that falls as the counts grow.

### Section maps at full resolution

The regions are found from smoothed scores, so they are a few pixels
narrower than the sections, and features of a few pixels, such as the
holes in the In-Au foils, are lost in the boundaries. The detector itself
blurs much less: across the edge of a foil the material changes within
about 0.8 pixels (one standard deviation).

So once the regions are known, every pixel is compared with each
section's summed spectrum and with a mix `f T_j + (1 - f) T_k` of each
pair (a pixel on an edge sees both). A mix is chosen only if it fits
better by more than `--mix-penalty` (9) in chi-squared; otherwise the
single section wins. That preference is what keeps a section that is
itself a mix whole: its pixels fit it and the pair equally well. The price
is that a blurred edge between those two others can pick up a line of that
section (seen in the gold run, where a small corner region that mixes
three others appears along one edge). The summed spectra are nearly free
of noise and there is no smoothing, so the map is as sharp as the
detector.

Sections that a single pixel cannot tell apart, less than
`--min-pixel-separation` (10) standard deviations apart with typical
counts, are fitted as one spectrum, and their pixels are then given back
to whichever of them is nearest in the region labels. The rim and core of
the In foil differ when hundreds of pixels are summed but by only 4.6
standard deviations in one pixel, so they share a fraction map but are
still separate sections in the map.

The section map labels each pixel with the section that covers at least
`--section-threshold` (0.75) of it, wherever the pixel is: separate
pieces of the same section, such as a hole and the open beam beside the
foil, get the same label. Pixels with no dominant section are mixed. In
the In-Au holes data the three largest holes in each foil stand out in
the fraction maps, with peak open-beam shares of about 0.25, 0.7 and 1; the
two smallest reach less than 0.1. `--no-pixel-map` turns this step off.

Each pixel's broadband level is kept as part of its spectrum. For the
Gd-Ta foils that level, the 1/v absorption of Gd, is the strongest
difference in the image: with it the Gd stands at ten times the noise in
single pixels, and without it the Gd sits at the noise edge. Use
`--pixel-scale` to divide it out only if the beam profile changed between
the two runs. NMF on the whole normalised image struggled because the
noisy dark pixels dominate a squared-error loss.

The output holds `spectra_samples` and `x_bins`, so it can be passed
straight to `fit_abundances --input`, along with `spectra_uncertainties`,
the summed `sample_counts` and `empty_counts`, the `labels` image (`-1`
dark, `-2` boundary), the eroded `cores` that were summed, and an
`open_beam` flag for each region. It also holds `sections` (the region
that names each fitted spectrum), `section_of_region`, `mixture_of_region`
(each region's weights as a mix of the others, zero if it is not one) and,
from the pixel map, `fractions` and `fraction_uncertainties` (rows, cols,
sections), `pixel_chi2` and the full-resolution `section_labels`.

## Identifying samples with a dictionary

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

### Building the dictionary from raw selection files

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

> [!NOTE]
> On the generated `29-10` data, a dictionary built from the raw selection
> files identified **360/360** spectra correctly, and one built from the
> generated data files identified **359/360**. The two routes are therefore
> equivalent in practice, and the selection route is preferable when adding
> a new element to the dictionary.

> [!NOTE]
> `generate_training_data_poc.py` is the original proof of concept, kept for
> reference. It requires workspaces to already be loaded in Mantid.

### Plotting the dictionary entries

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

## Reading the local ENDF database

The project can read an ENDF/B-VIII.0 evaluation directly, which gives access
to the resolved resonance parameters behind the absorption dips. Three modules
work together:

| Module | Purpose |
| --- | --- |
| `src/nrti_analysis/endf_data/local_endf.py` | Finds the database and parses the MF=2 resonance files |
| `src/nrti_analysis/endf_data/resonance.py` | Reconstructs the cross-section (ENDF-102) from the resonance parameters |
| `src/nrti_analysis/endf_data/rmatrix.py` | Handles the R-matrix (LRF=7) evaluations, e.g. Cu |

The ENDF files are parsed with the [`endf`](https://github.com/paulromano/endf-python)
library, which is installed from conda-forge (`endf` in `pixi.toml`).

### Locating the database

Only the `neutrons` sublibrary of ENDF/B-VIII.0 is read. It is not shipped
with the package; `LocalENDFDatabase()` looks for it in this order:

1. the folder in the `NRTI_ENDF_DIR` environment variable (e.g. a copy
   shared by everyone on a machine);
2. the working directory and its parents, so the usual development layout
   `../ENDF-B-VIII.0/ENDF-B-VIII.0/neutrons/n-063063.endf` is found;
3. the user's data folder (`%LOCALAPPDATA%\nrti-analysis` on Windows,
   `~/.local/share/nrti-analysis` on Linux; `NRTI_DATA_DIR` moves it).

When none has it, it is downloaded from the NNDC to the user's data folder:
310 MB, about a minute, once. The file is checked against a pinned SHA-256.
To download it ahead of time (e.g. before working offline), run

````bash
pixi run nrti-download-endf
````

and set `NRTI_ENDF_DOWNLOAD=0` to get an error instead of a download.

The caches (templates, broadening matrices, the discovery scan) are in the
user's cache folder (`%LOCALAPPDATA%\nrti-analysis\cache` on Windows,
`~/.cache/nrti-analysis` on Linux; `NRTI_CACHE_DIR` moves it), not in the
package, and can be deleted at any time.

An explicit path can always be given instead:

````python
from nrti_analysis.endf_data.local_endf import LocalENDFDatabase

db = LocalENDFDatabase(root=r"..\ENDF-B-VIII.0\ENDF-B-VIII.0")
print(db.available_isotopes()[:5])
````

### Reconstructing a cross-section

The MF=3 tabulated cross-sections have only a handful of points in the
resonance region, so the dips cannot be resolved from them. The MF=2
resolved resonance parameters are therefore reconstructed according to
ENDF-102 (SLBW/MLBW, Reich-Moore and R-matrix):

````python
import numpy as np

from nrti_analysis.endf_data.local_endf import LocalENDFDatabase
from nrti_analysis.endf_data.resonance import total_cross_section
from nrti_analysis.endf_data.rmatrix import RMatrixParameters, rmatrix_total_cross_section

db = LocalENDFDatabase()
energies = np.linspace(1.0, 500.0, 20000)

params = db.resonance_parameters("Cu", 65)
if isinstance(params, RMatrixParameters):
    result = rmatrix_total_cross_section(params, energies)
else:
    result = total_cross_section(params, energies)

print(result.total.max(), "barns")
````

### Why the resonance energies matter

The dips in a measured profile are at the **resonance** energies, so they can
be matched directly against the ENDF evaluation:

| Element | Resonance energies (eV) |
| --- | --- |
| Ag | 5.190, 16.300, 30.600, 51.560, 55.800, 71.000, 87.700 |
| Au | 4.900, 60.291 |
| In | 1.457, 3.850, 9.070, 12.040, 15.025, 22.730, 24.990, 39.610 |
| Zn | 223.100 (Zn-67), 281.000 (Zn-64), 448.200 (Zn-67) |
| Nb | 194.250, 378.470 |
| Cu | 230.044 (Cu-65) |

> [!NOTE]
> Use the **natural isotope mixture** when simulating a metal sample, not a
> single isotope. The copper dip at ~230 eV is the Cu-65 R-matrix resonance;
> Cu-63 has no resonance below 400 eV.

### Comparing a measured profile with a cross-section

Measured profiles are *transmissions* (dips), while cross-sections are *peaks*.
Convert the measured profile to optical thickness before comparing:

````python
import numpy as np
from scipy.ndimage import median_filter

positive = profile[profile > 0]
reference = np.median(positive)
optical_thickness = -np.log(np.maximum(profile / reference, 1e-12))

residuals = optical_thickness - median_filter(optical_thickness, size=51)
````

The residual of the measured profile can then be correlated with the
reconstructed cross-section to identify the element. Doing this with the local
ENDF database alone identifies Ag, Au, In, Zn, Cu and Nb correctly; the Fe
entry in the dictionary is known to be noise and is not identified.

### Fitting a region against the ENDF database

`src/nrti_analysis/analysis/fit_endf.py` fits a measured region against the
cross-sections of a list of elements, without needing a dictionary of
measured spectra at all. It is the theoretical counterpart of
`fit_abundances.py`.

> See [`docs/fit_endf.md`](docs/fit_endf.md) for a full description of
> how the fit works: the model, the optimisation, the four fit routes, and
> the two scale-related subtleties that the fit has to get right.

The model is the transmission law

````text
T(E) = a * exp(-sum_i c_i * sigma_i(E))
````

where `sigma_i` is the reconstructed cross-section of element `i`, `c_i`
is its areal density, and `a` is an overall amplitude that puts the model
on the same scale as the measured profile (see
[The scale of the model](#the-scale-of-the-model-the-fitted-amplitude)).
The fit is a non-negative least squares fit of this model to the measured
transmission, with the templates broadened by the **measured** resolution
of the instrument. The resolution is not fitted; see
[the resolution is measured, not fitted](#the-resolution-is-measured-not-fitted).

**The fit needs only a profile and an energy grid.** It does not need a
dictionary: the dictionary is just one way of holding the measured
regions, and it is the *measured dictionary* route that needs one.

```python
import numpy as np

from nrti_analysis.analysis.fit_endf import fit_region
from nrti_analysis.endf_data.templates import build_fine_templates

# A profile is one transmission spectrum, and the energies are the bin
# centres in eV.
energies = np.sqrt(x_bins[:-1] * x_bins[1:]) / 1000.0
templates = build_fine_templates(["Ag", "Au", "In", "Zn", "Cu", "Nb", "Fe"], energies)

result = fit_region(
    profile,
    ["Ag", "Au", "In", "Zn", "Cu", "Nb", "Fe"],
    energies=energies,
    templates=templates,
)
print(result.dominant)             # 'Cu'
print(dict(zip(result.symbols, result.fractions)))
```

From the command line, a raw selection workspace can be fitted directly:

````bash
python -m nrti_analysis.analysis.fit_endf \
    --workspace "path/to/Havar_5foils_div_Empty_normMonitor_selection.nxs=Havar/Havar_5foils" \
    --elements Co Cr Ni W Mo Mn Fe \
    --output endf_fits.csv
````

The name after the `=` is the name of the region, and it is used to look
the metadata and the known composition up. `--l2` may be given more than
once, and the profiles of the conversions are averaged.

The regions of a dictionary can be fitted instead, which is convenient
when the dictionary has already been built:

````bash
python -m nrti_analysis.analysis.fit_endf \
    --dictionary dictionary_all_elements.npz \
    --elements Ag Au In Zn Cu Nb Fe \
    --exclude-background \
    --output endf_fits.csv
````

Use `--region` to fit only some of the regions, and `--output` to write the
results to a CSV file. The CSV holds the dominant element, the residual, the
fitted broadening, and the fraction, areal density and correlation of each
element.

> [!NOTE]
> The templates are cached on disk in the user's cache folder (see
> [Locating the database](#locating-the-database)), so only the first run is slow.
> Building the templates for all seven elements takes about fifteen seconds;
> a cached run takes about a tenth of a second.

> [!NOTE]
> The **fractions** are the shares of the modelled optical thickness, not
> the shares of the areal density. The elements have very different
> cross-section magnitudes, so an element with a small cross-section needs a
> large areal density to make the same dip. The areal densities are
> reported separately.

> [!IMPORTANT]
> The cross-sections are evaluated on a grid **sixty times finer** than the
> measurement grid, and are sampled back onto it after the broadening. This
> matters: the measurement grid has a step of about 0.5 %, which is 1.15 eV
> at 230 eV, and that undersamples the narrow resonances. Measured on the
> real grid, natural copper peaks at 80.8 barns on the fine grid but only
> 51.0 barns when it is evaluated on the measurement grid, and the niobium
> resonance at 378 eV loses a factor of 2.3 (2147 barns down to 924). Use
> `build_fine_templates` rather than `build_templates` when the templates
> are to be compared with a measured spectrum.

### Identifying the measured regions

Fitting every measured region of the dictionary against the local ENDF
database gives the correct element for six of the seven regions:

| Region | Dominant | Fraction |
| --- | --- | --- |
| `Ag/Ag` | Ag | 0.976 |
| `Au/Au_1foil` | Au | 0.985 |
| `In/In` | In | 0.997 |
| `Zn/Zn` | Zn | 0.849 |
| `Cu/Cu` | Cu | 0.940 |
| `Nb/Nb_disk_right` | Nb | 0.964 |
| `Fe/Fe_7f` | Ag | 0.584 |

The iron region is the one that was already known to hold only noise, so
there is nothing there for the fit to find.

### Multi-element standards

The same fit can be applied to the multi-element standards. The Havar
standard is a Co/Cr/Ni/W/Mo/Mn/C/Be/Fe alloy, and the SrTiO standard is
strontium titanate. Their selection workspaces are not part of the
single-element dictionary, so they are fitted directly:

````python
import numpy as np
from pathlib import Path
from mantid.simpleapi import Load

from nrti_analysis.loading.load_and_normalise import convert_TOF_to_energy
from nrti_analysis.analysis.fit_endf import fit_region
from nrti_analysis.endf_data.templates import build_templates

base = Path("../NPRAISE - standards/NPRAISE - standards/Normalised nGEM data/2Dmaps")
workspace = Load(
    str(base / "Havar/Havar_5foils_div_Empty_normMonitor_selection.nxs"),
    OutputWorkspace="Havar_selection",
    StoreInADS=False,
)

profiles = []
for l2 in [0.62, 0.63, 0.64, 0.65]:
    converted = convert_TOF_to_energy(workspace, l2=l2, output_name=f"havar_{l2:g}")
    profiles.append(converted.extractY().mean(axis=0))
    x_bins = converted.readX(0).copy()

profile = np.mean(profiles, axis=0)
energies = np.sqrt(x_bins[:-1] * x_bins[1:]) / 1000.0
elements = ["Co", "Cr", "Ni", "W", "Mo", "Mn", "C", "Be", "Fe"]
templates = build_templates(elements, energies)

result = fit_region(profile, elements, templates=templates)
print(result.dominant)          # 'Co'
print(result.excluded)          # ['C', 'Be']
````

The result for Havar is:

| Element | Fitted mass % | Wikipedia mass % |
| --- | --- | --- |
| Co | 87.4 | 42.0 |
| W | 6.1 | 2.7 |
| Mo | 3.3 | 2.2 |
| Mn | 3.2 | 1.6 |
| Cr | 0.0 | 19.5 |
| Ni | 0.0 | 12.7 |
| Fe | 0.0 | 19.05 |
| C | not identifiable | 0.2 |
| Be | not identifiable | 0.05 |

Cobalt is found, and it dominates because the **Co-59 resonance at 132 eV is
very wide** (Γt = 5.74 eV), so it produces the broad absorption band that
peaks at ~130 eV in the measured profile.

The other elements are not found because **they have no resolved resonances
between 1 and 500 eV**. Chromium, nickel and iron have only a smooth
continuum there (about 2.1, 0.75 and 0.67 barns, nearly flat), and their
templates are too similar to each other to be told apart. Carbon and
beryllium have a cross-section of exactly zero, so they carry no information
at all; the fit leaves them out and reports them separately.

The same applies to SrTiO: the **Sr resonance at 3.52 eV** matches the
observed dip at 3.52 eV exactly, so strontium is found, but titanium has no
resonances in this range and oxygen has a zero cross-section.

### Saturated dips

A deep dip does not reach zero transmission: it is limited by the background
and by the detector, so it flattens out at some level above zero. The fit
therefore has a floor term,

````text
T(E) = floor + (1 - floor) * exp(-sum_i c_i * sigma_i(E))
````

The floor is estimated from the profile: it is the smallest transmission,
but only when the bottom of the dip is genuinely flat, so that a sharp
unsaturated dip is not mistaken for a saturated one. It can also be set
explicitly with the `floor` argument or the `--floor` option.

The result carries a `saturated` flag, which is set when the floor is
non-zero. **When the dip is saturated, the depth of the dip carries no
information about the amount of material**, so the fitted abundances are
not quantitative. Only the wings of the dip, where the transmission is
still well above the floor, carry the amplitude information.

There are three ways to deal with this, in increasing order of reliability.

**Leave the saturated bins out.** The `unsaturated_only` argument (the
`--unsaturated-only` option) leaves out the bins that are pinned at the
floor, and fits only the wings. The result reports how many bins were used
in `unsaturated_bins`.

**Fit the resonances and the continuum separately.** The `separate_continuum`
argument (the `--separate-continuum` option) splits each cross-section into
its narrow resonances and its smooth continuum, and fits them with separate
coefficients. This is because the wings of a resonance look exactly like a
continuum, so when the two are fitted together the amplitude of the
resonance trades off against the continuum. The result then reports
`resonance_areal_densities` and `continuum_areal_densities` separately.

**Constrain the composition.** The `fixed_composition` argument (the
`--composition` option) holds the composition of the sample fixed and fits
only the overall amount of material. This is the most reliable of the three,
because the shape of the dip is then fixed and only its amplitude is
fitted, so the saturated bottom cannot bias the answer.

> [!IMPORTANT]
> The Havar Co dip is saturated: the profile bottoms out at a transmission
> of 0.0405 over 119–144 eV, and the Co resonance implies a peak optical
> thickness of about 96, far above the 3.2 that the measurement can
> resolve. The 87 % cobalt figure from a free fit is therefore **not** a
> measurement of the cobalt content.
>
> With the composition held fixed at the known values, the fit recovers
> the cobalt areal density exactly: **N·t_Co = 0.007140** atoms per barn,
> against 0.007140 from the reference fit. The total areal density comes
> out at 0.017152 against 0.01715. The free fit gives 0.007676, which is
> 7.5 % high.
>
> The resonance-plus-continuum split is *not* the answer here. It is
> unbiased on synthetic data, but on the real Havar data it is 32 % off,
> because the measured band is about four times broader than the ENDF
> cobalt resonance. The split model has a genuine degeneracy that the
> free fit exploits.

### The scale of the model: the fitted amplitude

The measured profile is a transmission that has been divided by its
median, so that it is one where the sample does not absorb. The model
above has no such division, so its continuum sits below one, and a fit
that compares the two directly has to shrink the optical thickness to
bring the continuum of the model up to the continuum of the data. That
shrinks every component of the fit, including the resonances, and the
fitted areal densities come out far too small.

The fit therefore carries an overall amplitude,

````text
T(E) = floor + (1 - floor) * a * exp(-sum_i c_i * sigma_i(E))
````

where `a` is fitted alongside the areal densities. The amplitude absorbs
the difference between the scale of the model and the scale of the data,
so the abundances are not distorted by it. The fitted value is reported as
`result.amplitude`.

> [!IMPORTANT]
> This matters a great deal in practice. With the amplitude missing, every
> fitted areal density came out far too small, and the error was a pure
> scale error rather than noise. The size of the error grows with how much
> material there is: on the real copper template the no-amplitude model
> recovers a true N·t of 0.005 as 0.0014 (29 %), and a true N·t of 0.05
> as 0.0053 (11 %). The dip depths were also badly wrong, with the model
> reaching a dip of 0.65 % where the data showed 12.4 %.
>
> The amplitude is not a fudge factor. It is the reciprocal of the median
> of the modelled transmission, and it is recovered exactly on synthetic
> data.

Because the profile is divided by its median, a uniform brightness
difference between the sample run and the empty run carries no
information about the sample: it is divided straight back out, and the
amplitude is unchanged by it. The amplitude is there to correct the
*model*, not to absorb a mis-measured empty beam.

`--no-normalise` turns the amplitude off, and also stops the profile
from being divided by its median. It is only for fitting a profile that
has not been normalised in the first place.

### What the spectrum cannot see

The amplitude and the amount of material are not independent. Adding a
constant to the optical thickness while multiplying the amplitude by the
exponential of that constant leaves the model exactly unchanged:

````text
a * exp(c) * exp(-(tau + c)) = a * exp(-tau)
````

An element whose cross-section is nearly **flat** over the measured
range is therefore not constrained by the spectrum at all: a constant
can be added to its contribution to the optical thickness without the
model changing, so the fit can give it an arbitrarily large abundance
and let the amplitude absorb the difference. The fit does exactly that.

The measure of how flat an element is the depth of its feature, which
is the range of its broadened cross-section over the measurement grid
divided by its mean. The elements that run away are the flat ones:

| Element | Depth | | Element | Depth |
| --- | --- | --- | --- | --- |
| Pb | 0.001 | | V | 1.20 |
| Fe | 0.036 | | Cu | 2.20 |
| Ti | 0.068 | | Ce | 2.84 |
| Cr | 0.144 | | Cl | 3.29 |
| Ni | 0.192 | | Zn | 7.4 |

The fit therefore leaves out the elements whose depth is below a
threshold of 0.5, which sits in the gap between the flat elements and
the ones the spectrum really constrains. They are reported in the
`excluded` field of the result.

> [!IMPORTANT]
> Without this, the Havar sample gives iron an areal density of **0.67
> atoms per barn**, thirty times the total amount of material in the
> sample, and the amplitude runs away to 1.69. With it, the amplitude
> comes back to 1.07 and every fitted element is close to its true
> value.
>
> The exclusion only applies to the **free** fit. When the composition
> or the amount of material is known from the metadata, the elements are
> constrained by that rather than by the spectrum, so they all stay in.

### Checking the fit against a standard

`scripts/verify_standards.py` fits the measured standards, where the metadata
says what should be in the sample, and compares the answer with the
metadata. It needs the measured standards and the local ENDF database,
and takes a few minutes:

````bash
python scripts/verify_standards.py
````

The free fit gives, for the Havar sample:

| Element | Fitted N·t | Expected N·t |
| --- | --- | --- |
| Co | 0.010062 | 0.009039 |
| W | 0.000201 | 0.000184 |
| Mo | 0.000314 | 0.000287 |
| Mn | 0.000366 | 0.000365 |

Chromium, nickel and iron are left out of the free fit because the
spectrum cannot see them, but with the composition held fixed they come
back as 0.005250, 0.003023 and 0.004656, against 0.004821, 0.002776 and
0.004276 expected.

### Sample metadata: how much of each element

The free fit answers *which elements are present*. The metadata is what
turns it into *how much of each element*, because the depth of a dip gives
the product of the amount of material and the cross-section, and only the
metadata breaks that degeneracy.

`src/nrti_analysis/analysis/sample_metadata.py` holds that metadata: the thickness
of each sample, its composition, its density, its measured floor and its
temperature. It
can be read from a YAML file or from the Excel spreadsheet of the
standards, and `configs/standards_metadata.yaml` holds the metadata of the
standards as it is currently known.

The amount of material is worked out from the thickness, the density of
the sample and the mean molar mass of its composition:

````text
mass per unit area  = density * thickness
mean molar mass      = sum_i (number fraction_i * atomic mass_i)
atoms per barn       = mass per unit area / mean molar mass * N_A / 1e24
````

The density of a mixture is the mass weighted harmonic mean of the
densities of its elements, which is what the code uses when the density is
not given.

#### Three modes

| Mode | Needs | Answers | Frees |
| --- | --- | --- | --- |
| **Discovery** (the default) | nothing | which elements | everything |
| **Fixed amount** | thickness + composition | the relative abundance | the proportions |
| **Fixed composition** | the composition | the amount of material | the amount |

The **fixed amount** mode is the one that answers "the thickness and the
elements are known, but what are the ratios?". The amount of material is
pinned by the metadata, and the fit finds the proportions on the simplex,
so they always sum to one and are all positive. Because the depth of the
dip is fixed rather than fitted, the proportions are determined by the
*shape* of the dip, which is far more robust when the dip is saturated.

````python
from nrti_analysis.analysis.fit_endf import fit_region
from nrti_analysis.analysis.sample_metadata import load_metadata

metadata = load_metadata("configs/standards_metadata.yaml")
havar = metadata["Havar/Havar_5foils"]

result = fit_region(
    profile, ["Co", "Cr", "Ni", "W", "Mo", "Mn", "Fe"],
    templates=templates,
    fixed_amount=havar,
)
print(dict(zip(result.symbols, result.mass_fractions)))
````

From the command line:

````bash
python -m nrti_analysis.analysis.fit_endf \
    --dictionary dictionary_all_elements.npz \
    --elements Ag Au In Zn Cu Nb Fe \
    --metadata configs/standards_metadata.yaml \
    --fixed-amount \
    --output endf_fits.csv
````

Regions with no metadata are skipped rather than being an error. The CSV
gains a `mass_fraction_<element>` column for each element.

> [!NOTE]
> The **fractions** are the shares of the modelled optical thickness. The
> **mass fractions** are the shares by mass, which is the usual way a
> composition is quoted. They are different things, because the elements
> have very different cross-sections. Both are reported.

> [!IMPORTANT]
> The metadata is only as good as the sample it describes, and some of the
> standards do not agree with themselves. The gold foil is the clearest
> case: its mass and area imply a thickness of 0.27 mm, but the stated
> thickness is 0.02 mm, a factor of 13.7 apart. The `Measured std` sheet
> also marks `Phosp. Bronze` and `SnPbSb` as **"not realiable"**, so no
> metadata is given for them.
>
> The absolute calibration is still not good enough to quote an areal
> density to better than about 10–20 %. On the single-element foils the
> fitted areal density is 0.84 to 0.95 of the value the metadata
> predicts, and the shortfall is worst for the thickest samples. The
> dominant cause is the energy resolution: the time-of-flight binning
> gives a resolution that grows as the square root of the energy, and the
> fit has to approximate it. The resolution has since been measured
> directly from a gold foil run, and the code now uses the measured
> value rather than a constant broadening, which improves the calibration
> but does not remove the shortfall.

### The resolution is measured, not fitted

The resolution of the instrument was measured from the gold foil
standard, so the fit does **not** search over it. The calibration uses
the 60.2914 eV resonance of gold-197, because it is both strong and
sharp: its cross-section is 28 % of the largest value in the range and
its intrinsic width is 0.31 %. The 4.900 eV resonance, which is far
stronger, is useless, because it is 2.8 % wide intrinsically and it
saturates.

| Contribution | Width |
| --- | --- |
| the time-of-flight binning | 0.265 % at 60 eV, growing as √E |
| the moderator pulse | 0.367 % at 60 eV, growing as √E |
| the Doppler broadening | 0.207 % at 60 eV, shrinking as 1/√E |
| the analysis grid | 0.144 % |
| the detector | 0.674 % |
| **the total** | **0.850 % at 60 eV** |

Two details matter here, and both were wrong before. A time-of-flight
bin is a **box**, not a Gaussian, so the Gaussian of the same standard
deviation is narrower by √12 — treating it as a Gaussian made the
resolution 3.46 times too wide. And the **analysis grid** is a
broadening term of its own, because binning averages the spectrum over
the width of the bin.

The **moderator pulse** is the third √E term. The neutrons leave the
spallation target moderated in a small water moderator, and they arrive
at the detector spread over about 400 ns. That is a time uncertainty
like the time-of-flight binning, so it gives a resolution that grows as
√E, and it is added in quadrature with the binning. The value is the
one quoted for the INES beamline in Marcucci *et al.*, *Scientific
Reports* **15**, 19344 (2025), which is the instrument this data was
measured on.

The **Doppler broadening** is the one term that *shrinks* as the energy
rises. The nuclei of the sample are moving, so the resonance is smeared
by `√(2 k_B T m_n / (m_t E))`, which goes as 1/√E. It is applied per
element, using the mass of the isotope being fitted, or the atomic mass
for an element. The templates built from the ENDF resolved resonance
parameters are at 0 K, so without this term the model is sharper than
the sample really is. The temperature comes from the `temperature`
field of the sample metadata, in kelvin, and falls back to 293.6 K
(20 °C) when the metadata does not give one; `--temperature` overrides
it and `--no-doppler` switches it off.

The **total** is the quantity that is measured directly, as a single
Gaussian, and it is the one that does not depend on how the resolution
is split up. The gold foil gives only one usable probe — the 60.2914
eV resonance — because the 4.900 eV one saturates and the 451.1114 eV
one is lost in the noise. With one probe the split is not unique, so
the width of the time-of-flight bin is held at its known value of 1 µs
and the detector takes what is left.

> [!NOTE]
> The paper quotes the resolution of the beamline as
> ΔE/E = 4·10⁻⁴·√E, from 4·10⁻⁴ at 1 eV to 4·10⁻² at 10 keV. That is
> a *beamline* estimate, following Schillebeeckx *et al.* (JRC, 2014),
> and it corresponds to a time uncertainty of about 340 ns — very close
> to the 400 ns moderator pulse alone. It does **not** include the
> detector's own resolution or the analysis grid, so it is not
> directly comparable with the total measured here, which is larger at
> low energy and comparable at high energy.

> [!IMPORTANT]
> The resolution is **not** fitted from the sample being analysed, and it
> should not be. Fitting it does not measure it: the three standards
> each prefer a different resolution, differing by a factor of 2.3,
> because the search absorbs whatever the model does not explain into
> the width. On synthetic data made at a known resolution, the search
> recovers the abundances to 1–2 %, whereas the measured resolution
> recovers them exactly. The search is still available with
> `--search-resolution`, for data from a different instrument or
> setting, but it should be used to *check* the measured value rather
> than to find one.

### Isotopes

A sample does not have to hold the natural isotopic composition of an
element. Enriched material, and material made from separated isotopes, are
both common, and **the resonances of the isotopes of an element sit at
different energies**, so they can be told apart.

This is what makes the technique more than an elemental analysis. The
resonances of the two stable isotopes of silver, for example, do not
overlap at all:

| Isotope | Strongest resonances (eV) | Peak cross-section |
| --- | --- | --- |
| Ag-107 | 16.3, 51.6, 202.4 | 5 558 barns |
| Ag-109 | 5.19, 30.6, 71.0, 133.9 | 34 197 barns |

The isotopes are fitted by giving their names instead of the element name:

```python
from nrti_analysis.endf_data.templates import build_fine_isotope_templates
from nrti_analysis.analysis.fit_endf import fit_region

templates = build_fine_isotope_templates(["Ag-107", "Ag-109"], energies)

result = fit_region(
    profile, ["Ag-107", "Ag-109"], templates=templates
)
print(result.atomic_fractions)   # the share of the atoms
print(result.mass_fractions)     # the share by mass
print(result.isotopes)           # {'Ag-107': 107, 'Ag-109': 109}
```

From the command line:

````bash
python -m nrti_analysis.analysis.fit_endf \
    --dictionary dictionary_all_elements.npz \
    --isotopes Ag-107 Ag-109 \
    --output isotope_fits.csv
````

The CSV gains an `atomic_fraction_<isotope>` column for each isotope.

> [!NOTE]
> The **atomic fractions** are the share of the atoms, which is the usual
> way an isotopic composition is quoted. The **mass fractions** are the
> share by mass. The `fractions` are shares of the modelled optical
> thickness, which is a third thing and is usually not what you want for
> isotopes.

#### The silver flake test

The `Ag_Pb_Isotopes_normMonitor.nxs` standard holds flakes of the two
separated silver isotopes. Fitting the two connected regions of the
sample gives:

| Region | Ag-107 (atomic) | Ag-109 (atomic) |
| --- | --- | --- |
| the larger flake | 92.2 % | 7.8 % |
| the smaller flake | 0 % | 100 % |

The two flakes are cleanly separated, which is the point of the test: the
same element, the same energy range, but told apart by the position of
the resonances rather than by the element itself.

> [!IMPORTANT]
> The isotopes can only be told apart when their resonances do not
> overlap. That is a property of the element, not of the code, and it
> does not hold for every element. The isotopes of silver are an
> unusually good case.

### The sample metadata

The file `Standard with nGEM.xlsx`, next to the data, records the
thickness and the composition of every standard. The `Details` sheet gives
the mass, the thickness, the area and the stable isotopes of each sample,
and the `Measured std` sheet gives the thickness in millimetres and the
number of foils. This is what makes the fits quantitative, because the
expected areal density of each element can be worked out from the
thickness and the density.

| Sample | Composition | Thickness |
| --- | --- | --- |
| Au foil | Au-197 (100%) | 0.02 mm (1 foil), 0.04 mm (2 foils) |
| Brass | Cu-63 (69.15%), Cu-65 (30.85%) | 0.1, 0.6, 1.2, 2.0 mm |
| Bronze sheet | Cu 94%, Sn 6% | 2 mm |
| Havar | Co 42.5%, Cr 20%, Ni 13%, Fe, W, Mo, Mn | 2.5 mm (5 foils) |
| Fe | Fe 99.5% | 0.25 mm (1 foil), 1.75 mm (7 foils) |
| Zn | Zn | 2 mm |
| Nb | Nb 99.9% | 0.25 mm (1 disk), 0.75 mm (3 disks) |
| In | In-113 (4.29%), In-115 (95.71%) | 0.2 mm |
| SrTiO | Sr, Ti, O | 2.14 g of powder |
| SnPbSb | Sn 60%, Pb 39%, Sb 1% | 0.1 mm |

The fit reproduces the known composition of the phosphor bronze sheet to
within a few per cent: **Cu 94.0% and Sn 6.0%**, against the nominal
Cu 94 / Sn 6.

> [!NOTE]
> The thickness series are the way to deal with a saturated dip. A dip
> that is clipped at the floor carries no information about the amount of
> material, but the same sample measured at a thinner setting does. The
> gold foils are the clearest case: the one-foil measurement bottoms out
> at a transmission of 0.071, and the two-foil measurement at 0.038, so
> the floor can be solved for from the pair.

> [!WARNING]
> Two of the files are duplicates of each other: `Brass_5f_normMonitor_
> selection.nxs` and `Brass_20f_normMonitor_selection.nxs` hold exactly
> the same data, so the 20-foil brass is not actually measured.

### What the energy range can and cannot do

The energy range of the data limits which elements can be identified, but
**extending it above 500 eV does not help**. The 500 eV limit is only the
rebin parameter (`"1000,-0.005,500000"`); the raw data spans 0.718 eV to
2.87 MeV with good statistics. Fitting the Havar standard at 500, 1000,
2000, 3000 eV and at 2.0 and 2.9 MeV gives the same answer every time:
cobalt at about 88 %, and no chromium, nickel or iron at all.

The reason is that **chromium, nickel and iron have no resonances at all
between 500 and 1000 eV**. Their first resonances are at 1151 eV (Fe),
1290 eV (Ni) and 1626 eV (Cr), and by then the detector's energy
resolution has degraded too far to resolve them. The nGEM flight path is
23.43 m with 1 µs time bins, and the total resolution was measured from a
gold foil run at 0.850 % at 60 eV. The relative resolution is

````text
dE/E = 2 * dt / t = 2 * dt * sqrt(E / (2 * m * L))
````

for the time-of-flight binning alone, which is 0.0003 at 1 eV, 0.0076 at
500 eV and 0.0137 at 1626 eV, with the moderator pulse, the detector, the
analysis grid and the Doppler broadening added in quadrature on top. The
total is 0.0175 at 1 eV, 0.0148 at 500 eV and 0.0245 at 1626 eV. The
visibility of a resonance, the ratio of its
width to the resolution, is therefore:

| Element | Resonance | Γt/E | dE/E | Visibility |
| --- | --- | --- | --- | --- |
| Ag | 5.2 eV | 0.359 | 0.0119 | 30 |
| Au | 4.5 eV | 0.323 | 0.0103 | 31 |
| Mn | 340.8 eV | 3.068 | 0.0129 | 238 |
| Co | 132.0 eV | 3.033 | 0.0099 | 305 |
| Fe | 1151 eV | 0.013 | 0.0209 | 0.62 |
| Ni | 1290 eV | 0.009 | 0.0220 | 0.41 |
| Cr | 1626 eV | 0.004 | 0.0245 | 0.16 |

The visibility of chromium, nickel and iron is still far too small to be
useful, but the margin over the other elements has narrowed a great deal:
the resolution is now dominated by the detector rather than by the
time-of-flight binning, and the detector's contribution does not grow with
the energy. At the lowest energies the Doppler broadening of the sample
takes over instead, because it grows as 1/√E.

The resolution gets *worse* as the energy rises, because the flight time
grows as the square root of the energy while the time bins stay fixed. The
chromium, nickel and iron resonances above 500 eV are 1.6 to 6 times too
narrow to be seen. The growth is now much slower than it used to be
assumed, because the detector's own resolution does not grow with the
energy and now accounts for most of the total.

The elements with usable resonances between 1 and 500 eV are Ag, Au, In,
Zn, Cu, Nb, Co, W, Mo, Mn and Sr. The others need a different measurement
rather than a different energy range: a better-resolution instrument, a
different modality, or the measured-dictionary route of
`fit_abundances.py`.

> [!NOTE]
> The low-energy region does carry different information, because the
> resonances of tungsten and molybdenum are dense there. Fitting the Havar
> standard over 1–80 eV gives cobalt 66 %, tungsten 20 % and molybdenum
> 15 %, where the full range gives cobalt 88 %. Chromium, nickel and iron
> remain at zero in every case, because their 1/v continua are too similar
> to each other to be told apart: the chromium and nickel templates
> correlate at +0.57 over the whole range and at +0.999 below 20 eV.

### Finding what is in an unknown sample

The last sections assume that somebody already knows which elements are in
the sample. When the sample is genuinely unknown, the fit has to decide
that for itself.

**The energy range does the pruning.** A nuclide that has no resonance
between 1 and 500 eV leaves no trace in the spectrum, so it cannot be
found and does not need to be fitted for. Scanning the ENDF database for
the nuclides that do have a resonance in the range leaves **60 elements
with a natural abundance** (and 191 isotopes). This is the whole candidate
list, and it is small enough to fit all at once.

`src/nrti_analysis/endf_data/discovery.py` performs the scan:

````python
from nrti_analysis.endf_data.discovery import scan_database

result = scan_database(1.0, 500.0)
print(result.element_count)    # 60
print(result.isotope_count)    # 191
print(result.resonance_count)  # 12045
print(result.elements[:10])
````

The scan reads every file in the database and takes about ninety seconds.
It is cached on disk, so it is only paid once, and afterwards the same
call takes about twenty milliseconds.

The candidates are the elements that have a resonance in the range **and**
a natural abundance. The second condition removes the elements that could
never be in a natural sample: americium, berkelium, californium,
curium, neptunium, promethium, polonium, plutonium, radium and
technetium. It also removes sodium, nickel and yttrium, whose only
resonances in the range belong to the radioactive isotopes sodium-22,
nickel-59 and yttrium-90.

The command line does the whole thing in one step:

````shell
python -m nrti_analysis.analysis.fit_endf \
    --workspace "Havar/Havar_5foils_div_Empty_normMonitor_selection.nxs" \
    --discover \
    --output havar_discovery.csv
````

`--discover` fits every candidate element, and `--discover-isotopes` fits
every candidate isotope instead. On the Havar standard the element route
finds cobalt at 92 %, with tungsten, manganese and molybdenum as the
smaller components.

> [!NOTE]
> Chromium, nickel and iron are **present in the sample but are reported as
> zero** by the free fit. Their resonances in this range are weak and broad,
> so over the measured window their cross-section is almost flat (a relative
> depth of 0.14, 0.19 and 0.04, against 1.2 for vanadium and 2.4 for
> copper). A flat cross-section cannot be separated from the continuum, so
> the fit is free to assign it any amount, and the fit is held to the
> amount that matches the continuum best — which is zero. They are excluded
> from the free fit for that reason.
>
> Supplying the composition (`--fixed-composition`) or the total amount
> (`--fixed-amount`) keeps them in, and then they are recovered: on the
> Havar standard the fitted areal densities are Cr 0.0053, Ni 0.0030 and
> Fe 0.0047 against expected values of 0.0048, 0.0028 and 0.0043.

> [!IMPORTANT]
> An element that has no resonance in the measured range cannot be found,
> and it cannot be ruled out either. Its smooth 1/v continuum can hide
> behind that of another element, and the fit gives it a share of zero
> rather than saying that it is absent. This is a limitation of the
> measurement, not of the fit, and it is why the spectrum below 500 eV
> cannot tell chromium, nickel and iron apart.

#### Having a resonance is necessary, but not sufficient

A resonance in the measured range is only the *first* requirement. The
resonance also has to survive the resolution of the instrument, and it
must not be blended with the resonance of another element.

The nGEM flight path is 23.43 m with 1 µs time bins, and the total
resolution was measured from a gold foil run at 0.850 % at 60 eV. The
relative resolution is 0.0072 at 1 eV, 0.0114 at 230 eV and 0.0146 at
480 eV. A resonance much narrower than that is smeared away. The useful
measure is the **modulation of the resonance above the local continuum,
after the instrument has smeared it**:

| Element | Resonance | Total σ | Modulation | Resolution | Findable? |
| --- | --- | --- | --- | --- | --- |
| Sn | 111.2 eV | 1915 b | 79 % | 1.01 eV | yes |
| Ag | 133.9 eV | 2866 b | 77 % | 1.24 eV | yes |
| Cu | 230.0 eV | 80.8 b | 73 % | 2.26 eV | yes, but see below |
| Au | 60.3 eV | 10218 b | 63 % | 0.53 eV | yes |
| Zn | 223.1 eV | 199 b | 50 % | 2.19 eV | yes |
| Fe | 358.9 eV | 1.6 b | 46 % | 3.80 eV | marginally |
| Pb | 480.0 eV | 10.9 b | 5 % | 5.39 eV | **no** |
| Co | 132.0 eV | 10537 b | 3 % | 1.22 eV | yes |
| Mn | 340.9 eV | 3254 b | 1 % | 3.57 eV | **no** |

The resonance listed for each element is the one at which the modulation
is largest after the instrument has smeared it, which is not always the
strongest resonance of the element. Gold is the clearest case: its 4.9 eV
resonance is by far the strongest, at 36821 b, but it is 2.8 % wide
intrinsically and saturates, so it is useless. The 60.3 eV resonance is
only 28 % of that height, but it is 0.31 % wide, and it is the one that
carries the information.

Lead is the clearest example of a resonance that is present but useless.
Lead-204 has one resonance in the range, at 480 eV, but the cross-section
there is 10.87 b against a continuum of 10.19 b, so the resonance only
modulates the cross-section by 6.7 %. The feature is 0.32 eV wide and the
resolution at 480 eV is 5.39 eV, so the instrument smears it over seventeen
times its own width. What is left is a 5 % modulation of the cross-section,
which for a realistic amount of lead is a dip in the transmission of less
than 0.3 %. A simulated sample of pure lead cannot be recovered at all,
and the fit now excludes lead from the candidates outright.

Copper is the interesting middle case. Its resonance at 230.04 eV is
strongly visible, and the copper-bronze standard shows a clean dip at
230.19 eV that is 12.8 % deep, which the fit identifies as 12.6 % copper.
In the brass standard the copper is found too, but only just: zinc-67 has
a resonance at 223.11 eV and the two are 6.93 eV apart, against a
resolution of 2.24 eV at 226 eV. They are resolved, but only just, and the
measured profile shows two separate dips, one at 222 eV and one at 230 eV.
The fit gives copper 54 % and zinc 46 % of the two, against the nominal
63.7 % and 36.3 %. Fitting the resonances and the continuum separately
recovers copper in brass with a resonance areal density of 0.0149 against
0.0056 for zinc.

> [!WARNING]
> The separated fit reports a large lead abundance in every sample. That
> is an artefact: the "resonance part" of the lead cross-section is
> essentially flat, so a large coefficient on it produces almost no
> optical thickness and is left unconstrained. The plain fit does not
> have this problem, and with the corrected resolution model lead is
> excluded from the candidates altogether, because its only resonance in
> the range is smeared away.

## Generating synthetic spectra from the ENDF cross-sections

`src/nrti_analysis/analysis/synthesize.py` builds spectra from theory rather than
from the instrument. The cross-section of an element comes from the ENDF
database, is broadened with the resolution model, and is turned into a
spectrum with the transmission law `T = exp(-N σ)`, Poisson noise and the
brightness of the measured standard of that element.

This is what makes it possible to train a classifier without a measured
sample of every composition. See
[`docs/synthetic_data.md`](docs/synthetic_data.md) for the details.

```python
from nrti_analysis.analysis.synthesize import SyntheticGenerator

generator = SyntheticGenerator.from_dictionary("dictionary_all_elements.npz")
result = generator.generate("Ag", n_samples=100, seed=0)
```

or from the command line:

```bash
pixi run python -m nrti_analysis.analysis.synthesize \
    --dictionary dictionary_all_elements.npz \
    --output-dir synthetic/ --n-samples 100
```

### Training a 1D CNN on the synthetic data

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

#### A yes/no per element (multi-label)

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
  for every element cannot work: Au is visible from 5e-7 and black well
  before 1e-2, while Fe only shows from about 0.16. Each element draws its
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

The log stretches the deep, nearly black dips and the low-count bins,
which are the noisiest parts of a spectrum. The linear model suffers most:
it calls In as In plus up to four other elements. The false Au in the
Ta sections also grows. Ta's large resonance near 4.3 eV is close to
Au's at 4.9 eV, and the depth input gives the bottoms of those dips more
weight (a guess, not checked).

#### Classifying the sections of a segmentation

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
energy range (see "Running the analysis"), not only the network's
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

> [!WARNING]
> A classifier trained on synthetic data is a **closed-set** classifier. It
> identifies the elements it was trained on and nothing else: leave-one-
> element-out gives 0 out of 7 correct, because an unseen element is always
> assigned to one of the seen ones. The physics-based fit in `fit_endf.py`
> does not have this limitation, because it compares against the ENDF
> library directly rather than learning a decision boundary.

#### Searching for the elements of a section (open set)

`src/nrti_analysis/analysis/element_search.py` finds the elements of a spectrum
without a list of expected ones. It tries every element that could be
seen in the run's energy range, so it can find an element that no
network was trained on.

```bash
pixi run python -m nrti_analysis.analysis.element_search --segmentation regions.npz --output search.json
pixi run nrti-classify --calibrate --fit --segmentation regions.npz
```

The command line finds each run's energy scale first (as `--calibrate`
does; `--flight-path` or `--no-calibrate` to override). In
`nrti-classify` and `NRTIAnalysis` this is "the fit" (`--fit`,
`fit=True`); with `--cnn-model` as well, both answers are printed for
each section, as a second opinion.

**The model.** Each section is fitted in log transmission, where the
absorption of the elements of a sample adds:

    ln T(E) = baseline(E) + sum_j k_j ln T_j(E)

- The baseline (a level, `ln E`, `(ln E)^2`, `(ln E)^3` and `E^-1/2`)
  takes up everything without resonances: the level of the run (also
  a wrong exposure), scattering, 1/v absorption and slow trends. With
  only a level and a slope, Bi and Cd (no dips in range) were picked
  just to bend the background.
- `T_j` is an element's ENDF transmission at one of four thicknesses,
  broadened like the measurement. The thickness closest in shape is
  used, because black dips saturate.
- `k_j` scales the optical depth and must be positive.
- Each bin is weighted by `T/σ` (the error of `ln T`), and bins below
  T = 0.003 are left out.

**The search is greedy (forward selection).** Starting from the baseline
alone, it adds whichever element lowers χ² most, refitting those already
chosen with it. It stops when the best one left lowers χ² by less than
25 (5σ) times the reduced χ² (at least 1). The scaling matters for strong
spectra: when even the best model leaves a reduced χ² of 40 (the ENDF
dips never match the measured ones exactly), the errors are effectively
understated by √40. Without the scaling, every strong spectrum collected
four or five spurious elements.

The output lists the elements in the order they were found, with how
much each lowered χ²: `Hf(8930) Zr(120)` means Hf alone lowered it by
8930, and Zr then lowered it by a further 120.

**Tentative elements (`?`).** An element added while the reduced χ² is
still above 3 that lowers χ² by less than 5 % of the first element's
improvement is flagged tentative. These are mostly the leftovers of a
strong element's imperfect fit: Rh, Dy and Os after In (Rh's 1.26 eV
dip is next to In's 1.46 eV one), and Gd in the Au sections.

**Results**, with each run's fitted flight path:

| run | section | search | CNN (10 elements, 0.5) |
| --- | --- | --- | --- |
| Gd-Ta | Gd section | Ta, Gd | Gd+Ta |
| HgS | powder | Hg | Hg |
| gold | holder | Mn | Mn |
| In-Au | In sections | In, Rh? Dy? Os? Tm? | In |
| EG1M, EG4S3 (new) | samples | Mn | Mn |
| meteorite + Zr (new) | Zr pieces | **Hf, Zr** | none (no Hf or Zr class) |
| W cylinder, Ta and Gd shapes (new) | background | Mo | none |
| | right block, curved band | Ta (+ Tm, Au) | Ta |

On the alloy selections (the `*_selection.nxs` spectra of the
normalised 2D maps), the search finds all 20 expected elements (Cu+Zn
in the five brass spectra, Cu+Sn in bronze, Sn+Sb in SnPbSb, Co+W+Mn+Mo
in Havar, Nb), with 6 weak extras. A CNN trained with 16 elements (Sn,
Sb, Co, W, Sr and Mo added from ENDF) finds 17 of them at its
calibrated thresholds and 6 at 0.5. On the normalised maps, the search
finds Cu+Sn in the bronze and the Sn letters, Sn+Sb in SnPbSb, and Sr
in the SrTiO strip.

On the new runs, nothing in the W run has the W resonances (no dip at
18.8 or 7.6 eV), and the background has Mo dips at 44.7 and 71 eV. In
the meteorite run, the pieces without dips (T ≈ 0.96) fit an iron-nickel
meteorite, since Fe and Ni have no resonances in range.

**Limitations.**

- Elements without resonances between 1 and 500 eV (Fe, Ni, O, Si) go
  into the baseline and cannot be found.
- An element with few dips can be mistaken for another: the Cu standard
  (about one dip below 500 eV) comes out as Ba.
- When the main element is very strong and its fit is poor, extras
  above 5 % of its improvement are not flagged (Tm and Au after Ta in
  the W run, about 20 % of Ta's improvement). A better resolution model
  would remove them at the source.
- The greedy order matters when two elements share a dip: the first
  one chosen takes it.
- The amounts `k_j` are rough. Use the search to say which elements,
  not how much (for that, see `fit_endf.py`).
