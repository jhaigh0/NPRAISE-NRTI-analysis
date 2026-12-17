# Developing

## The repository

The installable package is `nrti_analysis` (conda name `nrti-analysis`),
under `src/`:

| Path | What it holds |
|---|---|
| `src/nrti_analysis/loading/` | Loading and normalising the sample and empty runs |
| `src/nrti_analysis/analysis/` | Segmentation, calibration, the fit, the CNN, synthesis, and the dictionary and ENDF fits |
| `src/nrti_analysis/endf_data/` | Finding, reading and reconstructing ENDF cross-sections |
| `src/nrti_analysis/models/` | Trained networks shipped with the package |
| `scripts/` | Research tools that are not part of the package |
| `tests/` | The unit tests |
| `docs/` | This site |

## Environments

The repository is a [pixi](https://pixi.sh) workspace with three
environments. Each installs the package in editable mode, so the commands
and `scripts/` run from any folder.

| Environment | What it adds | Example |
|---|---|---|
| `default` | Mantid and the scientific libraries | `pixi run nrti-segment --help` |
| `ml` | PyTorch (CPU) and safetensors, for the CNN | `pixi run -e ml nrti-train-cnn ...` |
| `docs` | Sphinx, to build this site | `pixi run -e docs docs` |

## Tests

```bash
pixi run python -m unittest discover -s tests          # without the CNN
pixi run -e ml python -m unittest discover -s tests    # everything
```

The tests that need PyTorch are skipped in the default environment. Some
tests read the ENDF database, which is found or downloaded as described in
[Getting started](getting_started.md#where-the-endf-database-is).

## The documentation

```bash
pixi run -e docs docs
```

builds this site into `docs/_build/html/`, with warnings treated as errors.
The API pages are generated from the docstrings. The docs workflow builds
it on every push and pull request, and publishes it to GitHub Pages from
`main`.

## Building and releasing the package

The `[package]` section of `pixi.toml` builds `nrti-analysis` as one noarch
conda package that runs on every platform:

```bash
pixi publish --path . --target-dir dist           # just the .conda file
pixi publish --path . --to path/to/local-channel  # an indexed channel to install from
```

It depends on `mantid` (not `mantidworkbench`) and the scientific
libraries. The CNN's PyTorch and safetensors cannot be declared as
optional, so they are installed separately.

The conda package workflow tests and builds the package on every push and
pull request, and checks that it installs and runs in a fresh environment.
To release:

1. Change the version in both `pixi.toml` and
   `src/nrti_analysis/__init__.py`.
2. Push a tag `vX.Y.Z` that matches it. The workflow uploads the package
   to the `main` label of the `mantid` channel.

Running the workflow by hand with a label (for example `dev`) uploads to
that label instead, installed with `-c mantid/label/dev`. The upload needs
an anaconda.org API token, stored as the repository secret
`ANACONDA_API_KEY`.

## Adding an instrument

An instrument is an {class}`~nrti_analysis.instrument.Instrument` in
`src/nrti_analysis/instrument.py`, added to `INSTRUMENTS`. It needs:

- **`mantid_name`:** the instrument's name in its Mantid files, by which a
  run is recognised.
- **`source_distance` and `detector_distance`:** the geometry its runs are
  converted to energy with, used when a run's file has none.
- **`detector_width`, `moderator_pulse` and `time_bin`:** the resolution: a
  constant relative width, a spread of times of flight, and the raw
  time-of-flight bin width (0 when the runs' energy bins are their only
  binning). Measure the first two with `scripts/measure_resolution.py` from
  standards with many sharp, isolated dips, such as gold, tantalum, indium
  and mercury.
- **`detector_bank`:** the Mantid component whose pixels make the image.
- **`flux`:** an empty-beam run of the instrument (an `.npz` of `x_bins`
  and `counts`), used where a run has no empty run of its own.
- **`frame_range`** (cameras that save one image per time frame): the span
  of time the frames cover. A run's frame width is this over its number of
  frames, and replaces `time_bin` for that run.

Runs from Mantid files of that instrument then use it automatically. The
segmentation defaults were chosen on 128 × 128 pixel images; check them on
the new detector's data, especially `pool`, `smoothing` and
`min_region_pixels`. A CNN must be trained for the new instrument's
resolution.

## The candidate table

`src/nrti_analysis/analysis/visible_cross_sections.npz` holds the
cross-section of every element as the instrument sees it, which the
[candidate elements](methods/calibration.md#candidate-elements) are looked
up in. Rebuild it when the ENDF library or the instrument model changes
(about 12 minutes):

```bash
pixi run python scripts/build_visibility_table.py
```

## Training the CNN

`nrti-train-cnn` ({mod}`~nrti_analysis.analysis.training`) trains a network
for a run's bins (see [Training a network](methods/cnn.md#training-a-network)).
`scripts/train_cnn.py` is its research counterpart: it trains on the grid of
the dictionary of measured standards, with their brightness, and scores the
network on those standards against a linear baseline:

```bash
pixi run -e ml python scripts/train_cnn.py \
    --dictionary dictionary_all_elements.npz --model cnn.safetensors
```

The main options:

| Option | What it does |
|---|---|
| `--unmeasured Gd Ta ...` | Adds elements that have no measured standard, from ENDF alone |
| `--max-elements 2` (or `--multilabel`) | One yes/no output per element, trained on mixtures of up to that many |
| `--ensemble N` | Trains N networks and averages them |
| `--augment` | Varies the energy scale, resolution and baseline of the training spectra |
| `--count-range LOW HIGH` | The counts per bin of the training spectra |
| `--features ratio\|depth` | Whether the network reads $T$ or $-\ln T$, relative to the median |

Run it with `--help` for the rest. To store thresholds with a network the
script saved, set them with
{func}`~nrti_analysis.analysis.training.calibrate_thresholds` and use
`scripts/convert_model.py --thresholds`.

To ship a network with the package, put it in `src/nrti_analysis/models/`
as `<name>.safetensors`. It is then loaded by name, for example
`cnn_model="default"`.

What was tried and how well it worked is in the
[CNN training notes](notes/cnn_training.md).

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
[`configs/example_training_data.yaml`](../configs/example_training_data.yaml).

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

:::{note}
The sample-detector distance is a **global** setting, given in `defaults`
or with `--l2` / `--l2-values`. A workspace may not override it, because a
mixed region can take parts from several workspaces and they all have to
share the same energy axis.
:::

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

:::{note}
The sample-detector distance is a global setting, so every workspace is
converted at the same L2 values and the parts of a mixture always share the
same energy axis.
:::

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
