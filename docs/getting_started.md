# Getting started

## Installing

`nrti-analysis` is a conda package on the `mantid` channel. It needs
`conda-forge` too:

```bash
conda install -c conda-forge -c mantid nrti-analysis
```

or, in a pixi workspace:

```bash
pixi workspace channel add conda-forge mantid
pixi add nrti-analysis
```

The CNN also needs PyTorch and safetensors, which are not installed with
the package:

```bash
conda install -c conda-forge pytorch-cpu safetensors
```

## The ENDF database

The calibration and the fit read the ENDF/B-VIII.0 neutron library
(310 MB to download, 1.2 GB unpacked). It is downloaded the first time it
is needed, or ahead of time with:

```bash
nrti-download-endf
```

### Where the ENDF database is

The database is looked for in this order:

1. the folder in the `NRTI_ENDF_DIR` environment variable, for example a
   copy shared by everyone on a machine;
2. a folder named `ENDF...` in the current folder or one above it;
3. the user's data folder, where it is downloaded to.

When none has it, it is downloaded from the NNDC to the user's data folder,
and checked against a pinned SHA-256. Set `NRTI_ENDF_DOWNLOAD=0` to get an
error instead, for example on a machine without internet access.

### Data and cache folders

| Folder | Windows | Linux | Moved by |
|---|---|---|---|
| Data (the database) | `%LOCALAPPDATA%\nrti-analysis` | `~/.local/share/nrti-analysis` | `NRTI_DATA_DIR` |
| Cache | `%LOCALAPPDATA%\nrti-analysis\cache` | `~/.cache/nrti-analysis` | `NRTI_CACHE_DIR` |

The cache holds the ENDF templates and broadening matrices, which are slow
to make. It can be deleted at any time.

## Instruments

Most of what the analysis needs to know about the instrument comes from the
run itself:

- the energy bins, from the run;
- the shape of the flux, from the empty run;
- the flight path the energies were converted with, from the geometry in
  the run's file.

The rest, the parts of the energy resolution that belong to the detector
and the beamline, comes from a description of the instrument
({class}`~nrti_analysis.instrument.Instrument`). The instrument is
recognised from the run's file. For runs given as arrays, or to choose
another, name it:

```python
NRTIAnalysis(sample=counts, empty=empty_counts, x_bins=edges, instrument="ngem")
```

or `nrti-segment --instrument ngem`. The instruments known so far are
listed in {data}`~nrti_analysis.instrument.INSTRUMENTS`.

## Next steps

- [Analysing a run](examples/python.md): the whole analysis in a few lines
  of Python.
- [Running the steps one at a time](examples/steps.md): segmenting once and
  trying each way of identifying the elements.
- [From the command line](examples/command_line.md): the same with
  `nrti-segment` and `nrti-classify`.
