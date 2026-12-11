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

To use a copy that is already on the machine, set `NRTI_ENDF_DIR` to its
folder. See {mod}`~nrti_analysis.endf_data.download` for where it is looked
for.

## Next steps

- [Analysing a run](examples/python.md): the whole analysis in a few lines
  of Python.
- [Running the steps one at a time](examples/steps.md): segmenting once and
  trying each way of identifying the elements.
- [From the command line](examples/command_line.md): the same with
  `nrti-segment` and `nrti-classify`.
