# nrti-analysis

Identify the elements in neutron resonance transmission imaging (NRTI) data.

The data is an image in which every pixel holds a transmission spectrum.
Elements absorb neutrons at their own resonance energies, so the dips in a
spectrum say which elements the beam passed through. `nrti-analysis` splits
the image into sections with distinct spectra and attempts to identify the
elements of each section, in two independent ways: a convolutional network
(the CNN) and a fit of the ENDF cross-sections of every element that could
be seen in the run's energy range.

**Documentation:** https://jhaigh0.github.io/NPRAISE-NRTI-analysis/

## Installing

```bash
conda install -c conda-forge -c mantid nrti-analysis
```

The CNN also needs `pytorch-cpu` and `safetensors` from conda-forge. The
ENDF database the calibration and the fit use is downloaded the first time
it is needed.

## Using it

```python
from nrti_analysis import NRTIAnalysis

result = NRTIAnalysis(
    sample="sample.nxs",
    empty="empty.nxs",
    calibrate=True,   # find the true flight path first
    fit=True,         # identify the elements by the fit
).run()

print(result.summary())
result.plot("regions.png")
```

or from the command line:

```bash
nrti-segment --sample sample.nxs --empty empty.nxs --output regions.npz
nrti-classify --segmentation regions.npz --calibrate --fit
```

## Developing

The repository is a [pixi](https://pixi.sh) workspace:

```bash
pixi run python -m unittest discover -s tests   # the tests
pixi run -e docs docs                           # the documentation
```

See [Developing](https://jhaigh0.github.io/NPRAISE-NRTI-analysis/developing.html)
for the environments, releasing, and training the CNN.
