# nrti-analysis

Identify the elements in neutron resonance transmission imaging (NRTI) data.

The data is an image in which every pixel holds a transmission spectrum.
Elements absorb neutrons at their own resonance energies, so the dips in a
spectrum say which elements the beam passed through. `nrti-analysis` splits
the image into sections with distinct spectra and attempts to identify the elements of
each section, in two independent ways: a convolutional network (the CNN) and
a fit of the ENDF cross-sections of every element that could be seen in the
run's energy range.

```python
from nrti_analysis import NRTIAnalysis

result = NRTIAnalysis(sample="sample.nxs", empty="empty.nxs", fit=True).run()
print(result.summary())
```

See [Getting started](getting_started.md) to install it, and the worked
examples for what it finds.

```{toctree}
:maxdepth: 1
:caption: Using it

getting_started
examples/python
examples/steps
examples/command_line
```

```{toctree}
:maxdepth: 1
:caption: How it works

overview
methods/segmentation
methods/calibration
methods/fit
methods/cnn
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
developing
```

```{toctree}
:maxdepth: 1
:caption: Research notes

notes/index
notes/segmentation
notes/dictionary
notes/endf_database
notes/fitting_endf
notes/fit_endf
notes/synthetic
notes/synthetic_data
notes/cnn_training
notes/element_search
```
