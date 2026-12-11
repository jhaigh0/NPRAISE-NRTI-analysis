# Running the steps one at a time

{meth}`~nrti_analysis.NRTIAnalysis.run` runs every step in one go. Each
step is also a method of its own that takes the result of the one before
it and returns a new result. The image can then be segmented once, and
each way of identifying the elements tried on the same sections.

This example uses the same run as [Analysing a run](python.md), and a
trained network, `cnn.safetensors`.

```python
from nrti_analysis import NRTIAnalysis

analysis = NRTIAnalysis(
    sample="sample.nxs",
    empty="empty.nxs",
    cnn_model="cnn.safetensors",
)

sections = analysis.segment()                    # about 15 s
sections = analysis.calibrate_energy(sections)   # about 50 s
print(sections.flight_path)
```

```text
22.998978966996464
```

## Identifying the elements

With the CNN:

```python
by_cnn = analysis.classify_cnn(sections)
print(by_cnn)
```

```text
<AnalysisResult: 3 sections ['cnn Ta', 'cnn Ta', 'cnn Gd+Ta']>
```

and with the fit, which takes a few seconds now that the calibration has
worked out the templates:

```python
by_fit = analysis.classify_fit(sections)
print(by_fit)
```

```text
<AnalysisResult: 3 sections ['fit Ta', 'fit Ta', 'fit Ta+Gd']>
```

The two agree. The CNN's part of the summary gives the probability of each
element, with its spread over the networks of the model:

```python
print(by_cnn.summary())
```

```text
...
  section 0 (1558 px) [looks like 0.93 x section 1 + 0.08 x section 2]
    CNN: Ta (Ta 0.80±0.10, In 0.16±0.10, Cu 0.12±0.04)
  section 1 (579 px) [looks like 0.91 x section 0 + 0.09 x section 2]
    CNN: Ta (Ta 0.79±0.10, In 0.15±0.09, Cu 0.13±0.04)
  section 2 (79 px)
    CNN: Gd+Ta (Ta 0.78±0.14, Gd 0.53±0.07, Mn 0.13±0.04)
    CNN, layer on top of section 1 (k 1.08, explains 93%, dip 12 sigma): Gd+Hg (Gd 0.68±0.06, Mn 0.15±0.07, Hg 0.15±0.08)
```

Section 2 is section 1 with a layer on top, so the CNN also classifies the
layer on its own: gadolinium. Hg passes its threshold only just, at 0.15,
so it is not to be trusted. The CNN only knows the elements it was trained
on; the fit tries every element that could be seen in the run.

## Changing a setting

{meth}`~nrti_analysis.NRTIAnalysis.with_settings` makes a copy of the
analysis with other settings, so a step can be rerun without repeating the
ones before it. For example, to make the fit stricter about adding an
element:

```python
strict = analysis.with_settings(fit_sigma=10.0).classify_fit(sections)
```

The copy reuses the network and the ENDF templates already loaded, so only
the step itself is rerun. The settings of each method start with its name
(`cnn_threshold`, `fit_sigma`, ...), and all of them are listed under
{class}`~nrti_analysis.NRTIAnalysis`.

## Both answers in one result

Each method keeps the other's answers, so running one on the other's result
gives both:

```python
both = analysis.classify_fit(by_cnn)
print(both.summary())   # a CNN line and a fit line for each section
```

{meth}`~nrti_analysis.NRTIAnalysis.calibrate_energy` changes the energy
axis, so it clears both answers: run it first.
