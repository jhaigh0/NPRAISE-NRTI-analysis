# Analysing a run

This example analyses a run of a tantalum foil with a small piece of
gadolinium on it. It needs the sample run and the empty run (the beam with
no sample), each as an energy-binned `.nxs` file.

```python
from nrti_analysis import NRTIAnalysis

analysis = NRTIAnalysis(
    sample="sample.nxs",
    empty="empty.nxs",
    calibrate=True,   # find the true flight path first
    fit=True,         # identify the elements by the fit
)
result = analysis.run()
```

This takes about a minute. Most of it is the calibration, which works out
the ENDF transmission of every candidate element on the run's energy bins.

## What was found

```python
print(result)
```

```text
<AnalysisResult: 3 sections ['fit Ta', 'fit Ta', 'fit Ta+Gd']>
```

{meth}`~nrti_analysis.AnalysisResult.summary` gives the details:

```python
print(result.summary())
```

```text
2 signal directions (eigenvalues [100.88, 4.01, 3.54], noise edge 3.67)
region 0: 1558 pixels
region 1: 579 pixels
region 2: 79 pixels
merged cluster 4 into 0 (chi2/dof 1.05)
cluster 1 is a boundary, a mix of clusters [2, 3] (chi2/dof 1.03)
716 boundary pixels left out
region 0 looks like 0.93 x region 1 + 0.08 x region 2 (chi2/dof 1.14); kept as a section
region 1 looks like 0.91 x region 0 + 0.09 x region 2 (chi2/dof 1.04); kept as a section
sections, as groups of regions: [[0, 1], [2]]
section map, pixels per section: {0: 2360, 1: 946, 2: 128}, mixed: 59
median pixel chi2/dof: 1.03
energies divided by 1.0378 (flight path 22.999 m)

  section 0 (1558 px) [looks like 0.93 x section 1 + 0.08 x section 2]
    fit: Ta(165996) (reduced chi2 139.7 -> 5.1)
  section 1 (579 px) [looks like 0.91 x section 0 + 0.09 x section 2]
    fit: Ta(58016) (reduced chi2 49.2 -> 2.1)
  section 2 (79 px)
    fit: Ta(14571) Gd(698) (reduced chi2 13.4 -> 1.0)
```

Reading it from the top:

- **The segmentation.** Two directions in the data rise above the noise
  edge, and the image splits into three regions. A ring of pixels where
  two regions meet is set aside as a boundary.
- **The calibration.** The energies were off by 3.8 %: the run was
  converted with the wrong flight path, and the true one is 23.00 m.
- **The elements.** Sections 0 and 1 are tantalum, and section 2 is
  tantalum and gadolinium: the gadolinium on the foil. The number after
  each element is how much it lowered $\chi^2$. The reduced $\chi^2$ falls
  to near 1 when the fit explains the spectrum.

Sections 0 and 1 are both tantalum, but their spectra differ by more than
the noise allows, so they are kept apart.

## The figure

```python
result.plot("regions.png")
```

![The regions, the section of each pixel, the spectra of the regions, and the share of each section in each pixel](regions.png)

The top row shows the regions (boundaries grey), the section of each pixel
at full resolution, and the summed spectrum of each region. The bottom row
shows how much of each section is in each pixel.

## Using the results

```python
for section in result.sections:
    print(section["region"], section["pixels"], section["fit"].elements)
```

```text
0 1558 ['Ta']
1 579 ['Ta']
2 79 ['Ta', 'Gd']
```

The section of each pixel is in `result.section_map`, and the spectrum of
a section is `result.spectrum(section)`, on the energies
`result.energies`, in eV.

To keep the results:

```python
result.save("regions.npz")         # the segmentation, for nrti-classify
result.save_json("results.json")   # the settings and the elements found
```

## In Mantid Workbench

The same code runs in Workbench's script window. `sample` and `empty` can
be workspaces, or the names of workspaces, instead of files. A run that is
already divided by its empty run is given as `normalised=` instead.
