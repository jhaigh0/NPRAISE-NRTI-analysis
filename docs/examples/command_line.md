# From the command line

The analysis can also be run without writing any Python, in two commands:
`nrti-segment` finds the sections and saves them, and `nrti-classify`
identifies their elements. This example uses the same run as
[Analysing a run](python.md).

## Segmenting

```bash
nrti-segment --sample sample.nxs --empty empty.nxs --output regions.npz --plot regions.png
```

```text
exposure of the sample run relative to the empty run: 1.0038
2 signal directions (eigenvalues [100.88, 4.01, 3.54], noise edge 3.67)
region 0: 1558 pixels
region 1: 579 pixels
region 2: 79 pixels
...
```

`regions.npz` holds the regions, their spectra and the section map, and
`regions.png` is the figure shown in [Analysing a run](python.md#the-figure).

## Identifying the elements

```bash
nrti-classify --segmentation regions.npz --calibrate --fit --output results.json
```

```text
regions.npz
  energies divided by 1.0378 (flight path 23.000 m)
  section 0 (1558 px) [looks like 0.93 x section 1 + 0.08 x section 2]
    fit: Ta(165996) (reduced chi2 139.7 -> 5.1)
  section 1 (579 px) [looks like 0.91 x section 0 + 0.09 x section 2]
    fit: Ta(58016) (reduced chi2 49.2 -> 2.1)
  section 2 (79 px)
    fit: Ta(14571) Gd(698) (reduced chi2 13.4 -> 1.0)

wrote results.json
```

`--calibrate` finds the true flight path first, and `--fit` identifies the
elements by the fit. Add `--cnn-model cnn.safetensors` to use the CNN as
well; `nrti-train-cnn` trains one for the run's bins (see
[Training a network](../methods/cnn.md#training-a-network)). Several segmentations can be given at once, and each run is
calibrated on its own.

`results.json` holds what was found for each section:

```text
{
  "regions.npz": [
    {
      "region": 0,
      "pixels": 1558,
      "open_beam": false,
      "mix_of": {"1": 0.933, "2": 0.082},
      "fit": {
        "elements": ["Ta"],
        "tentative": [],
        ...
      }
    },
    ...
  ]
}
```

Run either command with `--help` for all of its options.
