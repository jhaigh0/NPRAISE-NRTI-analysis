# Generating synthetic spectra from the ENDF cross-sections

`src/nrti_analysis/analysis/synthesize.py` builds spectra from theory rather than
from the instrument. The cross-section of an element comes from the ENDF
database, is broadened with the resolution model, and is turned into a
spectrum with the transmission law `T = exp(-N σ)`, Poisson noise and the
brightness of the measured standard of that element.

This is what makes it possible to train a classifier without a measured
sample of every composition. See
[the synthetic data notes](synthetic_data.md) for the details.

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
