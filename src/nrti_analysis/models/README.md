# Shipped networks

The trained networks in this folder are installed with the package and
loaded by name: `cnn_model="default"` in `NRTIAnalysis`,
`--cnn-model default` in `nrti-classify`, or `load_model("default")`
loads `default.safetensors`.

To ship a network, save it with `save_model` (or convert an older `.pt`
checkpoint with `scripts/convert_model.py`, storing its thresholds with
`--thresholds`) and put it here as `<name>.safetensors`.

`default.safetensors` is an ensemble of 3 template networks for 40
elements (Ag, As, Au, Br, Cd, Co, Cs, Cu, Dy, Er, Eu, Fe, Gd, Hf, Hg, I,
In, Ir, La, Lu, Mn, Mo, Nb, Nd, Ni, Os, Pd, Pt, Re, Rh, Sb, Sm, Sn, Ta, Tl,
Tm, W, Yb, Zn, Zr), trained with `train_network` at its default settings
for the nGEM instrument, on 1246 bins from 1 to 500 eV, with thresholds at
a 2 % false-positive rate.
