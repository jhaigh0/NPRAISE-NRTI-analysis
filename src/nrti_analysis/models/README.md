# Shipped networks

The trained networks in this folder are installed with the package and
loaded by name: `cnn_model="default"` in `NRTIAnalysis`,
`--cnn-model default` in `nrti-classify`, or `load_model("default")`
loads `default.safetensors`.

To ship a network, save it with `save_model` (or convert an older `.pt`
checkpoint with `scripts/convert_model.py`, storing its thresholds with
`--thresholds`) and put it here as `<name>.safetensors`.

No network is shipped yet.
