# Basic Pitch checkpoint

`nmp.onnx` is the ONNX serialization of the ICASSP 2022 Basic Pitch model
shipped inside the `basic-pitch` 0.4.0 wheel at
`basic_pitch/saved_models/icassp_2022/nmp.onnx`.

SHA-256: `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`

The file is loaded with `onnxruntime` through `basic_pitch.inference.predict`.
It is not a reimplementation of the network. The package is Apache-2.0
(Copyright 2022 Spotify AB). Python 3.12 has no wheel for the TensorFlow
version that package requires (`tensorflow<2.15.1`), so the TensorFlow
SavedModel in the same wheel is not used.

`setup.sh` checks this hash and does not download a replacement.
