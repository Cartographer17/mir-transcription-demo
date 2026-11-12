# Neural models beyond Basic Pitch

Date of these attempts: 2026-11-12. Machine: the same development VM as the baseline (Ubuntu 24.04, Python 3.12.3 on the system, 4 vCPU, no GPU). The main project `.venv` was not modified. Nothing was written under `outputs/metrics/neural_models/` because neither model produced a transcription.

Published paper numbers are not local results.

## Onsets and Frames — did not run

Target: Magenta's official piano checkpoint and the `onsets_frames_transcription_transcribe` entry point from `magenta` 2.1.4 (Hawthorne et al., ISMIR 2018; MAESTRO checkpoint).

Checkpoint downloaded, then not used, because the code that loads it did not install:

- URL: `https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/maestro_checkpoint.zip`
- Size: 263,865,474 bytes
- Contents: `train/model.ckpt.data-00000-of-00001`, `model.ckpt.meta`, `model.ckpt.index`, `checkpoint`
- This is a TensorFlow estimator checkpoint, not an ONNX file.

Environment, isolated from `.venv`:

```text
uv venv /tmp/oaf-venv --python 3.10.22
/tmp/oaf-venv/bin/python -m pip install "magenta==2.1.4"
```

`magenta==2.1.4` pins `tensorflow==2.9.1`, `numpy==1.21.6`, `numba==0.49.1`, and `python-rtmidi==1.1.2`. The install failed while building wheels:

```text
ERROR: Failed building wheel for numba
TypeError: Compiler.__init__() takes from 1 to 3 positional arguments but 4 were given

ERROR: Failed building wheel for python-rtmidi

ERROR: Failed building wheel for llvmlite
TypeError: Popen.__init__() got an unexpected keyword argument 'dry_run'

Failed to build numba python-rtmidi llvmlite
```

An earlier attempt on Python 3.12 (`pip install magenta==2.1.4`) failed earlier, while preparing metadata for `numba`, with `ModuleNotFoundError: No module named 'numpy.distutils'`.

Jong Wook Kim's PyTorch reimplementation (`github.com/jongwook/onsets-and-frames`) was inspected. Its README trains a new checkpoint on MAESTRO. The GitHub releases list is empty, so there is no published weight file to run. That code was not executed, and it would not have been Magenta's checkpoint even if a weight file had been present.

No MIDI and no metrics were saved under the name Onsets and Frames.

## MT3 — ran, on CPU, in an isolated environment

This is the official `mt3` checkpoint from the Magenta Colab, not Onsets and Frames and not the `ismir2021` piano-only checkpoint.

| Item | Value |
| --- | --- |
| Code | `git clone --depth 1 https://github.com/magenta/mt3`, commit `7ecf19d75f5d5863ef46c5b47aceba0ab3bcbff9` |
| Install | `/tmp/mt3-312` (Python 3.12.3), `pip install "jax[cpu]" tensorboard -e /tmp/mt3-src` |
| Versions | jax 0.12.0.1, tensorflow 2.21.0, note-seq 0.0.5, t5x package version 0.0.0, t5x git commit from the install log `2045b332cf19887885a74ef1bd6b2adb2a7ca634` |
| Device | `CpuDevice(id=0)`. CUDA init failed and was not used |
| Checkpoint | `https://storage.googleapis.com/mt3/checkpoints/mt3/`, 295 files, 171,589,452 bytes |
| Checkpoint index SHA-256 | `1a5ef8eddadfb4065840ed8e9c167b3856bd0a31218214b51fc69ea7593678b5` |
| Audio | librosa resample to 16,000 Hz, mono, as in the Colab |
| Model load | 0.863 s for checkpoint restore in the batch process, after imports |
| Outputs | `outputs/metrics/neural_models/mt3/` |

A first install on Python 3.10.22 failed before any transcription:

```text
ERROR: Package 'flax' requires a different Python: 3.10.22 not in '>=3.12'
```

`setup.py` installs Flax from git `main`, which now requires Python 3.12. The 3.12 environment above is the one that ran.

Pitched-note F1 uses `mir_eval.transcription` and ignores program. Drum hits are counted and left out of that F1, because the reference has no drums. On noisy clips MT3 emits many drum hits (66 on A1 at 0 dB) while the pitched-note F1 stays high. Program-aware F1 is the same match rule micro-averaged inside each General MIDI program. That score is only reported because this model writes programs.

Clean A1, A2, A3, B1, and B3 pitched-note F1 is 1.000 with and without offsets. Clean B2 is 1.000 without offsets and 0.933 with offsets. Clean C1 is 0.609 either way (programs 0, 32, and an extra 33; 4 octave-heuristic estimates). Clean C2 is 0.923 without offsets and 0.808 with offsets; program-aware F1 is 0.654 without offsets because program 66 is not the reference flute (73) or piano (0). Per-clip rows, including 20/10/0 dB, are in `scores.csv`. Predict times on this VM were about 1.0–5.1 s per clip.
