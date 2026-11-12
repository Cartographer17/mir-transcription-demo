# Neural models beyond Basic Pitch

Date of these attempts: 2026-11-12. Machine: the development VM (Ubuntu 24.04, 4 vCPU, no GPU). The project `.venv` was not modified.

MT3 produced transcriptions. They are cached under `outputs/metrics/neural_models/mt3/`. That does not mean the presentation laptop can run MT3 live: the checkpoint shards and the isolated environment are not in the git checkout, and `./start.sh` does not load them.

Onsets and Frames produced piano MIDI on a later Python 3.8 attempt. Those files are cached under `outputs/metrics/neural_models/onsets_and_frames/`. `./start.sh` does not load that checkpoint, and the Python 3.8 environment is not in the repository. The presentation laptop has not been shown to run it live.

Published paper numbers are not local results.

## Onsets and Frames — failed on 3.12 and 3.10, then ran on 3.8

Target: Magenta's official piano checkpoint and the `onsets_frames_transcription_transcribe` entry point from `magenta` 2.1.4 (Hawthorne et al., ISMIR 2018; MAESTRO checkpoint). Config flag: `onsets_frames`. This is not MT3 and not Kong et al.

The checkpoint was downloaded before any of the installs succeeded:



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

Those two installs produced no MIDI.

A third environment did. `uv` Python 3.8.20 at `/tmp/oaf38`, `magenta==2.1.4` installed with `--no-deps` after its dependency set, `python-rtmidi` skipped. The dependency install pulled `numba` 0.58, which refused `numpy` 1.21 and, after a numpy bump, removed `numba.decorators`. Librosa 0.7.2 still imports that module. A two-line alias at `numba/decorators.py` re-exports `numba.core.decorators.jit`. That alias is in the temporary environment only. It is not a different transcription model.

The official script then wrote MIDI for the twelve piano clips (A1–A3, B1–B3, and the A1 and B1 noise copies). C1 and C2 were not run. This checkpoint is a piano model. Outputs: `outputs/metrics/neural_models/onsets_and_frames/`. Zip SHA-256 `336c6e442328b387851afca54e0b1145bbe55041021464b7881d3e0b1e61d030`. Checkpoint index SHA-256 `613f3971f8b184184827e3c5a2fb65e541da9af71197a88cc08c7c2f74aab61c`.

Scores use the same `note_metrics` function as Basic Pitch. Clean A1 note F1 is 1.000 with and without offsets. Mean absolute onset error on that file is 0.019 s. The script resamples to 16 kHz. No extra time shift was applied. The 0.019 s error is inside the 50 ms onset tolerance. Process wall time for all twelve clips, one process, was 20.922 s. That includes imports. Each clip's `start_to_written_s` also includes a checkpoint restore, because the official script calls `estimator.predict` once per file. `restore_to_written_s` starts at the "Restoring parameters" log line and is about 0.4–0.7 s. Those are VM times. They are not laptop times, and they are not a live `./start.sh` path.

A1 at 0 dB is note F1 0.556 with and without offsets, 39 estimated notes against 15 reference notes, and 0 drum events. This model does not have MT3's drum channel. Do not describe those extra notes as drums.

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

Pitched-note F1 uses `mir_eval.transcription` and ignores program. Drum hits are counted and left out of that F1, because the reference has no drums. On noisy clips MT3 emits many drum hits (66 on A1 at 0 dB) while the pitched-note F1 stays high. Read those two numbers together. Program-aware F1 is the same match rule micro-averaged inside each General MIDI program. That score is only reported because this model writes programs.

Clean A1, A2, A3, B1, and B3 pitched-note F1 is 1.000 with and without offsets, and those files have 0 drum hits. Clean B2 is 1.000 without offsets and 0.933 with offsets. Clean C1 is 0.609 either way. Clean C2 is 0.923 without offsets and 0.808 with offsets; program-aware F1 is 0.654 without offsets. Per-clip rows, including 20/10/0 dB and the drum count on the same row, are in `scores.csv`. Predict times on this VM were about 1.0–5.1 s per clip. Checkpoint restore in that process was 0.863 s, after imports. Those are inference times, not model-load times, and they are VM times.

## Same score, or not

Checked against `mir_demo/metrics.py`, `mir_demo/comparisons.py`, `mir_demo/nmf_decompose.py`, and `scripts/score_mt3.py`. No `scores_v2` file was written. The existing MT3 `scores.csv` already excludes drums and already records the count. Rewriting it would not change the pitched F1.

| Question | What is shared | What is not |
| --- | --- | --- |
| Reference | The note list in `data/manifest.json` for that clip. MIDI times were not edited after the 48-sample synthesis trim. | — |
| Note F1 function | `note_metrics`, which calls `mir_eval.transcription.precision_recall_f1_overlap`. Onset 50 ms, pitch 50 cents. With offsets: `max(20% of the reference duration, 50 ms)`. Without offsets: `offset_ratio=None`. | Program-aware F1 is an extra micro-average of `match_notes` inside each program. It is a separate column. |
| Onset merge | The 30 ms merge is only in the onset-detection comparison. | It is not applied before note F1 for the pipeline, Basic Pitch, the NMF decoder, or MT3. |
| Time alignment | Every method reads the same trimmed WAV. The trim is 48 samples at 22,050 Hz, 2.177 ms, chosen from the synthesis latency check. No later method adds another shift. | MT3 resamples that WAV to 16 kHz. Clean A1's mean absolute onset error after that resample is 0.0006 s. Onsets and Frames also resamples to 16 kHz, inside note-seq. Clean A1's mean absolute onset error there is 0.019 s. Both are inside the 50 ms window, so no extra latency correction was applied to either MIDI file. |
| Minimum length | — | Basic Pitch drops notes shorter than 127.70 ms inside its own decoder. The pYIN+flux pipeline and the naive NMF decoder drop notes shorter than 50 ms. MT3 and Onsets and Frames were not filtered. One MT3 pitched note in the whole corpus is under 50 ms: C2, pitch 69, program 73, duration 0.041 s. Leaving it in is the recorded score. |
| Drums | Other methods in this repo do not emit a drum channel. | MT3 does. Those events are counted in `n_drum_notes` and are not notes in the F1. A1 at 0 dB is pitched F1 0.938 with 66 drum events. |

## What the extra programs are

General MIDI program numbers here are zero-based, the same numbering PrettyMIDI uses.

**C1, piano plus acoustic bass.** The reference is program 0 (acoustic grand piano) and program 32 (acoustic bass). The bass pitches are C2, F2, G2, C2 (MIDI 36, 41, 43, 36) at 0, 1, 2, and 3 seconds. MT3's clean file has no drum hits. It misses the opening piano E4 and the opening bass C2. From 0.5 s the piano pitches match. The bass estimates are one octave higher than written: F3 instead of F2, G3 instead of G2, and C3 instead of the last C2. Three of those use program 33, electric bass (finger), the next bass program in the General MIDI list, not program 32. The last C3 is also written a second time on program 32, so the program is right and the octave is still wrong. Those four octave-high estimates are the "4 octave-heuristic estimates." The heuristic is descriptive: an estimate within 50 ms of a reference onset and 12 or 24 semitones away. It is not a mir_eval match.

**C2, flute plus piano.** The reference is program 0 and program 73 (flute). MT3 also writes program 66, tenor sax, on seven notes whose pitches sit on the flute line (C5, A4, F4, B4, then later G4, E4, C4). They can count as a pitch match in the instrument-agnostic F1. They fail the program-aware F1, because tenor sax is neither flute nor piano. That is why clean C2 is 0.923 without offsets when the program is ignored and 0.654 when it is required. The file has 0 drum hits. One flute-labeled note lasts 0.041 s.
