# Feasibility assessment

This file is the first-day install log. It is not the final status. MT3 and, later, Onsets and Frames were run on this VM. See `docs/NEURAL_MODELS.md`. Sentences below that say either model was not executed describe only this earlier attempt. Neither checkpoint is loaded by `./start.sh`.



Date of this assessment: 2026-11-12.

This note records what was actually installed and executed on the development VM before the classroom demo was built. It is not a claim about the presenter's System76 laptop. Every timing below was measured on the VM described here.

## Machine used for this assessment

| Item | Observed value |
| --- | --- |
| Role | Development VM standing in for a System76 laptop running Pop!_OS. Timings are VM timings, not laptop timings. |
| OS | Ubuntu 24.04.5 LTS (noble), kernel `6.12.113+` |
| CPU | 4 vCPU, `Intel(R) Xeon(R) Processor` (family 6, model 207), KVM guest, no GPU |
| RAM | `MemTotal` 16,387,328 kB (about 16 GB). `nvidia-smi` is not installed. `CUDA_VISIBLE_DEVICES` is unset. |
| Python | CPython 3.12.3, GCC 13.3.0 (`/usr/bin/python3`) |
| FluidSynth | 2.3.4, LGPL |
| Soundfont on this VM | `/usr/share/sounds/sf2/FluidR3_GM.sf2` from Ubuntu package `fluid-soundfont-gm` 3.1-5.3, 142 MB. Upstream author Frank Wen. The Debian copyright file quotes the upstream README: released under the MIT license. The file is too large to commit (GitHub file limit is 100 MB). Setup will install it with `apt` on Ubuntu/Pop!_OS and the rendered WAVs will be stored in the repo. |

Pop!_OS is Ubuntu-based, so the same `apt` packages (`python3-venv`, `fluidsynth`, `fluid-soundfont-gm`, `libsndfile1`) are the intended laptop setup. Python on the laptop must be 3.12 if it is to match this environment. A different Python minor version can change which wheels exist.

## What was installed successfully

A virtual environment at `.venv` (not committed) accepted these wheels on Python 3.12.3:

| Package | Version |
| --- | --- |
| numpy | 2.2.6 |
| scipy | 1.18.1 |
| librosa | 0.11.0 |
| scikit-learn | 1.9.1 |
| pretty_midi | 0.2.11.post0 |
| mido | 1.3.3 |
| mir_eval | 0.8.2 |
| matplotlib | 3.11.2 |
| soundfile | 0.14.0 |
| streamlit | 1.67.0 |
| pandas | 3.1.1 |
| pytest | 9.2.0 |
| onnxruntime | 1.31.1 |
| resampy | 0.4.2 |
| basic-pitch | 0.4.0, installed with `--no-deps` |
| setuptools | 70.3.0 (pinned; newer setuptools drops `pkg_resources`, which resampy 0.4.2 still imports) |

`pip install basic-pitch==0.4.0` **without** `--no-deps` fails on this interpreter:

```text
ERROR: Could not find a version that satisfies the requirement
tensorflow<2.15.1,>=2.4.1 (from basic-pitch)
(from versions: 2.16.0rc0, ...)
```

TensorFlow 2.15 and earlier have no Python 3.12 wheels. The published `basic-pitch` 0.4.0 package therefore cannot use its TensorFlow SavedModel on this interpreter. The same wheel ships the official ONNX conversion of that SavedModel at `basic_pitch/saved_models/icassp_2022/nmp.onnx` (230,444 bytes, SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`). Spotify's loader uses ONNX Runtime when that file is passed explicitly and `onnxruntime` is installed. That is the ICASSP 2022 checkpoint in another serialization, not a reimplementation.

Importing `basic_pitch` on this machine prints warnings that CoreML, TFLite, and TensorFlow are absent. Those warnings are expected. Inference below forced the ONNX file.

## Basic Pitch smoke test (executed)

Signal: 2.00 s pure sinusoid at 440 Hz, amplitude 0.2, sample rate 22,050 Hz, written to `/tmp/sine440.wav`. This is an illustrative probe, not a corpus score.

Command path: `basic_pitch.inference.Model` on `nmp.onnx`, then `basic_pitch.inference.predict` (package 0.4.0, onnxruntime 1.31.1, provider `CPUExecutionProvider`).

| Measurement | Value |
| --- | --- |
| Model load | 0.022 s |
| First `predict` call (includes ONNX Runtime initialization) | 9.688 s |
| Second `predict` call on the same loaded model | 0.021 s |
| Notes returned | 1 |
| Pitch | MIDI 69 (A4, 440 Hz) |
| Interval | 0.0232 s to 1.9853 s |
| Raw output shapes | note `(172, 88)`, onset `(172, 88)`, contour `(172, 264)` |

The recovered pitch is the correct MIDI note for 440 Hz. The first-call cost is runtime initialization in that same process, not a download: the ONNX file was already on disk inside the installed wheel. The second call in that same process was far below a second for a 2 s file. A later Streamlit process builds its own session. `scripts/warmup.py` does not leave this session running, so a successful warmup does not by itself make the first live Basic Pitch click fast. Cached outputs are the classroom path.

No model weights were downloaded during this call.

## FluidSynth smoke test (executed)

One MIDI note, Acoustic Grand Piano (program 0), MIDI pitch 60, velocity 80, start 1.0 s, end 2.0 s. Command:

```text
fluidsynth -ni -g 0.5 -r 22050 -F /tmp/sf-test/one.wav \
  /usr/share/sounds/sf2/FluidR3_GM.sf2 /tmp/sf-test/one.mid
```

| Measurement | Value |
| --- | --- |
| Exit code | 0 |
| WAV shape | `(101440, 2)`, stereo, float64, sample rate 22,050 Hz |
| Duration | 4.600 s (MIDI note-off at 2.0 s; the extra length is synthesizer tail, not a second note) |
| Peak abs sample | 0.074 |
| First 10 ms frame whose RMS exceeds 5% of the peak RMS | 1.00 s (matches the MIDI onset at this 10 ms granularity) |

The renderer is usable. The corpus will downmix to mono, record the exact FluidSynth settings (including whether reverb and chorus are disabled), and keep MIDI note times as the reference. Acoustic decay after note-off is not the reference offset.

## Onsets and Frames (not executed on this day)

The original system is the Magenta implementation (Hawthorne et al., ISMIR 2018), distributed in the `magenta` package.

Attempted on this VM, in a separate virtual environment (`/tmp/try-magenta`, Python 3.12.3):

```text
pip install magenta==2.1.4
```

The install did not finish. Pip resolved `magenta==2.1.4`, which pins an old stack including `librosa==0.7.2` and `dm-sonnet==2.0.0`. Building that stack failed while generating metadata for `numba`:

```text
ModuleNotFoundError: No module named 'numpy.distutils'
error: metadata-generation-failed
× Encountered error while generating package metadata.
╰─> numba
```

`numpy.distutils` was removed from NumPy. The pinned Magenta 2.1.4 release is not installable on this Python. There is no separate `onsets-and-frames` wheel on PyPI. The official checkpoints are consumed through that Magenta code (or through the Magenta Colab-era TensorFlow 1.x graphs), not through a small CPU runtime analogous to Basic Pitch's ONNX file.

Decision on this day: **do not integrate Onsets and Frames**. That decision was later reversed for a cached VM run of the official MAESTRO checkpoint on the piano clips only. Do not run Kong et al.'s "High-resolution Piano Transcription" (`piano-transcription-inference`) and label it Onsets and Frames. That is a different model. See `docs/NEURAL_MODELS.md`.

A Python 3.10 environment plus historical TensorFlow might still be able to run Magenta, but that is a second environment, it was not brought up here, and it is not something to debug on the morning of the talk. Phase 2 will not be allowed to destabilize Phase 1.

## MT3 (not executed on this day)

The official code is [magenta/mt3](https://github.com/magenta/mt3). Its README points users to a Colab notebook for transcription. The checkpoint is not a small ONNX file.

Observed on this VM:

- `pip index versions mt3` → no PyPI distribution.
- `pip index versions t5x` → no PyPI distribution.
- The current `setup.py` on `main` (fetched 2026-11-12) installs `mt3` only with git dependencies: `flax`, `note-seq`, `seqio`, and `t5x`, plus `tensorflow` and `tensorflow-datasets`.

That stack is a JAX / T5X research environment. It is not a CPU classroom install, and it downloads a checkpoint at inference time in the Colab path. This VM did not clone and build T5X. Doing so would compete with the Phase 1 environment for time and disk, and a successful build would still not meet "no downloads during the talk" unless the multi-gigabyte checkpoint were vendored and verified.

Decision on this day: **do not integrate MT3**. That decision was later reversed for a cached VM run only. The MIDI in `outputs/metrics/neural_models/mt3/` comes from the official checkpoint. It is not fake, and it is not a live laptop model. See `docs/NEURAL_MODELS.md`.

## What can be executed reliably for the talk

Phase 1, all local CPU, no presentation-time downloads:

1. Controlled corpus synthesized from reference MIDI with FluidR3_GM. More than one example in conditions A (monophonic), B (polyphonic piano), C (multi-instrument), and D (the same recordings plus white noise at documented SNRs).
2. Direct DFT, compared with `numpy.fft`, plus STFT magnitude spectrograms.
3. Frame-wise autocorrelation fundamental-frequency estimates.
4. YIN implemented from the difference function in de Cheveigné and Kawahara (2002), plus pYIN via `librosa.pyin` (librosa 0.11.0), which is their implementation of Mauch and Dixon (2014), not a re-derivation.
5. Half-wave-rectified spectral flux onset detection.
6. Nonnegative matrix factorization of a magnitude spectrogram (`sklearn.decomposition.NMF`), with relative Frobenius reconstruction error. Any note list produced from the factors will be labeled as this repository's naive decoder, not as a published NMF transcription system.
7. Spotify Basic Pitch 0.4.0 ONNX inference through `basic_pitch.inference.predict`, using the vendored official `nmp.onnx`.
8. `mir_eval` 0.8.2 scores, task by task, with the tolerances below.
9. A Streamlit app that plays examples, draws waveform / spectrum / spectrogram / piano rolls, and labels every view as live inference, cached genuine output, or an illustrative math example.

## Evaluation rules (so later numbers stay comparable)

These are the tolerances that will be used. They are the `mir_eval` 0.8.2 defaults unless noted.

| Task | Metric | Tolerance / definition |
| --- | --- | --- |
| Pitch | Raw pitch accuracy, raw chroma accuracy, overall accuracy | 50 cents (`mir_eval.melody`, `cent_tolerance=50`) |
| Pitch | Cents error | \(1200 \log_2(f_\mathrm{est}/f_\mathrm{ref})\) on frames where both reference and estimate are voiced. Report mean and median absolute error. |
| Pitch | Voicing | `mir_eval.melody.voicing_measures` (recall and false-alarm rate) and frame voicing accuracy. Unvoiced frames are rests in the reference MIDI. |
| Onset | Precision, recall, F1 | 50 ms window (`mir_eval.onset.f_measure(..., window=0.05)`) |
| Onset | Timing error | Absolute error of one-to-one matches inside that 50 ms window |
| Notes | Precision, recall, F1 with offsets | Onset 50 ms, pitch 50 cents, offset tolerance `max(0.2 * reference duration, 0.05 s)` (`offset_ratio=0.2`, `offset_min_tolerance=0.05`) |
| Notes | Precision, recall, F1 without offsets | Same onset and pitch tolerances, `offset_ratio=None` (supported by `mir_eval.transcription.match_notes`) |
| NMF | Reconstruction | Relative Frobenius norm \(\lVert V-WH\rVert_F / \lVert V\rVert_F\), plus sklearn's absolute `reconstruction_err_` |
| Runtime | Wall time | `time.perf_counter`. Model load reported separately from inference. Basic Pitch load is the ONNX session construction. |
| Memory | Optional | `tracemalloc` peak during the call. This is Python-traced allocation, not whole-process RSS. |

Pitch metrics will be computed on monophonic material only (condition A and the noisy copies of those monophonic files). Autocorrelation, YIN, and pYIN estimate one period per frame. Scoring them on chords would treat a different task as a failure of the method. Spectral flux will be scored as onset detection, not as transcription. Basic Pitch will be scored as note transcription on every condition. On monophonic files, a frame-level F0 derived from its notes may be compared with YIN, and it will be labeled as note-derived F0 rather than as a frame tracker. Instrument labels are in the reference MIDI. Basic Pitch does not emit a General MIDI program, so instrument-assignment accuracy will be reported as not applicable, not as zero.

Frame grid for the classical pitch and onset methods: sample rate 22,050 Hz, hop 220 samples (10.0 ms), window 2048 samples, Hann window, centered frames.

Nothing in the UI will collapse these into one accuracy number.

## Proposed architecture

```text
data/midi, data/audio, data/manifest.json     reference corpus
models/basic_pitch/nmp.onnx                   official ONNX checkpoint, vendored
mir_demo/                                     synthesis, DSP, Basic Pitch call, metrics
scripts/build_corpus.py                       MIDI + FluidSynth + noise
scripts/run_benchmarks.py                     writes outputs/ only from real runs
app.py                                        Streamlit UI over the corpus and outputs/
tests/                                        signals with known answers, app startup
docs/                                         methods, demo script, audit
setup.sh / start.sh                           one install path, one launch path
```

The app never downloads weights. If `nmp.onnx` or a cached JSON result is missing, the corresponding control shows an error and does not substitute a different algorithm.

Cached rows in the UI are files written by `scripts/run_benchmarks.py`. Live mode calls the same functions and shows a different banner. Illustrative mode uses constructed sinusoids and does not write benchmark rows.

## Minimum viable demonstration

1. Build the corpus and commit MIDI, WAV, and the manifest (sample rate, durations, FluidSynth flags, SNR formula, licenses).
2. Run every Phase 1 method on every example. Save MIDI or CSV outputs, metrics JSON, and figures.
3. Streamlit: example playback, waveform, spectrum, spectrogram, method choice, ground-truth and predicted piano rolls where a method produces notes, pitch and onset plots where those are the outputs, task-scoped metrics, side-by-side comparison, export of the current figure, and the three-way live / cached / illustrative label.
4. Pytest for DFT vs FFT, STFT peak of a sinusoid, autocorrelation and YIN on a sinusoid, spectral flux on a known burst, NMF error decreasing with rank, `mir_eval` wrappers on a perfect and a shifted prediction, SNR math, and Streamlit startup.
5. `docs/AUDIT.md` written after those runs, listing only methods that produced files.

## Risks before the talk

1. **Laptop timings will differ.** This VM has 4 vCPUs and no GPU. The first Basic Pitch call in a process took about 10 s; the second call in that same process took about 20 ms on a 2 s sine. The laptop may be slower. The talk path is the cached genuine results. Do not depend on a cold live Basic Pitch click in front of the room.
2. **Python version.** The TensorFlow SavedModel inside basic-pitch 0.4.0 cannot load on Python 3.12. The demo depends on the ONNX file plus onnxruntime. `setup.sh` must install `basic-pitch==0.4.0 --no-deps` and fail if the ONNX hash does not match.
3. **setuptools / resampy.** `setuptools` 70.3.0 is required so `pkg_resources` exists. A blind `pip install -U` will break pYIN and Basic Pitch's note decoder import (`resampy`).
4. **Soundfont size.** FluidR3_GM is MIT-licensed and 142 MB. It is installed by apt, not committed. If apt fails on the laptop, synthesis cannot be repeated, but committed WAVs still play. Do not swap in another soundfont without recomputing every metric.
5. **The talk path remains classical DSP plus Basic Pitch.** Onsets and Frames and MT3 were run later on the agent VM. Their cached scores are optional and are not loaded by `./start.sh`.
6. **Synthetic audio.** FluidSynth piano is not a microphone recording and not the MAESTRO test set. High scores here are not a real-world benchmark. The UI and the audit will say that.
7. **Acoustic vs MIDI timing.** Note-off in MIDI is not the end of the waveform. Offset F1 will move when the sustain tail or added noise confuses a decoder. That is a result, not a bug, and it is why both offset and no-offset note scores are reported.
8. **NMF note lists can look arbitrarily bad or arbitrarily good depending on the decoder.** Only reconstruction error is a property of NMF itself. The naive decoder will be named as ours.
9. **Memory.** Streamlit plus librosa and ONNX Runtime fit on this VM. A parallel import storm is unnecessary. `start.sh` should launch one process.
10. **Offline.** After `setup.sh`, `start.sh` must not call the network. Basic Pitch's default `predict` path does not download if the local ONNX path is passed. The benchmark script will not call `librosa.example` or `pooch` retrieval.

## What this assessment does not claim

- It does not claim Onsets and Frames or MT3 were run.
- It does not claim the 440 Hz probe is a transcription benchmark.
- It does not claim the VM timings will be reproduced on the System76 laptop.
- It does not claim FluidSynth output is equivalent to acoustic piano recordings.
