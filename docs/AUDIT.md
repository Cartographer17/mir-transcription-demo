# Audit

Date of the run: 2026-11-12. Every number in this file is from `outputs/metrics/results.json` and `outputs/metrics/results.csv`, produced by `python scripts/run_benchmarks.py` on the development VM. The full table is those files. This page does not add a second, hand-computed score.

## Machine

These timings are **not** the System76 Pop!_OS laptop. They are the VM that wrote the JSON.

| Item | Value |
| --- | --- |
| OS | Ubuntu 24.04, kernel 6.12.113+, platform string `Linux-6.12.113+-x86_64-with-glibc2.39` |
| CPU | 4 vCPU, `Intel(R) Xeon(R) Processor`, KVM, no GPU |
| RAM | MemTotal 16,387,328 kB |
| Python | 3.12.3 |
| Wall time of the whole benchmark | 61.8 s, including model load and figure writing |

Packages that actually executed: `basic-pitch` 0.4.0, `onnxruntime` 1.31.1, `librosa` 0.11.0, `mir_eval` 0.8.2, `scikit-learn` 1.9.1, `numpy` 2.2.6, `scipy` 1.18.1, `pretty_midi` 0.2.11.post0, FluidSynth 2.3.4.

## Corpus

17 files. Sample rate 22,050 Hz, mono float32. Clean files are peak-normalized to 0.8 after downmix. Noise is white Gaussian, scaled so that `10 log10(sum(clean²) / sum(noise²))` equals the target. The measured SNR in the manifest matches the target to numerical error because of that scaling. The mixture is not peak-normalized again. Seeds are `20261112 + crc32(example_id) % 100000`.

Soundfont: FluidR3_GM from `fluid-soundfont-gm` 3.1-5.3, MIT (Frank Wen), SHA-256 `74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0`. Gain 0.5, reverb off, chorus off. See `docs/licenses/FLUIDR3_GM.txt`.

Conditions: A monophonic piano (3 files), B polyphonic piano (3), C multi-instrument (2), D the noise copies of A1, B1, and C1 at 20, 10, and 0 dB (9). This is not MAESTRO, not a microphone, and not a basis for a general claim about transcription.

### Alignment

Isolated piano C4 notes, same synth settings, delay from the MIDI onset to the first sample above `1e-4` of the peak:

| MIDI onset | Measured delay |
| --- | --- |
| 0.0 s | 2.95 ms |
| 0.5 s | 2.18 ms |
| 1.0 s | 4.31 ms |

The trim is the minimum, rounded to samples: **48 samples, 2.177 ms**, removed from the start of every render. MIDI times are not edited. The spread that remains is about 2 ms, which `tests/test_alignment.py` checks on held-out piano pitches 48, 64, and 72 (residual under 5 ms). A flute's slow rise after the first nonzero sample is not trimmed. Acoustic release after note-off is not the reference offset. `midi_end_s` for A1 is 7.5 s and the WAV is 10.31 s because of that tail.

## What ran

All 17 × 6 method calls returned `status: ok`. No prediction file was written by hand.

| Method | Implementation | Output that was scored |
| --- | --- | --- |
| Autocorrelation | `mir_demo/pitch.py` | Monophonic pitch only |
| YIN | `mir_demo/pitch.py`, threshold 0.1 | Monophonic pitch only |
| pYIN | `librosa.pyin` 0.11.0 | Monophonic pitch only |
| Spectral flux | `mir_demo/onset.py` | Onset detection, 50 ms |
| NMF | sklearn NMF, rank 8, Frobenius, `nndsvda` | Relative reconstruction error. Note F1 is the separate naive decoder |
| Basic Pitch | package 0.4.0, `nmp.onnx`, ONNX Runtime CPU | Note transcription. On monophonic files, also a note-derived frame F0 |

Basic Pitch load: 0.248 s, once. Backend name recorded in the JSON: `ONNX`. SHA-256 of the file: `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. Thresholds: onset 0.5, frame 0.3, minimum note length 127.7 ms, Melodia trick on. Per-example times in the JSON exclude that load. Adding the load into every row would count it seventeen times.

`python_tracemalloc_peak_bytes` is Python-traced allocation during the call, not process RSS.

## Representative measurements

Tolerances, all mir_eval 0.8.2 defaults: pitch 50 cents; onsets 50 ms; notes onset 50 ms and pitch 50 cents; with offsets, `max(0.2 * reference duration, 50 ms)`.

### Monophonic pitch on clean A1 (scale)

| Method | Raw pitch accuracy | Median \|cents\| where both voiced | Voicing recall |
| --- | --- | --- | --- |
| Autocorrelation | 0.979 | 21.4 | 1.000 |
| YIN | 0.822 | 19.4 | 0.822 |
| pYIN | 0.953 | 19.2 | 1.000 |
| Basic Pitch, note-derived F0 | 0.907 | 0.0 | 0.915 |

The 0 cent median for Basic Pitch is the nominal MIDI frequency of a correct note, not a continuous tracker. YIN's lower raw pitch accuracy on this file is mostly voicing: frames it called unvoiced do not count as matches. The median error on the frames it did call voiced is about 19 cents, inside the 50 cent tolerance.

### The same scale in noise (raw pitch accuracy)

| Method | 20 dB | 10 dB | 0 dB |
| --- | --- | --- | --- |
| Autocorrelation | 0.977 | 0.957 | 0.537 |
| YIN | 0.739 | 0.420 | 0.000 |
| pYIN | 0.955 | 0.935 | 0.561 |
| Basic Pitch, note-derived | 0.928 | 0.938 | 0.822 |

At 0 dB, YIN emitted no voiced frames (`n_both_voiced_frames` 0). mir_eval then warns and raw pitch accuracy is 0. pYIN, which marginalizes thresholds, still tracked a portion of the frames. That is a comparison inside monophonic F0, not a comparison with note F1.

### Spectral flux onset F1 (50 ms)

Clean A1, A2, A3, B1, B2, B3, C1: F1 1.0. Mean absolute timing error of the matches is between 3.3 ms and 6.1 ms.

`C2_flute_piano`: precision 1.0, recall 0.25, F1 0.40 (16 reference onset times, 4 estimates, 4 matches).

`A1` at 0 dB: F1 0.966 (15 reference, 14 estimates, 14 matches). `C1` at 0 dB: F1 0.545 (recall 0.375).

### Basic Pitch note F1

| Example | F1 with offsets | F1 without offsets | Reference / estimated notes | Mean \|onset\| on onset+pitch matches | Mean \|offset\| on those matches |
| --- | --- | --- | --- | --- | --- |
| A1 scale | 0.774 | 0.968 | 15 / 16 | 6.7 ms | 74.5 ms |
| A2 melody with rests | 0.333 | 1.000 | 6 / 6 | 7.4 ms | 252 ms |
| B1 block chords | 0.645 | 0.774 | 12 / 19 | 9.5 ms | 57.1 ms |
| B3 staggered chord | 0.118 | 0.706 | 6 / 11 | 9.5 ms | 872 ms |
| C1 piano + bass | 0.815 | 0.889 | 12 / 15 | 6.7 ms | 59.0 ms |
| C2 flute + piano | 0.455 | 0.667 | 28 / 38 | 10.1 ms | 250 ms |
| A1 at 0 dB | 0.710 | 0.968 | 15 / 16 | 6.7 ms | 89.9 ms |

Instrument assignment was not computed. Basic Pitch does not output a program number. Reporting that as accuracy 0 would be a fake penalty.

A2 is the clearest offset lesson: every reference note matched in onset and pitch (F1 1.0 without offsets), and the offsets were still far enough that F1 with offsets fell to 0.333. The reference offset is MIDI note-off. The waveform rings after that. Part of the offset error is the model; part is that definition. Both are stated here so the 0.333 is not read as "the notes were wrong."

### NMF relative Frobenius error, rank 8

A1: 0.183, converged in 19 iterations. Rank sweep on A1: rank 2 → 0.705, rank 4 → 0.401, rank 8 → 0.183, rank 16 → 0.101, all converged.

B1: 0.106 at rank 8, **not converged** at iteration 400. Rank 16 on B1 also hit 400 iterations without the convergence flag (relative error 0.064 at the cap). The number is the residual when the solver stopped, not a claim that a stationary point was reached.

Naive decoder, no-offset note F1, same fixed rank: 1.0 on A1, 0.50 on B1, 0.273 on C2. A1 has eight distinct MIDI pitches and the rank is 8. That match of rank and pitch count was not an oracle chosen after the fact — rank is the constant `NMF_RANK` — but it is a reason not to quote the A1 decoder F1 on its own.

## What failed to install, and was not faked

**Onsets and Frames.** `pip install magenta==2.1.4` in a separate Python 3.12 virtual environment failed while generating metadata for `numba` (`ModuleNotFoundError: numpy.distutils`). The official model lives in that Magenta release. No checkpoint was loaded. No piano-roll was saved under that name.

**MT3.** `pip index` finds no `mt3` and no `t5x` distribution. The upstream `setup.py` (fetched 2026-11-12) depends on git installs of T5X, Flax, SeqIO, and note-seq, plus TensorFlow. The official transcription path is a Colab that downloads a checkpoint. That download was not done. No token sequence was invented.

## Tests that were run

Command: `python -m pytest -q` from the repository root, using `.venv`, after the benchmark file existed.

Result: **20 passed**, 1 warning. The warning is sklearn NMF hitting `max_iter` inside `tests/test_nmf_metrics.py` on a rank-1 factorization of a rank-2 synthetic spectrogram. The test still checks that rank 2 reconstructs that matrix better than rank 1.

The tests cover: DFT versus FFT; STFT versus librosa and a 440 Hz peak; autocorrelation and YIN on a 440 Hz sine (median absolute error under 10 cents in the middle of the tone); spectral flux on two noise bursts; NMF error decreasing with rank; mir_eval wrappers on a perfect note list, a 100 ms onset miss, a 20 ms onset hit, a 10 cent shift, and a one-semitone miss; FluidSynth alignment under 5 ms; corpus sample rate, peak 0.8, and SNR; no pitch score on B1 for autocorrelation; cached YIN, spectral flux, and Basic Pitch numbers recomputed from the saved CSV; the ONNX hash and the hardware block; Streamlit startup showing the cached-result label.

## Not implemented

- Training any network, including a small MLP "baseline."
- Onsets and Frames inference, under any backend.
- MT3 inference.
- Instrument-assignment accuracy.
- A statistical claim beyond these 17 files (no confidence interval on a population of music).
- Evaluation on recorded, non-synthesized audio.
- Editing the lecture slides.

## Unresolved issues for an independent check

1. **Laptop timings are unknown.** Repeat one live YIN run and one live Basic Pitch run on the System76 machine during rehearsal. Trust the cached JSON if they are slow. Do not expect the VM's 62 s full-benchmark figure to match.
2. **B1 NMF did not converge** at rank 8 within 400 iterations. A longer `max_iter` would change that residual. It was not raised after seeing the number.
3. **Offset scores mix model error and the MIDI-versus-release definition.** A2's no-offset F1 of 1.0 beside a with-offset F1 of 0.333 is the place to look.
4. **YIN at 0 dB reports raw pitch accuracy 0** because the voicing gate closed. Confirm that reading the row `A1_scale_piano__snr00db` / `yin` shows `n_est_voiced_frames: 0` before describing it as a pitch-error explosion. The median cents cell is null for that reason.
5. **Python 3.12 is selected explicitly.** `./setup.sh` uses `python3.12`, or `python3` only when that binary is already 3.12, or a uv/pyenv 3.12. It does not change `/usr/bin/python3`. Pop!_OS 22.04 does not ship 3.12 in the default archives. The deadsnakes and uv commands in `docs/INSTALL.md` were not executed on this Ubuntu 24.04 VM. Do not satisfy Basic Pitch's TensorFlow dependency by installing a different transcription package.
6. **Soundfont hash no longer blocks startup.** If FluidR3_GM is missing or the hash differs, `./setup.sh` and the Streamlit app continue, show a warning, and `scripts/build_corpus.py` still refuses to regenerate. The committed WAVs and `outputs/metrics` are what the talk uses.
7. **pYIN's first call compiles numba.** On this VM the first pYIN call, during an earlier one-file probe, was about 14 s, and calls inside the full benchmark were much shorter (the JSON runtimes are the later ones). A cold classroom process can hit the slow call once.

## Observations kept separate from inferences

Observed: on these 17 synthesized files, with the tolerances above, spectral flux matched every reference onset on the clean piano and bass-plus-piano examples and missed most onsets on the flute-plus-piano example. Basic Pitch's onset errors on matched notes were about 6–10 ms, and its offset errors were often tens or hundreds of milliseconds. YIN's fixed threshold emitted no voiced frames at 0 dB on A1, while pYIN and autocorrelation still produced voiced frames.

Not inferred: that this ordering holds for recorded music, for other soundfonts, or for other thresholds. A separate real-recording evaluation is in `outputs/real_audio/`. It does not change these baseline files. Onsets and Frames and MT3 were run later on the synthetic clips as well. Their cached scores are not part of the baseline files this paragraph describes.

## After the deployment review

No benchmark file was regenerated. `git diff` on `outputs/metrics/results.csv` and `results.json` is empty. The scores in this audit are the same run as before.

What changed is startup and the talk path. `./setup.sh --check` on this VM selected Python 3.12 and printed `SOUNDFONT_REGENERATION=available`. The same check with `SOUNDFONT_PATH` pointed at a different file exited 0 and printed `SOUNDFONT_REGENERATION=disabled`. A fake interpreter passed as `PYTHON` exited 1 and did not replace `/usr/bin/python3`.

Offline check, also on this VM, not on the laptop: a network namespace with only loopback could not reach `https://example.com`. Inside it, Streamlit served the cached comparison page, including the banner **CACHED GENUINE RESULT** and the hardware line read from `results.json`. The metric cell "Raw pitch accuracy" was present in the page. In the same kind of namespace, `basic_pitch.inference` on `A3_leaps.wav` returned 11 notes from the local ONNX file, matching the saved count. Wi-Fi-off on the System76 machine is still a rehearsal step in `docs/REHEARSAL.md`.

`scripts/warmup.py` is a separate process. It loads the ONNX file, runs one pYIN call, writes `outputs/tmp/warmup.json`, and exits. pYIN may leave a numba cache on disk. The ONNX session does not survive into Streamlit, so a successful warmup does not guarantee a fast first live Basic Pitch click. The result to show in class is the cached row.

## Like-for-like comparisons added after the reviewed baseline

`outputs/metrics/results.csv` and `results.json` were not rewritten. Their SHA-256 values after `scripts/run_comparisons.py` were still `c5c20eaa938d6fa84ad579e5a008f99c07ee236dd3c81e0af4252d7ec8738d44` and `14ec5eb43468770aefe083553961df8a174ce9cac7feeda093dcfe6c0b1cbef1`.

The new files live in `outputs/metrics/comparisons/` and are labeled **NEW / not yet independently reviewed**. They were produced on the same VM as the baseline (Ubuntu 24.04, Python 3.12.3, 4 vCPU, no GPU). Basic Pitch was package 0.4.0, the same ONNX file and ONNX Runtime CPU backend. No additional pretrained model was installed.

Onset comparison: spectral flux versus Basic Pitch note starts, both merged with the 30 ms rule in `mir_demo/comparisons.py`, scored with `mir_eval.onset` at 50 ms. On clean A1, flux F1 was 1.000 (mean timing error 3.4 ms, 0.079 s) and Basic Pitch onset F1 was 0.968 (15 reference, 16 estimates, one extra, mean timing error 6.7 ms, predict 0.638 s on that first call). On clean C2, flux F1 was 0.400 (precision 1, recall 0.25) and Basic Pitch onset F1 was 0.684 (precision 0.591, recall 0.812). At 0 dB on C1, flux F1 was 0.545 and Basic Pitch onset F1 was 0.737. The full per-clip table is `onset_comparison.csv`.

Monophonic pipeline: pYIN plus spectral flux, rules in the comparison header. On clean A1 its note F1 was 0.966 both with and without offsets (15 reference, 14 estimates, runtime 2.16 s) against Basic Pitch's 0.774 with offsets and 0.968 without (runtime 0.638 s, the same predict as the onset row). On clean A3 the pipeline's no-offset F1 was 1.000 and Basic Pitch's was 0.842. At 0 dB on A1 the pipeline's no-offset F1 fell to 0.720 and Basic Pitch's stayed 0.968. Per-clip rows are in `monophonic_pipeline.csv`.

The pitch table and the NMF-versus-Basic Pitch table were recomputed from the baseline prediction CSVs. Their runtimes were copied from the baseline JSON, not measured again. Basic Pitch's median absolute cents error recomputed to about `4.9e-7`, which is the same zero the baseline reported, up to floating-point rounding of an exact MIDI frequency.

Not done: a harmonic or template NMF. These comparison numbers have not had an independent review.

## Onsets and Frames and MT3, after the later request

Onsets and Frames later produced piano MIDI on the agent VM. The attempts, including the two failed installs, are in `docs/NEURAL_MODELS.md`. Those scores are not part of the baseline files.

MT3 did run, in `/tmp/mt3-312`, not in the project `.venv`. Checkpoint `gs://mt3/checkpoints/mt3` (HTTPS listing of the same objects), 295 files, checkpoint-index SHA-256 `1a5ef8eddadfb4065840ed8e9c167b3856bd0a31218214b51fc69ea7593678b5`. Audio was resampled to 16 kHz. Scores are in `outputs/metrics/neural_models/mt3/scores.csv`, labeled new and not independently reviewed. Clean piano clips are at pitched-note F1 1.000 except B2 with offsets at 0.933. Clean C1 is 0.609. Noisy clips keep a high pitched-note F1 on A1 and also emit dozens of drum hits that are not in that F1 (66 drums on A1 at 0 dB). The baseline hashes above were checked again after this run and were unchanged.
