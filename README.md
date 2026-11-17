# mir-transcription-demo

Classroom demonstration for the talk **Artificial Intelligence in Music Information Retrieval**.

The question the demo is built to make visible: which parts of a note (a start time, an end time, a pitch) can be read off a spectrogram with an explicit rule, and which parts show up only after a trained model. The audio is FluidSynth output from reference MIDI, with a documented alignment trim. It is not a public transcription benchmark.

This repository is separate from `midi-symmetry`. Nothing here trains a network.

## Run

```bash
./setup.sh    # once; selects Python 3.12 and does not change system python3
.venv/bin/python scripts/warmup.py   # optional; separate process, then it exits
./start.sh    # cached demo; works offline after setup
```

Pop!_OS 22.04 keeps `python3` on 3.10. The 3.12 install that leaves that binary alone is in [docs/INSTALL.md](docs/INSTALL.md). A different or missing FluidR3_GM file warns and still plays the committed audio.

Details: [docs/INSTALL.md](docs/INSTALL.md). Rehearsal: [docs/REHEARSAL.md](docs/REHEARSAL.md). What actually ran, and what did not: [docs/AUDIT.md](docs/AUDIT.md). Libraries and transcription models: [docs/SOFTWARE.md](docs/SOFTWARE.md).

The sidebar label matters. **Cached genuine results** reads `outputs/`. **Live inference** computes after the button. **Illustrative math example** is a constructed sinusoid and is not a score.

## What is in the cache

- Basic Pitch 0.4.0, official ONNX checkpoint `models/basic_pitch/nmp.onnx` (ICASSP 2022 model, ONNX Runtime on CPU).
- Autocorrelation, YIN (this repo), pYIN (`librosa.pyin`), spectral flux, and sklearn NMF.
- Onsets and Frames was evaluated on the development machine for the piano clips only. Cached MIDI is under `outputs/metrics/neural_models/onsets_and_frames/`. See [docs/NEURAL_MODELS.md](docs/NEURAL_MODELS.md). That is not a live model on the presentation laptop.
- MT3 was evaluated on the development machine. Cached MIDI is under `outputs/metrics/neural_models/mt3/`. That is not a live model on the presentation laptop: the checkpoint is not in this repository, and `./start.sh` does not load it. The first-day feasibility note is [docs/FEASIBILITY.md](docs/FEASIBILITY.md).

Metrics use mir_eval, one task at a time (50 cents, 50 ms onsets, note offsets optional). The machine that produced the numbers is recorded in `outputs/metrics/results.json`. Those timings are from the development VM, not from a System76 laptop.
