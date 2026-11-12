# mir-transcription-demo

Classroom demonstration for the talk **Artificial Intelligence in Music Information Retrieval**.

The question the demo is built to make visible: which parts of a note (a start time, an end time, a pitch) can be read off a spectrogram with an explicit rule, and which parts show up only after a trained model. The audio is FluidSynth output from reference MIDI, with a documented alignment trim. It is not a public transcription benchmark.

This repository is separate from `midi-symmetry`. Nothing here trains a network.

## Run

```bash
./setup.sh    # once, needs the network and apt
./start.sh    # offline after that
```

Details: [docs/INSTALL.md](docs/INSTALL.md). Rehearsal: [docs/REHEARSAL.md](docs/REHEARSAL.md). What actually ran, and what did not: [docs/AUDIT.md](docs/AUDIT.md).

The sidebar label matters. **Cached genuine results** reads `outputs/`. **Live inference** computes after the button. **Illustrative math example** is a constructed sinusoid and is not a score.

## What is in the cache

- Basic Pitch 0.4.0, official ONNX checkpoint `models/basic_pitch/nmp.onnx` (ICASSP 2022 model, ONNX Runtime on CPU).
- Autocorrelation, YIN (this repo), pYIN (`librosa.pyin`), spectral flux, and sklearn NMF.
- Onsets and Frames and MT3 are described in [docs/METHODS.md](docs/METHODS.md) and were **not** executed. See the feasibility note: [docs/FEASIBILITY.md](docs/FEASIBILITY.md).

Metrics use mir_eval, one task at a time (50 cents, 50 ms onsets, note offsets optional). The machine that produced the numbers is recorded in `outputs/metrics/results.json`. Those timings are from the development VM, not from a System76 laptop.
