# Software, libraries, and transcription models

Versions are the pins in `requirements.txt` and `setup.sh`, plus the checkpoints recorded in [MODEL_CARDS.md](MODEL_CARDS.md) and [NEURAL_MODELS.md](NEURAL_MODELS.md). `./setup.sh` installs the app environment. It does not install Magenta, JAX, or TensorFlow.

## Libraries

| Piece | Pin | Role |
| --- | --- | --- |
| Python | 3.12.3 | Runs the app. `setup.sh` does not change the system `python3`. |
| Streamlit | 1.67.0 | Pages, controls, and audio players. |
| pandas | 3.1.1 | Cached score tables. |
| NumPy | 2.2.6 | Arrays and FFTs. |
| SciPy | 1.18.1 | Windows for spectra and the YIN path. |
| librosa | 0.11.0 | `librosa.pyin` and resampling. |
| soundfile | 0.14.0 | WAV read and write. `setup.sh` also installs the apt package `libsndfile1`. |
| pretty_midi | 0.2.11.post0 | Note lists and MIDI files. |
| mido | 1.3.3 | MIDI library pinned beside pretty_midi. |
| mir_eval | 0.8.2 | Precision, recall, and F1. |
| matplotlib | 3.11.2 | Spectrograms and piano-roll figures. |
| scikit-learn | 1.9.1 | Nonnegative matrix factorization for the naive decoder. |
| onnxruntime | 1.31.1 | Runs the Basic Pitch ONNX file. |
| FluidSynth, `fluid-soundfont-gm` | apt packages | Render MIDI to WAV. Committed recordings play without them. |
| FluidR3_GM | SHA-256 checked by `setup.sh` | Soundfont used only if regeneration is enabled. |

## Transcription models

**Naive NMF.** Classical baseline, not a neural model. `sklearn.decomposition.NMF` (scikit-learn 1.9.1) factorizes the magnitude spectrogram. The note list is this repository's loudest-bin decoder, documented in [METHOD_NOTES.md](METHOD_NOTES.md). It is not Lee and Seung's algorithm as a transcription system, and it is not Smaragdis and Brown's system.

**Spotify Basic Pitch.** Bittner et al., ICASSP 2022. Package `basic-pitch` 0.4.0, installed by `setup.sh` with `--no-deps`. Checkpoint: `basic_pitch/saved_models/icassp_2022/nmp.onnx`, vendored as `models/basic_pitch/nmp.onnx`. SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. Runtime: onnxruntime 1.31.1, CPU. The model writes notes and does not assign a General MIDI program.

**Google Magenta Onsets and Frames.** Hawthorne et al., ISMIR 2018, with the later MAESTRO piano checkpoint (Hawthorne et al., ICLR 2019). Package `magenta` 2.1.4, entry point `onsets_frames_transcription_transcribe`, config `onsets_frames`. Checkpoint: `https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/maestro_checkpoint.zip` (263,865,474 bytes). The run that produced MIDI used Python 3.8.20 in an isolated environment, not this app's virtualenv. `./start.sh` does not load that checkpoint. Cached MIDI is under `outputs/metrics/neural_models/onsets_and_frames/`.

**Google MT3.** Gardner et al., ICLR 2022. Code: `https://github.com/magenta/mt3` commit `7ecf19d75f5d5863ef46c5b47aceba0ab3bcbff9`. The run used Python 3.12.3, JAX 0.12.0.1, TensorFlow 2.21.0, note-seq 0.0.5, and T5X git commit `2045b332cf19887885a74ef1bd6b2adb2a7ca634`, in an isolated environment. Checkpoint: `https://storage.googleapis.com/mt3/checkpoints/mt3/` (295 files, 171,589,452 bytes). SHA-256 of the `checkpoint` index file: `1a5ef8eddadfb4065840ed8e9c167b3856bd0a31218214b51fc69ea7593678b5`. `./start.sh` does not load it. Cached MIDI is under `outputs/metrics/neural_models/mt3/`.

## Data

MAESTRO v3.0.0, CC BY-NC-SA 4.0, Google LLC. The two presentation excerpts are cached in this repository.
