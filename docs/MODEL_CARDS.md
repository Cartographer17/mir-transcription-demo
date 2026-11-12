# Model cards

Local status is split in two. "Evaluated on the agent VM" means cached MIDI and scores exist in this repository. "Live on the presenter's laptop" is not established for MT3: the checkpoint and the isolated environment are not in the git checkout, and `./start.sh` does not load them.

## Basic Pitch

- **Paper.** Rachel M. Bittner, Juan José Bosch, David Rubinstein, Gabriel Meseguer-Brocal, and Sebastian Ewert. "A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation." *ICASSP*, 2022.
- **Implementation used.** Python package `basic-pitch` 0.4.0. Inference through `basic_pitch.inference.predict`. Not a reimplementation.
- **Checkpoint.** ONNX file shipped in that package at `basic_pitch/saved_models/icassp_2022/nmp.onnx`, vendored as `models/basic_pitch/nmp.onnx`. SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. Runtime: onnxruntime 1.31.1, CPU.
- **Training data, as documented by the authors.** The package constants name MAESTRO, GuitarSet, MedleyDB-Pitch, iKala, and Slakh. The paper describes the supervised note, onset, and contour targets. This demo did not re-download those sets and did not train.
- **Local inference.** Evaluated on the agent VM, and the weights are in the repo, so `./start.sh` can run cached results offline. A live click inside Streamlit builds a new ONNX session. `scripts/warmup.py` does not keep that session alive. The model writes notes. It does not assign a General MIDI program.

## Onsets and Frames

- **Paper.** Curtis Hawthorne, Erich Elsen, Jialin Song, Adam Roberts, Ian Simon, Colin Raffel, and Jesse Engel. "Onsets and Frames: Dual-Objective Piano Transcription." *ISMIR*, 2018. The MAESTRO checkpoint distributed later is described in Hawthorne et al., "Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset," *ICLR*, 2019.
- **Implementation attempted.** `magenta` 2.1.4, entry point `onsets_frames_transcription_transcribe`. Not a substitute architecture.
- **Checkpoint.** `https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/maestro_checkpoint.zip` (263,865,474 bytes). TensorFlow estimator files `train/model.ckpt.*`. Magenta's README describes this file as the MAESTRO-trained piano checkpoint.
- **Training data, as documented by the authors.** The 2018 paper uses the MAPS piano dataset. The checkpoint file used here is the later MAESTRO release from Magenta, not a claim that this zip is the original MAPS-only weight file.
- **Local inference.** Evaluated on the agent VM after two failed installs. Python 3.8.20, `magenta` 2.1.4, official `onsets_frames_transcription_transcribe`, config `onsets_frames`. MIDI and scores for the twelve piano clips are in `outputs/metrics/neural_models/onsets_and_frames/`. C1 and C2 were not run. The checkpoint and the 3.8 environment are not in the git checkout. `./start.sh` does not load them. Live inference on the presenter's laptop is not established.

## MT3

- **Paper.** Josh Gardner, Ian Simon, Ethan Manilow, Curtis Hawthorne, and Jesse Engel. "MT3: Multi-Task Multitrack Music Transcription." *ICLR*, 2022. The Colab also offers the piano model from Hawthorne et al., "Sequence-to-Sequence Piano Transcription with Transformers," *ISMIR*, 2021. The run here used the `mt3` checkpoint, not the `ismir2021` one.
- **Implementation used.** `https://github.com/magenta/mt3` commit `7ecf19d75f5d5863ef46c5b47aceba0ab3bcbff9`, editable install in `/tmp/mt3-312`. T5X git commit recorded from the install log: `2045b332cf19887885a74ef1bd6b2adb2a7ca634`. JAX 0.12.0.1, TensorFlow 2.21.0, note-seq 0.0.5, CPU only.
- **Checkpoint.** `https://storage.googleapis.com/mt3/checkpoints/mt3/` (the public objects behind `gs://mt3/checkpoints/mt3`). 295 files, 171,589,452 bytes. SHA-256 of the `checkpoint` index file: `1a5ef8eddadfb4065840ed8e9c167b3856bd0a31218214b51fc69ea7593678b5`. The shards are not committed.
- **Training data, as documented by the authors.** Gardner et al. (2022) train one model on several transcription datasets at once. This note does not restate a dataset inventory beyond that citation. The Colab says the `mt3` model transcribes multiple instruments and does not emit velocities.
- **Local inference.** Evaluated on the agent VM. Cached MIDI and `scores.csv` are in `outputs/metrics/neural_models/mt3/`. Live inference on the presenter's laptop is not established. `./start.sh` does not load this checkpoint.
