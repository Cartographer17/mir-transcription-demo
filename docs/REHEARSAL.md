# Rehearsal (about ten minutes)

Do this once on the laptop that will be in the room. The steps assume `./setup.sh` has already finished.

1. Turn on the laptop. Do not start a GPU session. This demo is CPU-only.
2. From the repository root run `./start.sh`. A browser should open `http://localhost:8501`.
3. Confirm the green-brown banner reads **CACHED GENUINE RESULT**. If it reads **LIVE INFERENCE**, you have the wrong sidebar setting. Cached results do not recompute the benchmark.
4. Leave the example on `A1_scale_piano` and the method on autocorrelation. Press play. You should hear a piano scale. Point at the waveform, then the spectrogram, and say that neither of those is MIDI.
5. Read the five lines under the method name: input, what it does, output, suitable for, limitations. Then read the monophonic pitch table. Say the tolerance out loud: 50 cents.
6. Switch the method to spectral flux. The table changes to onset precision, recall, and F1 at 50 ms. Say that this is a different task from the pitch table you just left.
7. Switch the method to Basic Pitch and the example to `B1_block_chords`. Show the two piano rolls and both note F1 numbers (with offsets, and without). Say the checkpoint name: basic-pitch 0.4.0, ONNX file `nmp.onnx`, not a model trained in this repo.
8. Open **Compare saved results** and leave the task on `monophonic_pitch`. There should be no chord examples in that table. Switch the task to `note_transcription` and to `onset_detection` separately. Do not average those columns.
9. Optional live check, only if step 8 was calm: set the sidebar to **Live inference**, example `A3_leaps`, method YIN, and press **Run live inference**. The banner must change to **LIVE INFERENCE**. On the VM, YIN on a short file was about one second. pYIN's first call paid a numba compile (about 14 s on the VM) and later calls were shorter. If the laptop stalls, return to cached results. Do not wait in silence.
10. Disconnect Wi-Fi and reload the page. Cached playback, plots, and tables should still work. Reconnect afterward.

If Streamlit will not start, the backup is the files themselves: `outputs/metrics/results.csv`, `outputs/figures/`, and the WAV files in `data/audio/`. The screen-recording plan is `docs/SCREEN_RECORDING.md`.

What not to say: that Onsets and Frames or MT3 ran on this machine; that these FluidSynth clips are a MAESTRO result; that one accuracy describes every method.
