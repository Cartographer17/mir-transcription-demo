# Rehearsal

Do this once on the laptop that will be in the room, after `./setup.sh` has finished. The click path is the same as `docs/DEMO_SEQUENCE.md`. Budget about ten minutes, including a Wi-Fi check.

## Before class

1. From the repository root, with the virtualenv already created:

   ```bash
   .venv/bin/python scripts/warmup.py
   ```

   That script runs in its own process and then exits. It confirms the local ONNX file loads, and pYIN can write its numba cache to disk. It does not leave an ONNX session inside the later Streamlit process, so a successful run does not guarantee a fast first live Basic Pitch click. On the development VM the first pYIN call was about 14 seconds; a later process can reuse the on-disk numba cache. The talk still uses cached results.

2. Start the app and leave it on cached results:

   ```bash
   ./start.sh
   ```

   The banner must say **CACHED GENUINE RESULT**. Example `A1_scale_piano`, method Autocorrelation. Press play. You should hear the scale.

3. Turn Wi-Fi off and reload the page. Playback, the pitch table, and **Compare saved results** must still appear. Turn Wi-Fi back on after the check. A VM test of this, with outbound network removed, is recorded in `docs/AUDIT.md`. The laptop check is still yours: the VM is not the System76 machine.

4. If a yellow soundfont warning is visible, read it and leave it. The committed WAV files are what the page plays. Do not regenerate.

## Offline rehearsal checklist

Do this on the laptop, with the browser at 100% zoom and the projector set to 1920×1080.

1. Turn Wi-Fi off.
2. From the repository root, run `./start.sh`.
3. Confirm the first page is **Example and method** with **Cached genuine results**. Play a few seconds of `A1_scale_piano`. You should hear the scale from the laptop speakers or the room output.
4. Sidebar: **Presentation demo**. Leave the piece on **Bach, BWV 850** and the model on **Basic Pitch**. Press play on **Original recording**. The vertical line should move. Then press play on **Synthesized from predicted MIDI**. That sound is a piano render, not the recording.
5. Click **MT3**, then **Onsets and Frames**, then **Naive NMF**, then back to **Basic Pitch**. The note F1 numbers should change. The onset box stays a separate task.
6. Click **Error passage, 3.0–6.5 s**. The sentence should say Basic Pitch releases MIDI pitch 73 at 5.424 s, earlier than the reference hold to 6.103 s. Do not say Basic Pitch ignores the pedal.
7. Switch the piece to **Chopin, Op. 15 No. 1** and select **Onsets and Frames**. Read the warning that this recording is in the v1 validation split.
8. If the page asks the network for anything, or a player stays silent, stop and use the cached synthetic page instead. Do not click **Live inference**, Basic Pitch live, or pYIN live. Do not run `scripts/run_benchmarks.py` or `scripts/build_corpus.py`.
9. Fallback: sidebar **Cached genuine results**, page **Example and method**, the 2–3 minute path in `docs/DEMO_SEQUENCE.md`.

## In the room

Follow the 6–8 minute path in `docs/DEMO_SEQUENCE.md` for the synthetic clips. Use the Presentation demo section of that file when you show the real recordings. If the room is behind, use the 2–3 minute fallback. Both stay on cached results except for one optional YIN click on the synthetic page.

## If something fails

| What you see | What to do |
| --- | --- |
| `./setup.sh` says Python 3.12 was not found | Leave `python3` as it is. Install 3.12 beside it using the Pop!_OS steps in `docs/INSTALL.md`, then run `./setup.sh` again. |
| Yellow soundfont warning | Ignore it for the talk. Cached audio and scores do not use that file. |
| Banner says LIVE INFERENCE when you wanted the saved numbers | Sidebar: **Cached genuine results**. |
| Live YIN or Basic Pitch stalls | Stop waiting. Return to cached results. |
| The page says the cached file is missing | Restore `outputs/metrics/results.json` from git. Do not launch `scripts/run_benchmarks.py` in class. |
| Streamlit will not start | The backup is the files: `outputs/metrics/results.csv`, `outputs/figures/`, and `data/audio/`. |

What not to say: that Basic Pitch separated the flute from the piano; that the FluidSynth clips are a public benchmark; that one accuracy describes every method; that Basic Pitch ignores the sustain pedal; that Onsets and Frames or MT3 will run live on this laptop. They were evaluated on the development VM. The Presentation demo only plays those cached files.
