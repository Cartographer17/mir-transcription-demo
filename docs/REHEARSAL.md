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

## In the room

Follow the 6–8 minute path in `docs/DEMO_SEQUENCE.md`. If the room is behind, use the 2–3 minute fallback on that same page. Both stay on cached results except for one optional YIN click.

## If something fails

| What you see | What to do |
| --- | --- |
| `./setup.sh` says Python 3.12 was not found | Leave `python3` as it is. Install 3.12 beside it using the Pop!_OS steps in `docs/INSTALL.md`, then run `./setup.sh` again. |
| Yellow soundfont warning | Ignore it for the talk. Cached audio and scores do not use that file. |
| Banner says LIVE INFERENCE when you wanted the saved numbers | Sidebar: **Cached genuine results**. |
| Live YIN or Basic Pitch stalls | Stop waiting. Return to cached results. |
| The page says the cached file is missing | Restore `outputs/metrics/results.json` from git. Do not launch `scripts/run_benchmarks.py` in class. |
| Streamlit will not start | The backup is the files: `outputs/metrics/results.csv`, `outputs/figures/`, and `data/audio/`. |

What not to say: that Onsets and Frames or MT3 were evaluated; that Basic Pitch separated the flute from the piano; that these FluidSynth clips are a public benchmark; that one accuracy describes every method.
