# Screen-recording plan

Record this if the laptop or the network might fail in the room. The recording is a backup of the cached demo, not a substitute for numbers that were never computed.

Software: the Pop!_OS screen recorder, or `OBS`. Window-capture the browser only, at 1920×1080 if the display allows it. 30 fps is enough. Speak, or leave a gap and record narration after. Keep the take under six minutes.

Before you press record:

1. `./start.sh` is already up.
2. Sidebar: **Cached genuine results**, page **Example and method**, example `A1_scale_piano`, method **Autocorrelation F0**.
3. The banner is visible without scrolling.

Shot list, in order:

1. **Load.** Show the banner text "CACHED GENUINE RESULT". Say that this was computed earlier by `scripts/run_benchmarks.py` and is not being recomputed.
2. **Play.** Press the audio control. The scale should be audible. Scroll so the waveform and the spectrogram are both on screen.
3. **Select a method.** Change the method from autocorrelation to YIN. Point at "Input", "What it does", and "Limitations", then at raw pitch accuracy and the cents error. Say the tolerance: 50 cents. Say the machine in the caption is the machine that wrote the file, and the VM timings are not the laptop's.
4. **Run is already done.** Do not pretend a cached table is a live run. If you want a live moment in the video, switch the sidebar to **Live inference**, choose spectral flux on `A1_scale_piano`, press **Run live inference**, and wait until the banner says **LIVE INFERENCE** and the status says ok. On the VM that call was under a tenth of a second.
5. **Compare with the reference.** Switch back to cached results, example `B1_block_chords`, method **Basic Pitch**. Show the reference piano roll and the estimated piano roll together, then the two F1 rows (offsets required, offsets ignored).
6. **The measured table.** Sidebar page **Compare saved results**. Change the task dropdown from `monophonic_pitch` to `onset_detection` to `note_transcription`. Say that these are not one accuracy.

End on the sentence in the page caption: synthetic FluidSynth audio, not a public test set.

Save the video next to your slides, not as a claim that Onsets and Frames or MT3 appear in it. They do not.
