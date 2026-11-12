# What to click during the talk

The slides already use most of the 40 minutes. This file is only the demonstration. Stay on **Cached genuine results** except for the one optional live click. Say the banner the first time it is on screen.

Basic Pitch, when you reach it: it transcribes pitches and times. It does not separate instrument sources and it does not assign a General MIDI program.

Onsets and Frames and MT3 were evaluated on the agent VM. Their MIDI is cached. Neither is a live model on the presentation laptop: the checkpoints are not in this repository, and `./start.sh` does not load them. Do not promise a live click for either one. Onsets and Frames was scored on the piano clips only.

## 6–8 minute path

Sidebar: **Cached genuine results**, page **Example and method**.

**0:00–1:00. The spectrogram is not MIDI.** Example `A1_scale_piano`, method **Autocorrelation F0**. Press play for a few seconds. Say: this piano scale was synthesized from a MIDI file we wrote. The waveform and the spectrogram show the sound. They do not list the notes.

**1:00–2:30. One pitch, one task.** Stay on A1 and autocorrelation. Read raw pitch accuracy **0.979** and the median absolute cents error, about **21 cents**. Say the tolerance out loud: 50 cents. A high fraction inside 50 cents can still leave a 20 cent typical error. This method returns one frequency per frame. It is not scored on the chord example.

**2:30–3:30. Onsets are a different table.** Switch the method to **Spectral flux onsets**. Say: this table is precision, recall, and F1 inside 50 ms. It is not a pitch score. On this scale the cached F1 is **1.0** and the mean timing error of the matches is about **3 ms**. One sentence is enough for the miss: on `C2_flute_piano` the same detector's recall is **0.25**.

**3:30–6:00. A pretrained note transcriber.** Example `B1_block_chords`, method **Basic Pitch**. Say: these numbers were computed earlier from Spotify's released checkpoint, package 0.4.0, file `nmp.onnx`. This program did not train it. It can write several notes at once. It does not unmix flute from piano and it does not output an instrument name. Point at the two piano rolls. Read note F1 **0.774 without offsets** and **0.645 with offsets** (12 reference notes, 19 estimates). Offsets use a wider tolerance than onsets and are still the harder number.

**6:00–7:30. One live click, or skip it.** Only if the previous clicks were smooth. Sidebar **Live inference**, example `A3_leaps`, method **YIN**, press **Run live inference**. Wait until the banner says **LIVE INFERENCE** and the status says ok. On the development VM that YIN call was about one second. If the laptop hesitates, switch straight back to **Cached genuine results**. Do not click Basic Pitch or pYIN live in the room. `scripts/warmup.py` runs in a different process and then exits, so it does not make the first Streamlit Basic Pitch click fast. The saved Basic Pitch rows are the result to show.

**7:30–8:00. The boundary.** Say: Onsets and Frames and MT3 were run on the development VM and the MIDI is cached. Neither is loaded by `./start.sh`, so do not promise a live click on the laptop. Every number on screen is from these FluidSynth clips, not from a public test set.

## 2–3 minute fallback

No live run. Cached results only. Three clicks.

1. `A1_scale_piano`, **Autocorrelation F0**. Play a few seconds. Say the spectrogram is not a note list. Read raw pitch accuracy **0.979** at a 50 cent tolerance.
2. `B1_block_chords`, **Basic Pitch**. Say it is pretrained multi-pitch transcription, not instrument separation. Read **0.774** without offsets and **0.645** with offsets.
3. Close on one sentence: Onsets and Frames and MT3 exist here only as cached VM output, not as laptop live models. These clips are synthetic.

## Presentation demo, real recordings

Sidebar page **Presentation demo**. This is separate from the synthetic 6–8 minute path above. It does not run a model.

1. Leave the piece on **Bach, BWV 850** and the model on **Basic Pitch**. Press play on **Original recording**. The vertical line follows that audio. Say: the top row is the reference MIDI, the bottom row is the model's notes, and both share the same time axis.
2. Read the two note numbers only: F1 without offsets and F1 with offsets. They come from the cached score file. Then point at the box **Onset detection, a separate task**. Those two F1 numbers are not part of the note score.
3. Press **Error passage, 3.0–6.5 s**. Say the sentence on the right: in this stretch Basic Pitch usually finds the attack, and it predicts the release earlier than the sustain-extended reference. MIDI pitch 73: after CC64 is applied the reference is held to 6.103 s; Basic Pitch releases at 5.424 s. Do not say that Basic Pitch ignores the sustain pedal. That was not established.
4. Switch the model to **MT3** or **Onsets and Frames** only if asked. Say out loud: cached inference, evaluated on the agent VM, not a live model on this laptop. If Onsets and Frames is showing the Chopin excerpt, read the warning: that recording is in the MAESTRO v1 validation split.
5. The players labeled **Synthesized from predicted MIDI** and **Synthesized from reference MIDI** are FluidSynth piano renders. They are not the MAESTRO recording.

## Do not do in the room

- `python scripts/run_benchmarks.py` (that is the 102-call measurement; it is already in `outputs/`).
- `python scripts/build_corpus.py` (regeneration). If the page shows a soundfont warning, leave it and keep using the committed audio.
- A live Basic Pitch click. The first call in the Streamlit process still initializes ONNX Runtime. `scripts/warmup.py` does not keep that session alive.
- A first live pYIN click. The first call in a process can spend about 14 seconds compiling. A previous `scripts/warmup.py` run may leave a numba cache on disk, and it still is not the classroom click.
- One accuracy that covers pitch, onsets, and notes together.

## Optional comparison segment

Use this only if the 6–8 minute path is already finished. It is not part of that path. Sidebar page **New comparisons (not the talk path)**. The banner says the numbers are new and were not part of the reviewed baseline.

1. Task **Onset detection**, clip `A1_scale_piano`. Say both lists were scored with the same 50 ms onset metric after the same 30 ms merge. Flux F1 is 1.000. Basic Pitch's merged note starts are 0.968, with one extra attack.
2. Switch the clip to `C2_flute_piano`. Flux recall is 0.25. Basic Pitch's onset recall is higher and its precision is lower. That is the same task, and it is still not a note score.
3. If there is another minute, task **Monophonic audio-to-MIDI**, clip `A1_scale_piano`. The traditional pipeline is pYIN plus spectral flux. Its note F1 is 0.966 with or without offsets. Basic Pitch's no-offset F1 is 0.968 and its with-offset F1 is 0.774. Point at the three piano rolls.
4. Only if asked about multi-instrument models: task **Multi-instrument notes**. MT3's cached pitched-note F1 on clean C1 is 0.609, and it does emit programs. Onsets and Frames was not run on C1 or C2. Do not add this to the 6–8 minute path.
