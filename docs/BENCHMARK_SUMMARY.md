# Benchmark summary by retrieval objective

These numbers are from this synthetic FluidSynth corpus only. They are not a public-test-set result. MT3 rows are cached outputs from the agent VM. They are not a live laptop run: the checkpoint and the isolated environment are not in the git repository.

Drum hits sit in the same row as the MT3 pitched-note F1. They are not folded into that F1.

Tolerances, unless a row says otherwise: pitch 50 cents; onsets 50 ms; notes 50 ms and 50 cents; with offsets, `max(20% of the reference duration, 50 ms)`.

## Pitch

Frame-level F0 on monophonic clips. This is not a note score. Basic Pitch's frequency is the nominal MIDI pitch of its notes, not a continuous regression.

| Method | A1 clean raw pitch accuracy | A1 at 0 dB |
| --- | --- | --- |
| Autocorrelation | 0.979 | 0.537 |
| YIN | 0.822 | 0.000 (no voiced frames) |
| pYIN | 0.953 | 0.561 |
| Basic Pitch, note-derived | 0.907 | 0.822 |

Takeaway: on the clean scale, all four are inside a 50 cent tolerance most of the time, and the typical cents error for the trackers is about 19–21 cents. At 0 dB, YIN's fixed threshold goes silent.

Figure: `outputs/slides/pitch_accuracy_vs_noise.png`. Source: `outputs/slides/pitch_A1.csv`.

## Onsets

Attack times only. Spectral flux versus Basic Pitch note starts, after the same 30 ms merge.

| Clip | Spectral flux F1 | Basic Pitch onset F1 |
| --- | --- | --- |
| A1 clean | 1.000 | 0.968 |
| C2 flute + piano | 0.400 | 0.684 |
| C1 at 0 dB | 0.545 | 0.737 |

Takeaway: flux is exact on the sharp piano attacks in this corpus and misses the slow flute. Basic Pitch's note starts are a different decoder scored as onsets; on the flute its recall is higher and its precision is lower.

Figure: `outputs/slides/onset_f1_vs_noise.png`. Source: `outputs/slides/onsets.csv`.

## Monophonic notes

Complete note events. pYIN + spectral flux versus Basic Pitch versus MT3.

| Clip | Pipeline F1 without / with offsets | Basic Pitch | Onsets and Frames | MT3 pitched F1, and drum hits |
| --- | --- | --- | --- | --- |
| A1 clean | 0.966 / 0.966 | 0.968 / 0.774 | 1.000 / 1.000 | 1.000 / 1.000, 0 drums |
| A2 | 1.000 / 0.500 | 1.000 / 0.333 | 1.000 / 1.000 | 1.000 / 1.000, 0 drums |
| A3 | 1.000 / 0.875 | 0.842 / 0.421 | 1.000 / 0.875 | 1.000 / 1.000, 0 drums |
| A1 at 0 dB | 0.720 / 0.320 | 0.968 / 0.710 | 0.556 / 0.556, 39 notes, 0 drums | 0.938 / 0.938, **66 drum hits** |

Takeaway: on the clean scale, MT3 and Onsets and Frames match the reference notes, including offsets, except A3 where Onsets and Frames' offset F1 is 0.875. Basic Pitch matches the pitches and is early or late on the releases. The pipeline's offsets are close on the scale and fall apart when the melody has rests (A2) or the noise is 0 dB. At 0 dB, MT3's pitched F1 stays high and the file also contains 66 drum events. Onsets and Frames has no drum channel. Its 0 dB file has 39 notes against 15 reference notes, and the F1 is 0.556.

Figure: `outputs/slides/monophonic_note_f1_vs_noise.png`. Source: `outputs/metrics/like_for_like/monophonic_notes.csv`.

## Polyphonic piano notes

Naive NMF decoder versus Basic Pitch versus MT3. The NMF decoder is not a published system.

| Clip | NMF decoder F1 without / with offsets | Basic Pitch | Onsets and Frames | MT3 pitched F1, and drum hits |
| --- | --- | --- | --- | --- |
| B1 clean | 0.500 / 0.100 | 0.774 / 0.645 | 1.000 / 1.000 | 1.000 / 1.000, 0 drums |
| B1 at 0 dB | 0.308 / 0.000 | 0.889 / 0.296 | 0.706 / 0.647, 0 drums | 0.632 / 0.632, **17 drum hits** |

Takeaway: on these block chords, MT3 and Onsets and Frames match the clean reference, including offsets. Basic Pitch finds the pitches more often than the offsets. The loudest-bin NMF decoder does not. At 0 dB, Onsets and Frames' F1 is 0.706 without offsets and MT3's pitched F1 is 0.632 with 17 drum events on that same row.

Figure: `outputs/slides/polyphonic_note_f1_vs_noise.png`. Source: `outputs/metrics/like_for_like/polyphonic_piano_notes.csv`.

## Multi-instrument notes

Basic Pitch does not assign an instrument. MT3 does. The first F1 below ignores program. The second requires it.

| Clip | Basic Pitch F1 without / with offsets | MT3 agnostic | MT3 program-aware, without offsets | Drum hits |
| --- | --- | --- | --- | --- |
| C1 piano + bass, clean | 0.889 / 0.815 | 0.609 / 0.609 | 0.609 | 0 |
| C2 flute + piano, clean | 0.667 / 0.455 | 0.923 / 0.808 | 0.654 | 0 |

Takeaway: on C2, MT3's pitches agree with the reference more often than Basic Pitch's, and the instrument labels do not. Program 66 is tenor sax. The reference flute is program 73, so those notes fail the program-aware score even when the pitch is the flute's pitch. On C1, four bass estimates are one octave above the written bass (C2/F2/G2 heard as C3/F3/G3). Three of those use program 33, electric bass (finger), instead of program 32, acoustic bass. One uses program 32 and is still an octave high. That is the "4 octave-heuristic estimates." The first bass note and the first piano note are missing.

Figure: `outputs/slides/mt3_pitched_f1_and_drum_counts.png`. Source: `outputs/metrics/neural_models/mt3/scores.csv`.

## What is not in these tables

Onsets and Frames was scored on the piano clips only (A and B, including A1 and B1 noise). It was not run on C1 or C2. Pitch metrics are not in the note tables. Drum hits are not a note F1. These clips are not MAESTRO. The Onsets and Frames and MT3 numbers are cached VM runs. Neither checkpoint is loaded by `./start.sh`.
