# Benchmark summary by retrieval objective

The sections from Pitch through Multi-instrument notes are the controlled synthetic FluidSynth corpus. They are not a public-test-set result. The Real recorded music section below is separate. Do not average the two. MT3 and Onsets and Frames rows are cached outputs from the agent VM. They are not a live laptop run: the checkpoints and the isolated environments are not in the git repository.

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

## What is not in the synthetic tables

Onsets and Frames was scored on the synthetic piano clips only (A and B, including A1 and B1 noise). It was not run on synthetic C1 or C2. Pitch metrics are not in the note tables. Drum hits are not a note F1. Those clips are not MAESTRO. The Onsets and Frames and MT3 numbers are cached VM runs. Neither checkpoint is loaded by `./start.sh`.

## Real recorded music

These two excerpts are acoustic piano from MAESTRO v3.0.0, not FluidSynth. MusicNet's audio is one 11,097,394,998-byte tar on Zenodo record 5120004, with no per-file WAV, so the second excerpt is another MAESTRO test piece rather than a multi-instrument recording. Onsets and Frames is in domain on both because both are piano. The pYIN-plus-flux note pipeline is not used: both excerpts are polyphonic. Pitch estimation is not scored here.

License, quoted from https://magenta.tensorflow.org/datasets/maestro : "The dataset is made available by Google LLC under a Creative Commons Attribution Non-Commercial Share-Alike 4.0 (CC BY-NC-SA 4.0) license." Attribution is in each `ATTRIBUTION.txt`.

Sustain (CC64 at 64 or above) extends note offsets before the crop, for the reference and for every prediction. With-offset F1 uses those offsets. The crop keeps notes whose onset is in `[t0, t1)`, clips the offset to `t1`, and drops notes that start before `t0`. Models heard the cropped audio only.

Onset F1 uses the same 30 ms merge and 50 ms window as the synthetic onset comparison. It is not a note score.

### Bach, Prelude and Fugue in D Major, WTC I, BWV 850 (2017, test)

Window 95–120 s, in the fugue. The prelude's opening is denser and more pattern-like; this window was chosen from the MIDI before any model ran. 161 reference notes after sustain.

Overlap: Basic Pitch and MT3, unseen recording and unseen composition. Onsets and Frames, cannot establish from the checkpoint README, which does not name the version or the split. The recording is in the test split of v1, v2, and v3. Details: `outputs/real_audio/bach_bwv850_2017/overlap.json`.

Onset detection (103 merged reference onsets):

| Method | Precision | Recall | F1 | Estimates |
| --- | --- | --- | --- | --- |
| Spectral flux | 1.000 | 0.272 | 0.427 | 28 |
| Basic Pitch note starts | 0.864 | 0.922 | 0.892 | 110 |

Note transcription (161 reference notes). MT3's drum count is on this row. Program-aware F1 equals the agnostic F1 because every MT3 note is program 0.

| Method | P / R / F1 without offsets | P / R / F1 with offsets | Estimates |
| --- | --- | --- | --- |
| Naive NMF decoder | 0.794 / 0.168 / 0.277 | 0.206 / 0.043 / 0.072 | 34 |
| Basic Pitch | 0.725 / 0.870 / 0.791 | 0.311 / 0.373 / 0.339 | 193 |
| Onsets and Frames | 1.000 / 0.969 / 0.984 | 0.846 / 0.820 / 0.833 | 156 |
| MT3, 0 drum events | 1.000 / 0.994 / 0.997 | 0.894 / 0.888 / 0.891 | 160 |

MT3 and Onsets and Frames both miss the short A3 (pitch 57) at 3.74 s. MT3's other errors on this excerpt are offsets: several high notes are held past the sustain-extended reference, for example pitch 80 written to end at 21.94 s and estimated to 22.52 s. Basic Pitch adds 53 notes that do not match an onset and pitch, and misses 21.

### Chopin, Nocturne Op. 15 No. 1 in F Major (2015)

Window 70–95 s, where the texture leaves the quiet opening and enters the faster middle. 232 reference notes. This file is validation in MAESTRO v1 and test in v2 and v3.

Overlap: Basic Pitch and MT3, unseen recording and unseen composition under the v2 and v3 test splits. Onsets and Frames, possibly seen recording, because the file is in the v1 validation split and the ICLR 2019 paper uses that split for hyperparameter search. The checkpoint README does not say validation was excluded. Do not call this Onsets and Frames score generalization to an unseen recording.

Onset detection (159 merged reference onsets):

| Method | Precision | Recall | F1 | Estimates |
| --- | --- | --- | --- | --- |
| Spectral flux | 1.000 | 0.132 | 0.233 | 21 |
| Basic Pitch note starts | 0.866 | 0.648 | 0.741 | 119 |

Note transcription (232 reference notes). MT3 again has 0 drum events, and program-aware F1 equals the agnostic F1 (program 0 only).

| Method | P / R / F1 without offsets | P / R / F1 with offsets | Estimates |
| --- | --- | --- | --- |
| Naive NMF decoder | 0.536 / 0.065 / 0.115 | 0.179 / 0.022 / 0.038 | 28 |
| Basic Pitch | 0.713 / 0.526 / 0.605 | 0.333 / 0.246 / 0.283 | 171 |
| Onsets and Frames | 0.975 / 0.849 / 0.908 | 0.792 / 0.690 / 0.737 | 202 |
| MT3, 0 drum events | 0.981 / 0.888 / 0.932 | 0.829 / 0.750 / 0.787 | 210 |

MT3 misses 26 notes and adds 4. Several misses are short inner notes around 16–18 s (pitch 65 three times, then pitch 68). Basic Pitch misses 110 reference notes.

Runtimes are VM times. Basic Pitch's ONNX session loaded in 0.205 s on the first excerpt; the second excerpt did not load it again. Inference was 0.620 s and 0.240 s. Spectral flux was 0.134 s and 0.149 s, with no checkpoint. The NMF decoder was 0.985 s and 1.043 s, with no checkpoint. Onsets and Frames' official script took 3.058 s and 2.020 s from "Starting transcription" to the MIDI write, and each of those intervals includes a checkpoint restore. The whole process, both files, was 9.545 s. MT3 checkpoint restore was 0.968 s. Predict was 9.57 s and 6.92 s.

### Synthetic versus real, on these files only

Figures: `outputs/slides/synthetic_vs_real_onsets.png` and `outputs/slides/synthetic_vs_real_notes.png`.

Onset F1, after the same 30 ms merge:

| Clip | Spectral flux | Basic Pitch note starts |
| --- | --- | --- |
| Synthetic A1, clean | 1.000 | 0.968 |
| Synthetic B1, clean | 1.000 | 0.800 |
| Real Bach | 0.427 | 0.892 |
| Real Chopin | 0.233 | 0.741 |

Note F1 without offsets / with offsets. The synthetic column is clean B1, the polyphonic piano clip, not the monophonic A1 scale (where the naive NMF decoder's no-offset F1 was 1.000).

| Method | Synthetic B1 clean | Real Bach | Real Chopin |
| --- | --- | --- | --- |
| Naive NMF decoder | 0.500 / 0.100 | 0.277 / 0.072 | 0.115 / 0.038 |
| Basic Pitch | 0.774 / 0.645 | 0.791 / 0.339 | 0.605 / 0.283 |
| Onsets and Frames | 1.000 / 1.000 | 0.984 / 0.833 | 0.908 / 0.737 |
| MT3, drum events | 1.000 / 1.000, 0 drums | 0.997 / 0.891, 0 drums | 0.932 / 0.787, 0 drums |

What still shows up on both real excerpts: the naive decoder is well below the neural note models; requiring offsets lowers every note F1; Onsets and Frames and MT3 stay above Basic Pitch when offsets count; MT3 writes 0 drum events, as it did on clean synthetic B1.

What does not: spectral flux is no longer an F1 of 1.000. On these recordings it is precise and it misses most attacks. Basic Pitch's with-offset F1 also falls further than it did on clean synthetic B1 (0.645 there, 0.339 and 0.283 here). The 66 drum events remain the synthetic A1 file at 0 dB. They are not in these two recordings.

This is two excerpts. It is not a statement about MAESTRO as a whole.
