# Classroom sequence

About 30 minutes. The sidebar starts on **Cached genuine results**. Say the banner out loud the first time, then whenever it changes.

## 1. The problem (about 4 minutes)

Open **Illustrative math example**.

- Play nothing. The signal is two sinusoids, 440 Hz and 660 Hz, built in the page.
- The spectrum shows both frequencies. Say what the DFT is: a sum of the frame against complex sinusoids. The number on screen is the gap between that sum and `numpy.fft.fft` on 256 samples. It is a check, not a score.
- Scroll to the spectrogram of a tone that steps from 440 Hz to 660 Hz. A single spectrum cannot show the step. The spectrogram can. It still does not write a start time, an end time, and a MIDI pitch.

Sentence to land: frequency analysis is necessary and it is not transcription.

## 2. Monophonic pitch (about 7 minutes)

Return to cached results. Example `A1_scale_piano`. Method **Autocorrelation F0**. Press play.

- Input: one frame. Processing: the lag that matches the frame to itself. Output: one frequency, or unvoiced.
- Suitable for a single line. Unsuitable for a chord, which is why this table is absent on `B1_block_chords`.
- Read raw pitch accuracy and the median absolute cents error. On this VM, for A1, autocorrelation's raw pitch accuracy was 0.979 and the median absolute error on frames where both sides were voiced was about 21 cents. High accuracy at a 50 cent tolerance can still leave a 20 cent typical error. Say that.

Switch to **YIN**, then **pYIN (librosa)**. Same table, same tolerance, same example. YIN is the difference function from de Cheveigné and Kawahara (2002), implemented in this repo, with their 0.1 threshold. pYIN is `librosa.pyin` 0.11.0, not a second copy written here. On clean A1, YIN's raw pitch accuracy was lower (0.822) because more frames were called unvoiced. That is a voicing decision, not proof that "traditional methods" lose to neural nets.

## 3. Onsets are a different task (about 4 minutes)

Method **Spectral flux onsets**, still on A1.

- The score is precision, recall, and F1 inside 50 ms, plus the timing error of the matches.
- On clean A1 the cached F1 is 1.0 and the mean matched timing error is about 3 ms.
- Switch to `C2_flute_piano`. The cached F1 falls to 0.40 because recall is 0.25: the flute and the sustained piano do not all produce a sharp spectral jump. Precision on the onsets it did emit was 1.0. Say that a missed slow attack is not a wrong pitch.

## 4. Polyphony and a factorization (about 5 minutes)

Example `B1_block_chords`. Method **NMF**.

- The score that belongs to NMF is the relative Frobenius reconstruction error, about 0.106 at rank 8 on this file. Rank 8 did not converge in 400 iterations on B1; the number is the error at the iteration cap. On A1 the same rank did converge, and the rank sweep (2, 4, 8, 16) fell from about 0.70 to about 0.10.
- The piano roll under it is a naive decoder written in this repository: each component is labeled with its loudest frequency bin. Its note F1 is not "NMF's accuracy." Rank was fixed at 8 before the run. A1 happens to contain 8 distinct MIDI pitches, and that decoder's no-offset F1 on A1 was 1.0. On C2 the same decoder's no-offset F1 was 0.273. Do not generalize.

## 5. A pretrained network (about 7 minutes)

Example `B1_block_chords`. Method **Basic Pitch**.

- Say: we did not train this. The run is Spotify's ICASSP 2022 checkpoint, package 0.4.0, ONNX file `nmp.onnx`, onnxruntime on CPU. Load time on the VM was 0.25 s once per process. Per-file `predict` on these clips was about 0.1–0.2 s after that.
- Input, convolutional CQT model, three posteriorgrams, thresholds 0.5 and 0.3, minimum note length 127.7 ms. Output: notes. No General MIDI program, so instrument assignment is not scored.
- Read both F1 numbers. On B1, no-offset F1 was 0.774 (12 reference notes, 19 estimates) and with-offset F1 was 0.645. On `B3_staggered_chord` the gap is the point of the slide: no-offset F1 0.706, with-offset F1 0.118, mean absolute offset error about 0.87 s on the notes that matched in onset and pitch. Offsets are a different problem from finding the pitch.
- On monophonic A1 the note-derived frame F0 has median cents error 0. That is because a correct note is exactly the MIDI frequency. It is not a continuous pitch tracker beating YIN at sub-cent error.

If you want one live moment: **Live inference**, example `A3_leaps`, method YIN, press the button. The banner must say **LIVE INFERENCE**. Then go back to cached results before Basic Pitch if you have not warmed it up.

## 6. What the noise did, and what did not run (about 3 minutes)

Example `A1_scale_piano__snr00db` (0 dB white noise, SNR defined as `10 log10` of the energy ratio).

- Spectral flux F1 0.966. Basic Pitch no-offset F1 still 0.968; with-offset F1 fell to 0.710.
- YIN's raw pitch accuracy is 0 on this file: the 0.1 threshold called every frame unvoiced. pYIN's raw pitch accuracy was 0.561. One threshold is not "all classical methods."

Close on the models that are described and were not executed: Onsets and Frames (Magenta 2.1.4 did not install on Python 3.12) and MT3 (no local T5X install; the official path is a Colab that downloads a checkpoint). Details are in `docs/AUDIT.md`. This corpus is FluidSynth, not a concert hall and not MAESTRO.
