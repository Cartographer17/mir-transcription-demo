# Method reference

Audience: graduate deep learning and undergraduate numerical methods. No music training is assumed. A note is a start time, an end time, and a pitch. MIDI stores that. The waveforms in this demo are synthesized; the descriptions below are about the methods, and the measured numbers are in `docs/AUDIT.md`.

General neural-network language follows Simon J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023). Chapter 3 is shallow networks, chapter 4 is deep networks, chapter 6 is fitting a model (how a loss and a step change parameters), chapter 7 is gradients and initialization, chapter 10 is convolutional networks, and chapter 12 is transformers. Recurrent networks are the sequence model chapter 12 replaces; they do not have a chapter of their own in that book. Claims about a named MIR model follow the paper or the official code, and this repository did not train any of them.

## DFT and FFT

1. **Name.** Discrete Fourier transform. Fast Fourier transform, the fast algorithm for the same transform.
2. **What it is.** A change of basis. A length-N frame becomes N complex coefficients.
3. **Why it is used.** A musical tone is close to a sum of sinusoids. The transform makes those frequencies visible.
4. **How it works.** `X[k] = Σ_n x[n] exp(−2πi k n / N)`. NumPy's FFT computes that sum in O(N log N). On a 64-sample frame the two agree to about `1e-8` in this code (`tests/test_signal.py`).
5. **Output.** One complex bin per frequency. The app plots magnitude in decibels.
6. **Suitable for.** Asking which frequencies are present in one short slice.
7. **Unsuitable for.** Saying when a note started, when it ended, or which of two simultaneous notes belongs to which instrument. One frame has no time axis left.
8. **Compared with.** The STFT repeats the FFT across time. Pitch trackers and transcription models add a decision the transform itself does not make.

## STFT and the spectrogram

1. **Name.** Short-time Fourier transform. The spectrogram is its magnitude, usually in decibels.
2. **What it is.** A sequence of windowed FFTs.
3. **Why it is used.** Music changes. A single DFT cannot show a scale.
4. **How it works.** The signal is cut into frames of 2048 samples, hopped by 220 samples (10.0 ms at 22,050 Hz), multiplied by a periodic Hann window, and transformed with `rfft`. Frames are centered, with zero padding of 1024 samples on each side. This matches `librosa.stft` at those settings (`tests/test_signal.py`).
5. **Output.** A complex matrix, frequency by time. The picture is the magnitude.
6. **Suitable for.** Seeing attacks, harmonics, and sustained tones before any threshold.
7. **Unsuitable for.** Emitting MIDI. The window length trades time resolution against frequency resolution. A bin is not a musical note: a note's energy sits on a harmonic series, and two notes share bins.
8. **Compared with.** Spectral flux, NMF, and Basic Pitch all start from a time-frequency picture and then do something the STFT does not: pick times, factor the matrix, or predict note probabilities.

## Autocorrelation F0

1. **Name.** Autocorrelation fundamental-frequency estimate. "F0" is the fundamental frequency, the period of a pitched sound, in hertz.
2. **What it is.** A search for the delay at which a frame most resembles itself.
3. **Why it is used.** A periodic signal correlates with a copy shifted by one period. That delay is a pitch estimate without a learned model.
4. **How it works.** Each centered 2048-sample frame is mean-centered and Hann-windowed. The autocorrelation is the inverse FFT of the power spectrum. Lags outside 65–1046 Hz are ignored. A parabola refines the winning lag. `f0 = sample_rate / lag`. The frame is voiced if its RMS is at least `1e-3` and the normalized peak is at least 0.4. Those constants are in `mir_demo/constants.py`. They were not tuned to maximize the corpus scores.
5. **Output.** One frequency per frame, and a voiced/unvoiced flag. Not a note list.
6. **Suitable for.** One pitch at a time: a scale, a sung line, a monophonic melody with rests.
7. **Unsuitable for.** Chords. The method still returns one number. Scoring that number against a triad would punish it for a task it does not claim. This demo does not report a pitch score on polyphonic files.
8. **Compared with.** YIN changes the lag statistic so short lags are not favored. pYIN adds a probabilistic path. Basic Pitch, on a monophonic file only, can be sampled onto the same 10 ms grid from its notes; that is a note-derived frequency, not another autocorrelation.

## YIN

1. **Name.** YIN, from de Cheveigné and Kawahara, "YIN, a fundamental frequency estimator for speech and music," *JASA* 111(4), 2002.
2. **What it is.** A monophonic F0 tracker built on a normalized difference function.
3. **Why it is used.** Raw autocorrelation prefers small lags. YIN's normalization reduces that bias, which matters for octave errors.
4. **How it works.** For lags up to half a frame, `d(τ) = Σ_j (x[j] − x[j+τ])²`. The cumulative mean normalized difference is `d'(τ) = d(τ) / ((1/τ) Σ_{j=1..τ} d(j))` for `τ > 0`, and `d'(0) = 1` (their equation 8). The estimate is the smallest local minimum of `d'` below 0.1. If none exists, the frame is unvoiced. A parabola refines the lag. The code is `mir_demo/pitch.py`, not librosa's YIN.
5. **Output.** One F0 per voiced frame, plus the value of `d'` at the chosen lag (an aperiodicity).
6. **Suitable for.** Monophonic melody and speech.
7. **Unsuitable for.** Polyphony, and for noise that keeps `d'` above 0.1. On `A1` with 0 dB white noise, this threshold called every frame unvoiced (raw pitch accuracy 0). That is the threshold working as specified, not a missing file.
8. **Compared with.** Autocorrelation is the simpler lag peak. pYIN tries many thresholds and then a hidden Markov model, so it can keep a pitch in noise that this fixed threshold rejects. Neither one transcribes a chord.

## pYIN

1. **Name.** Probabilistic YIN. Mauch and Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions," ICASSP 2014.
2. **What it is.** YIN, repeated across thresholds, then decoded as a sequence.
3. **Why it is used.** A single threshold flickers between voiced and unvoiced. A distribution of thresholds plus a sequence model is more stable on a melody.
4. **How it works.** This demo calls `librosa.pyin` from librosa 0.11.0 with the same frame length, hop, and frequency limits as YIN. Librosa builds candidates and runs a Viterbi path. The HMM is not reimplemented here. The returned voicing flag is librosa's.
5. **Output.** A frequency per frame and a voiced flag. Still one pitch at a time.
6. **Suitable for.** Monophonic melodies, including ones with rests.
7. **Unsuitable for.** Chords, instrument labels, and any claim that "classical methods" were fairly beaten because pYIN cannot output two pitches. It was not asked to.
8. **Compared with.** YIN is the fixed-threshold special case. Basic Pitch's note F1 is a different output (a note list) and is not placed in the same table except for the explicitly labeled note-derived F0 on monophonic files.

## Spectral flux

1. **Name.** Half-wave-rectified spectral flux. The onset literature is reviewed by Bello, Daudet, Abdallah, Duxbury, Davies, and Sandler, "A tutorial on onset detection in music signals," *IEEE TASLP*, 2005. The peak rule below is this repository's.
2. **What it is.** A detector for times when the spectrum gets louder. Those times are candidate note attacks.
3. **Why it is used.** A new note usually adds energy in some bins. The positive part of the frame-to-frame change marks that, and the negative part (a release) is discarded.
4. **How it works.** From the magnitude STFT `S`, `flux[0] = 0` and `flux[t] = Σ_k max(0, S[k,t] − S[k,t−1])`. A local median over ±5 frames (50 ms) is subtracted. A frame is an onset when the residual is a local maximum and at least 0.3 times the largest residual. The time is the frame center, `t * 0.010` seconds.
5. **Output.** Onset times. No pitches. No offsets.
6. **Suitable for.** Sharp attacks, including a chord whose notes start together (one onset).
7. **Unsuitable for.** Naming the pitch, separating two notes that start at the same instant, or following a slow flute attack. On `C2_flute_piano` the cached recall was 0.25.
8. **Compared with.** YIN will not tell you the attack time as a list of events. Basic Pitch's note list has start times, but those are scored as part of note transcription (50 ms onset tolerance inside the note match), not as a second onset-detector F1 in the same chart.

## NMF

1. **Name.** Nonnegative matrix factorization. Lee and Seung, "Learning the parts of objects by non-negative matrix factorization," *Nature*, 1999. The music use is discussed by Smaragdis and Brown, "Non-negative matrix factorization for polyphonic music transcription," WASPAA 2003. This demo does not implement their harmonic templates.
2. **What it is.** A factorization `V ≈ W H` in which every entry stays nonnegative. `V` is the magnitude spectrogram.
3. **Why it is used.** A sustained instrument repeats a spectral pattern. NMF can pull repeating patterns into columns of `W` and their timing into rows of `H`, which is a step toward polyphony that a single F0 tracker does not take.
4. **How it works.** `sklearn.decomposition.NMF`, Frobenius loss, coordinate descent, `init='nndsvda'`, `random_state=0`, `max_iter=400`, rank 8 for the scored run. Time is the sample axis and frequency is the feature axis. The relative error is `||V − WH||_F / ||V||_F`. sklearn's absolute `reconstruction_err_` is stored beside it. On A1 and B1 only, ranks 2, 4, 8, and 16 are an extra reconstruction curve.
5. **Output.** The patterns, the activations, the error, and whether the iteration cap was hit. A separate function in `mir_demo/nmf_decompose.py` turns each pattern's loudest bin into a MIDI pitch and thresholds the activation. That decoder was written for the demo. It is not Lee and Seung's algorithm and it is not Smaragdis and Brown's transcription system.
6. **Suitable for.** Showing students a parts-based decomposition and watching the reconstruction error fall as the rank grows.
7. **Unsuitable for.** A leaderboard. The loudest bin of a piano spectrum is often a harmonic, not the fundamental. Rank 8 was chosen before looking at scores; A1 happens to have eight distinct MIDI pitches, so a high decoder F1 on A1 does not travel. On B1, rank 8 hit `max_iter` without the convergence flag.
8. **Compared with.** Basic Pitch is a supervised convolutional model with a published note decoder. NMF here is unsupervised and its note list is ours. Their note F1 numbers are printed in different places and are not averaged.

## Basic Pitch

1. **Name.** Basic Pitch. Bittner, Bosch, Rubinstein, Meseguer-Brocal, and Ewert, "A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation," ICASSP 2022. Code: the `basic-pitch` package, Apache-2.0, Spotify.
2. **What it is.** A small convolutional network that maps audio to note events. This demo runs the released checkpoint. It does not train it.
3. **Why it is used.** Monophonic trackers and onset detectors each solve one slice of transcription. This model was trained to emit several notes at once, including their times.
4. **How it works.** The architecture in `basic_pitch/models.py` (package 0.4.0) takes about two seconds of mono audio at 22,050 Hz, computes a log-magnitude constant-Q transform, stacks harmonics, and applies convolutional layers to three sigmoid outputs: contour, note, and onset. The training loss in that file is binary cross-entropy, with optional positive-label weighting and label smoothing. Training changes parameters by gradient descent on that loss (Prince, chapters 6 and 7). We do not run that step. Inference loads weights and evaluates the network. `basic_pitch.inference.predict` then thresholds the posteriorgrams (onset 0.5, frame 0.3), drops notes shorter than 127.7 ms, and applies the library's Melodia post-process. Those are the library defaults, kept on purpose.
5. **Output.** Note events: start, end, MIDI pitch, amplitude, and a MIDI file written by the official code. No instrument program.
6. **Suitable for.** Multi-pitch note transcription on CPU, and it is most reliable on single-instrument audio. Several notes may be active at once. The ONNX file is a few hundred kilobytes. After one process-wide load (0.25 s on the VM), a clip in this corpus took about 0.1–0.2 s.
7. **Unsuitable for.** Instrument-source separation and instrument assignment. It does not unmix a flute from a piano, and it does not write a General MIDI program. The paper title says "instrument-agnostic," which means one network is applied to many instruments, not that the network labels or separates them. Also unsuitable: treating a cents error of 0 on the note-derived F0 as sub-cent tracking. That F0 is the nominal frequency of the MIDI pitch, sampled on the 10 ms grid, and only on monophonic files. A correct note has error 0 by construction. Offset errors on this corpus are often much larger than onset errors; see B3 in the audit.
8. **Compared with.** YIN and pYIN on monophonic raw pitch accuracy, with the quantization caveat above. Spectral flux is not given a shared "winner" with Basic Pitch, because one emits attacks and the other emits notes. Onsets and Frames was not run. MT3 was run later on the agent VM. Its scores are in `outputs/metrics/neural_models/mt3/`, not in the Basic Pitch pitch table, and they are not a live laptop model.

**Checkpoint actually used.** `basic-pitch` 0.4.0, file `models/basic_pitch/nmp.onnx`, SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`, backend ONNX Runtime 1.31.1, `CPUExecutionProvider`. The TensorFlow SavedModel in the same wheel does not load on Python 3.12, because that wheel depends on `tensorflow<2.15.1`, which has no 3.12 wheel. The ONNX file is Spotify's conversion of the ICASSP 2022 model, not a different architecture we trained.

**Training data, from the paper and from the dataset names in `basic_pitch/constants.py`.** The package names MAESTRO, GuitarSet, MedleyDB-Pitch, iKala, and Slakh as the sets the training code knows about. This demo did not re-download them and did not retrain. Supervision is note annotations (note and onset targets), not an unsupervised factorization.

**Decoding, in one sentence.** Posteriorgrams become notes when the onset and frame probabilities clear the thresholds and the note is long enough; the MIDI file is that list.

## Onsets and Frames — cached VM MIDI, not a laptop live model

Hawthorne, Elsen, Song, Roberts, Simon, Raffel, and Engel, "Onsets and Frames: Dual-Objective Piano Transcription," ISMIR 2018.

The acoustic model is a convolutional stack on a log-mel spectrogram, then a bidirectional LSTM, with two heads: one for onsets and one for frame activity. The frame head is conditioned on the onset posterior. The training losses are the onset loss and the frame loss; that is the "dual objective." Parameters would move by backpropagation through those losses (Prince, chapters 6, 7, 10, and the recurrent discussion in chapter 12). Decoding turns onset peaks and frame activations into piano notes. The model is piano-specific. The later MAESTRO paper (Hawthorne et al., ICLR 2019) trains the same family on a larger piano set.

**What ran.** After two failed installs, the official script wrote piano MIDI on the agent VM. Scores are in `outputs/metrics/neural_models/onsets_and_frames/`. Provenance is in `docs/NEURAL_MODELS.md`. The first `pip install magenta==2.1.4` on Python 3.12 failed while building the pinned stack (`numpy.distutils` is gone, so the old `numba` metadata step fails). There is no small ONNX stand-in that is actually this model. Kong, Li, Song, and Wang's high-resolution piano transcription is a different system and is not used under this name.

**What did not run.** `./start.sh` does not load this checkpoint. The Python 3.8 environment is not in the repository. A live click on the System76 laptop is not established. The model was not run on the multi-instrument clips.

What it would have been suitable for: piano, where onset spikes are sharp. What it is unsuitable for, even in the paper's own terms: arbitrary instruments and multitrack scores. MT3 is the model in this list that tries that.

## MT3 — evaluated on the agent VM, not wired into the laptop demo

Gardner, Simon, Manilow, Hawthorne, and Engel, "MT3: Multi-Task Multitrack Music Transcription," ICLR 2022.

MT3 is an encoder-decoder Transformer (a T5-style model; Prince, chapter 12) trained on several transcription datasets at once. The input is a log-mel spectrogram. The decoder emits event tokens for time, pitch, and instrument. Training minimizes the token loss. Inference is that decoder with frozen weights. The official distribution is [magenta/mt3](https://github.com/magenta/mt3). `t5x` is not on PyPI. `setup.py` installs T5X, Flax, and SeqIO from git.

**What ran.** An isolated Python 3.12 environment on the agent VM loaded the official `mt3` checkpoint and wrote MIDI for every clip in this corpus. Scores are in `outputs/metrics/neural_models/mt3/scores.csv`. Provenance is in `docs/NEURAL_MODELS.md` and `docs/MODEL_CARDS.md`.

**What did not run.** `./start.sh` does not load MT3. The checkpoint shards are not in the repository. A live MT3 click on the System76 laptop is not established. Do not describe the cached VM run as something the laptop will repeat during the talk.

## Architectures, and which of these models use them

These are the families a deep-learning course already knows. Only Basic Pitch, among the three named transcription systems, was executed here.

| Family | What it computes | Inductive bias that matters in MIR | Cost | Which named model uses it |
| --- | --- | --- | --- | --- |
| MLP (Prince, ch. 3–4) | A stack of affine maps and pointwise nonlinearities on a fixed-length vector | None about time or frequency neighborhood | Cheap if the vector is small | Not the backbone of Basic Pitch, Onsets and Frames, or MT3. Fully connected layers can still appear as heads. |
| CNN (Prince, ch. 10) | Shared local filters over a grid | A note's shape in time and frequency repeats across the spectrogram; the same filter can find it anywhere | Moderate. Basic Pitch's ONNX file is under 300 KB and runs on CPU | Basic Pitch (in the repo). Onsets and Frames' acoustic front end (cached VM MIDI only). |
| LSTM / GRU | A hidden state updated at each frame | The next frame depends on the recent past, which fits an onset that should stay "on" | Sequential, so a long clip does not parallelize like a convolution | Onsets and Frames uses a bidirectional LSTM after the convolutions. Cached VM MIDI only. Basic Pitch's published stack is convolutional. |
| Transformer (Prince, ch. 12) | Attention over a sequence, so any frame can depend on any other | A note's end can depend on context far from its start; a decoder can emit a variable-length event list | The VM run was a few seconds per clip on CPU. The laptop demo does not include it | MT3, cached VM outputs only. |

Learning, in the sense of the course: a loss is computed on paired examples, and gradient descent changes weights (Prince, chapters 6 and 7). Applying Basic Pitch in this demo does not do that. The weights stay the file on disk.

## Taxonomy of what was benchmarked

These are not interchangeable systems. A transform does not emit MIDI. A feature extractor emits a pitch track or onset times. A complete transcription system emits notes.

| Method | Class | Objective on this corpus | Implementation and provenance | Reference | Metric | Limitation |
| --- | --- | --- | --- | --- | --- | --- |
| DFT / FFT / STFT | Representation | Show frequency content over time | `mir_demo/signal.py`, NumPy and a Hann STFT matched to librosa | None. Not a transcription | Numerical agreement of DFT and FFT; spectrogram shape | Does not choose notes |
| Autocorrelation, YIN, pYIN | Feature extractor | One F0 per frame on monophonic audio | This repo (autocorrelation, YIN); `librosa.pyin` 0.11.0 (Mauch and Dixon 2014) | MIDI-derived F0, 10 ms grid, monophonic clips only | Raw pitch accuracy, voicing recall and false alarm, cents error, 50 cents | One period per frame. YIN's 0.1 threshold can mark every frame unvoiced |
| Spectral flux | Feature extractor | Attack times | `mir_demo/onset.py` | Note starts, merged within 30 ms in the new onset comparison; 50 ms `mir_eval.onset` | Precision, recall, F1, timing error | No pitch and no offset |
| NMF | Matrix decomposition | Reconstruct a magnitude spectrogram | scikit-learn 1.9.1, rank 8, Frobenius | The spectrogram itself | Relative Frobenius error | Not a note list |
| Naive NMF decoder | Traditional pipeline, custom | Turn factors into notes | Loudest-bin rule in `mir_demo/nmf_decompose.py`. Not Smaragdis and Brown | Reference MIDI | Note F1 with and without offsets | Peak bin is often a harmonic. Not a published system |
| pYIN + spectral flux | Traditional pipeline | Monophonic audio to MIDI | `mir_demo/comparisons.py`. pYIN for pitch, flux for onsets. No reference input | Reference MIDI, monophonic clips | Note F1 with and without offsets, onset and offset error | One note at a time. Misses onsets the flux misses |
| Basic Pitch | Trained neural transcription model | Notes, including chords, without instrument labels | `basic-pitch` 0.4.0, ONNX `nmp.onnx`, SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. Inference only | Reference MIDI. Instrument-agnostic | Note F1 with and without offsets; onset F1 after the 30 ms merge | Does not assign instruments. Offset errors are often large |
| Onsets and Frames | Trained neural piano model | Piano notes | Not executed. See `docs/NEURAL_MODELS.md` | — | — | Magenta 2.1.4 did not install |
| MT3 | Trained neural multi-instrument model | Notes plus instrument programs | Official `mt3` checkpoint, isolated Python 3.12 env, JAX on CPU. See `docs/NEURAL_MODELS.md`. Not Onsets and Frames | Reference MIDI. Pitched notes, drums reported separately | Note F1 with and without offsets; program-aware F1 | Drum hits under noise are not in the pitched F1. Checkpoint is not in the git repo |

## What the tolerances mean

All of these are the defaults of mir_eval 0.8.2 unless noted.

- **Pitch.** 50 cents. Raw pitch accuracy, raw chroma accuracy, and overall accuracy are `mir_eval.melody`. Cents error is computed in this repo only on frames where both the reference and the estimate are voiced: `1200 log2(f_est / f_ref)`.
- **Onsets.** 50 ms. Precision, recall, and F1 are `mir_eval.onset.f_measure`. Timing error is the absolute error of the one-to-one matches inside that window.
- **Notes.** Onset 50 ms, pitch 50 cents. With offsets, the offset must fall within `max(0.2 * reference duration, 50 ms)`. Without offsets, `offset_ratio=None`. If either note list is empty, mir_eval returns zeros; the counts are stored so that a zero precision is not read as a measured false-positive rate.

Reference times are the MIDI times after a constant trim of the FluidSynth delay. See the audit. They are not the end of the sample's release tail.

## Like-for-like comparisons (new run)

These comparisons are in `outputs/metrics/comparisons/`. They are not the reviewed baseline in `outputs/metrics/results.json`. The app labels them **NEW / not yet independently reviewed**. No ground-truth note is an input to a predictor.

**Onset detection.** Spectral flux and Basic Pitch are scored as the same task: a list of attack times. Basic Pitch's attacks are the start times of its notes, ignoring pitch. Reference attacks are the start times of the reference notes. All three lists pass through one merge. Times are sorted. A time joins a cluster only when it is within 30 ms of that cluster's first time, so a chain of 20 ms gaps cannot swallow a later note. The reported time is the cluster median. The 30 ms window is below the 50 ms `mir_eval.onset` tolerance and below the shortest written gap in this corpus (250 ms). Precision, recall, F1, and the timing error of matches then use that 50 ms window. Runtimes are a fresh measurement: flux detection, and Basic Pitch `predict`, in the comparison process.

**Monophonic audio to MIDI.** pYIN supplies the only F0 track. YIN was not used for this pipeline because, on A1 at 0 dB in the baseline, its 0.1 threshold marked every frame unvoiced, which would make the pipeline emit nothing for a voicing-gate reason. Spectral flux supplies the only onsets, after the same 30 ms merge. Each onset starts a note. The MIDI pitch is the nearest note to the median voiced frequency in the first 50 ms of voicing. The note ends at the earliest of the next onset, the first unvoiced frame after voicing has begun, or the first frame whose rounded pitch differs. A pitch change does not start a new note. Fragments shorter than 50 ms are dropped. Both this pipeline and Basic Pitch are scored with `mir_eval.transcription` against the same reference MIDI, with offsets and without, on monophonic clips only.

**Monophonic pitch table.** Autocorrelation, YIN, pYIN, and the frame grid implied by Basic Pitch notes. The metrics were recomputed from the baseline prediction CSVs. The runtimes were copied from the baseline JSON and were not measured again. Basic Pitch's frequency is the nominal frequency of a discrete note, not a continuous regression.

**Naive NMF decoder versus Basic Pitch.** Note scores recomputed from the baseline note CSVs. The decoder is the loudest-bin rule in this repository. It is not Smaragdis and Brown's system and it is not placed on the monophonic-pipeline figure.

Noise plots put the condition on the horizontal axis: clean, 20 dB, 10 dB, 0 dB. Clean is not given a fake SNR number. Each figure is one task.
