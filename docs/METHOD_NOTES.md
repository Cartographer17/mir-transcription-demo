# Slide-ready method notes

Citations for neural nets are Simon J. D. Prince, *Understanding Deep Learning* (MIT Press, 2023). MIR models are cited from their papers. This demo did not train any of them.

## Numerical methods

**DFT and FFT.** For a length-N frame, \(X[k] = \sum_{n=0}^{N-1} x[n] e^{-2\pi i k n / N}\). The FFT computes the same sum in \(O(N \log N)\). A peak says that frequency is present in that frame. It does not say when a note started. Use: one spectrum, as a check that the direct sum and `numpy.fft` agree.

**STFT.** Cut the signal into Hann-windowed frames (here 2048 samples, hop 220 samples = 10 ms at 22,050 Hz) and take an FFT of each. Stacking the magnitudes gives a spectrogram. The window length trades time resolution against frequency resolution. Use: the picture that later methods read. It is still not MIDI.

**Autocorrelation.** In a frame, find the lag \(\tau\) where the frame best matches a delayed copy of itself, inside a musically useful range. \(f_0 = f_s / \tau\). Use: one fundamental at a time. A chord has more than one period, so this is not scored on chords.

**YIN.** de Cheveigné and Kawahara, *JASA*, 2002. The difference function is \(d(\tau) = \sum_j (x[j] - x[j+\tau])^2\). The cumulative mean normalized difference is \(d'(\tau) = d(\tau) / ((1/\tau) \sum_{j=1}^{\tau} d(j))\) for \(\tau > 0\), with \(d'(0) = 1\). The estimate is the smallest local minimum of \(d'\) below 0.1. If none exists, the frame is unvoiced. Use: monophonic F0 with less bias toward short lags. On A1 at 0 dB this threshold marked every frame unvoiced.

**pYIN.** Mauch and Dixon, *ICASSP*, 2014. Repeat YIN across many thresholds and decode a path with a hidden Markov model. This demo calls `librosa.pyin` 0.11.0. It is still one pitch per frame. It is the F0 front end of the monophonic note pipeline because it still returns a track when YIN's single threshold does not.

**Spectral flux.** From the magnitude spectrogram \(S\), \(\mathrm{flux}[t] = \sum_k \max(0, S[k,t] - S[k,t-1])\). A local median is removed and peaks become onset times. Bello et al., *IEEE TASLP*, 2005, review this family. The peak rule in this repo is documented in `mir_demo/onset.py`. Use: attack times. No pitch, no offset. Sharp piano onsets in this corpus are easy. The flute is not.

**NMF.** Lee and Seung, *Nature*, 1999. \(V \approx WH\) with every entry nonnegative. \(V\) is the magnitude spectrogram, \(W\) holds spectra, \(H\) holds when they turn on. The score that belongs to the factorization is \(\lVert V - WH \rVert_F / \lVert V \rVert_F\). Smaragdis and Brown, WASPAA 2003, discuss polyphonic transcription with harmonic templates. This repo's note list is not that system. It labels each component by its loudest bin.

## Neural architectures

**MLP.** Prince, chapters 3 and 4. A stack of affine maps and pointwise nonlinearities on a fixed-length vector. No notion of "nearby in time" or "nearby in frequency" unless the vector is built that way. None of Basic Pitch, Onsets and Frames, or MT3 uses an MLP as the main sequence model. A linear layer can still sit on top of a conv stack as a head.

**CNN.** Prince, chapter 10. The same small filter is applied everywhere on a grid. A note's shape in a spectrogram can be found at many times and frequencies with one set of weights. Basic Pitch is a convolutional stack on a constant-Q front end (Bittner et al., ICASSP 2022). Onsets and Frames starts with convolutions on a mel spectrogram before the recurrent layer (Hawthorne et al., ISMIR 2018). That second model was run later on the agent VM. The laptop demo does not load it.

**RNN, LSTM, GRU.** A hidden state is updated at each frame, so the present depends on the recent past. An LSTM or GRU adds gates so that state can be kept or forgotten. Prince's book does not give RNNs their own chapter. Chapter 12 treats them as the sequence model that attention replaces. Onsets and Frames uses a bidirectional LSTM after the convolutions, then a frame head that is conditioned on the onset head. The VM run used that published checkpoint. It is cached MIDI, not a model inside `./start.sh`.

**Transformer.** Prince, chapter 12. Attention lets each position use any other position, with weights computed from the data. Cost grows with sequence length. MT3 is this family: an encoder-decoder Transformer in the T5 style (Gardner et al., ICLR 2022).

**Encoder-decoder.** The encoder reads the whole spectrogram excerpt. The decoder writes a sequence of event tokens (time, pitch, and, for MT3, instrument) one step at a time, each step attending to the encoder and to the tokens already written. Training minimizes the token loss. Inference is that same decoder with the weights frozen. This demo did not train it. The VM run loaded the published `mt3` checkpoint. The laptop does not have that checkpoint in the repo.

## How the three named systems use these pieces

| System | Front end | Main network | What it emits | Ran here? |
| --- | --- | --- | --- | --- |
| Basic Pitch | Learned constant-Q and harmonic stack | Convolutions, sigmoid note / onset / contour heads | Notes, no instrument program | Yes. Weights are in the repo. Cached offline, and a live click is possible on CPU. |
| Onsets and Frames | Log-mel spectrogram | CNN, then bidirectional LSTM, onset head and frame head | Piano notes | Yes, on the agent VM, piano clips only. Cached MIDI. Not loaded by `./start.sh`. |
| MT3 | Log-mel frames as encoder inputs | T5 encoder-decoder | Notes and General MIDI programs. Drum hits are a separate channel | Yes, on the agent VM only. Cached MIDI is in the repo. Live laptop inference is not set up. |
