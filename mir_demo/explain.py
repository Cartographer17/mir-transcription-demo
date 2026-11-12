"""Short descriptions shown next to every method in the app.

The longer reference, with the eight classroom questions and citations, is
``docs/METHODS.md``. These strings are explanations, not measurements.
"""

EXPLANATIONS = {
    "dft": {
        "input": "One short frame of samples, a list of amplitudes.",
        "steps": (
            "The discrete Fourier transform sums the frame against complex "
            "sinusoids at every bin. The fast Fourier transform computes that "
            "same sum. A peak in the magnitude means that frequency is present. "
            "It does not say when a note started or which instrument played it."
        ),
        "output": "One complex number per frequency bin, shown here as magnitude in dB.",
        "suitable": "Inspecting which frequencies are in a single slice of sound.",
        "limitations": (
            "A spectrum has no note boundaries. Two pitches an octave apart, "
            "and a single pitch with a strong harmonic, can look similar. "
            "This view is an illustrative calculation on the selected frame, "
            "not a transcription score."
        ),
    },
    "stft": {
        "input": "The whole waveform, cut into overlapping Hann-windowed frames.",
        "steps": (
            "Each frame gets its own Fourier transform. Stacking the magnitudes "
            "makes a spectrogram: frequency vertical, time horizontal. The hop "
            "here is 220 samples, which is 10 ms at 22,050 Hz, and the window "
            "is 2048 samples."
        ),
        "output": "A magnitude spectrogram. Still not MIDI.",
        "suitable": "Seeing attacks, sustains, and harmonics before any decision rule.",
        "limitations": (
            "The window length limits time and frequency resolution together. "
            "A spectrogram does not choose which peaks are fundamentals."
        ),
    },
    "autocorrelation": {
        "input": "Each 2048-sample frame of the waveform, mean-centered and Hann-windowed.",
        "steps": (
            "The autocorrelation measures how well the frame matches a delayed "
            "copy of itself. The lag of the strongest match inside the search "
            "range (65 Hz to about 1046 Hz) is the period. Frequency is the "
            "sample rate divided by that period. A frame is called voiced only "
            "when the normalized peak is at least 0.4 and the frame is not silent."
        ),
        "output": "One frequency per frame, plus a voiced or unvoiced decision.",
        "suitable": "Monophonic lines, where one period dominates.",
        "limitations": (
            "Chords have more than one period. The method still returns one "
            "number, so it is not scored on polyphonic examples. Octave errors "
            "happen when a submultiple of the period correlates strongly. "
            "It does not produce note offsets."
        ),
    },
    "yin": {
        "input": "The same centered 2048-sample frames as the other classical pitch methods.",
        "steps": (
            "YIN (de Cheveigné and Kawahara, 2002) builds a difference function "
            "of the frame against a delayed copy, then divides by a cumulative "
            "mean so that short lags are not preferred just because they are short. "
            "The estimate is the smallest lag whose normalized difference dips "
            "below 0.1. If no lag does, the frame is unvoiced. A parabola refines "
            "the lag between samples."
        ),
        "output": "One fundamental frequency per voiced frame.",
        "suitable": "Monophonic speech and monophonic melody.",
        "limitations": (
            "It is still one period per frame. Overlapping pitches violate that "
            "assumption. The threshold 0.1 is the paper's default, not a value "
            "tuned on this corpus. This implementation is in this repository; "
            "it is not librosa's YIN."
        ),
    },
    "pyin": {
        "input": "The waveform, at the same hop and frame length.",
        "steps": (
            "pYIN (Mauch and Dixon, 2014) runs YIN at many thresholds, treats "
            "the resulting frequencies as candidates with probabilities, and "
            "picks a path with a hidden Markov model. The code that does this "
            "is librosa.pyin, version pinned in requirements.txt. This demo "
            "does not reimplement that HMM."
        ),
        "output": "A frequency track and a voicing flag from librosa.",
        "suitable": "Monophonic melodies where a single threshold would flicker.",
        "limitations": (
            "The HMM still explains one melody, not a chord. Comparing pYIN's "
            "failure on a triad with a neural transcription is not a comparison "
            "of the same task. We do not report a pitch score on polyphonic files."
        ),
    },
    "spectral_flux": {
        "input": "The magnitude spectrogram from the STFT above.",
        "steps": (
            "Half-wave-rectified spectral flux adds up only the frequency bins "
            "that got louder since the previous frame. A local median is "
            "subtracted, and a frame is an onset when the residual is a local "
            "peak and at least 30% of the largest residual. Times are frame centers."
        ),
        "output": "A list of onset times in seconds. No pitches and no offsets.",
        "suitable": "Finding note attacks, including a chord that starts together.",
        "limitations": (
            "It cannot separate two notes that start at the same time, and it "
            "has no pitch. A slow bow or a flute attack can be late or missed. "
            "The peak rule is this repository's, written down in mir_demo/onset.py, "
            "not a claim that every paper uses the 30% cutoff."
        ),
    },
    "nmf": {
        "input": "The nonnegative magnitude spectrogram V, shaped (frequency, time).",
        "steps": (
            "Nonnegative matrix factorization writes V ≈ W H. W holds spectral "
            "patterns and H holds when each pattern is active. The solver is "
            "sklearn's coordinate descent with the Frobenius loss, rank 8, "
            "init nndsvda, random_state 0. The number that belongs to NMF is "
            "the relative reconstruction error ||V − WH|| / ||V||."
        ),
        "output": (
            "Patterns, activations, and the reconstruction error. A separate "
            "naive decoder, written here, turns each pattern's loudest bin into "
            "a MIDI pitch. That decoder is not part of Lee and Seung's method."
        ),
        "suitable": (
            "Showing that a spectrogram can be split into repeating spectra and "
            "a time activation, which is a step toward polyphony."
        ),
        "limitations": (
            "Unconstrained NMF does not know what a harmonic series is. The "
            "loudest bin is often an overtone, so the decoder's note F1 is a "
            "property of the decoder. Do not read it as 'NMF's transcription accuracy' "
            "and do not put it on the same ranking as Basic Pitch."
        ),
    },
    "basic_pitch": {
        "input": (
            "The waveform file. The official code resamples to 22,050 Hz mono "
            "and cuts the audio into windows of about 2 seconds."
        ),
        "steps": (
            "The ICASSP 2022 network is a convolutional model. Inside the "
            "published architecture a constant-Q transform and harmonic stacking "
            "feed convolutional layers that emit three posteriorgrams: contour, "
            "note, and onset. This demo does not train those layers. It loads "
            "the ONNX copy of the released checkpoint (nmp.onnx from basic-pitch "
            "0.4.0) and calls basic_pitch.inference.predict with the library "
            "defaults: onset threshold 0.5, frame threshold 0.3, minimum note "
            "length 127.7 ms, Melodia post-processing on."
        ),
        "output": "Note events (start, end, MIDI pitch, amplitude) and a MIDI file.",
        "suitable": (
            "Multi-pitch note transcription on CPU, including chords. It is "
            "most reliable on single-instrument audio. On monophonic files the "
            "notes can also be sampled onto the 10 ms grid so the pitch can be "
            "compared with YIN. That grid is note-derived, not a second pitch tracker."
        ),
        "limitations": (
            "Basic Pitch writes note events. It does not separate instrument "
            "sources and it does not assign a General MIDI program, so there "
            "is no instrument-assignment score. The paper's word "
            "'instrument-agnostic' means the same network is used for different "
            "instruments, not that it unmixes them. It was trained on other "
            "datasets; this synthetic corpus is not that test set. Python 3.12 "
            "cannot load the original TensorFlow SavedModel from this package, "
            "so the run is the official ONNX serialization of that model. "
            "The first call in a process pays an ONNX Runtime startup cost."
        ),
    },
}
