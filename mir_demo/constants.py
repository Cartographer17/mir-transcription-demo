"""Fixed experimental settings.

These values are part of the measurement definition. Changing them changes
the numbers in ``outputs/metrics`` and must be recorded in ``docs/AUDIT.md``.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_RATE = 22050
HOP_LENGTH = 220  # 10.0 ms at 22050 Hz
FRAME_LENGTH = 2048
N_FFT = 2048
WINDOW = "hann"

# Pitch search range for autocorrelation, YIN, and pYIN.
# C2 (about 65.4 Hz) through C6 (about 1046.5 Hz).
PITCH_FMIN_HZ = 65.0
PITCH_FMAX_HZ = 1046.5

# YIN absolute threshold on the cumulative mean normalized difference
# function, as in de Cheveigné and Kawahara (2002). A frame is treated as
# unvoiced when no trough falls below this value.
YIN_THRESHOLD = 0.1

# Normalized autocorrelation peak required to call a frame voiced.
# Chosen before looking at corpus scores and held fixed.
AUTOCORR_VOICING_THRESHOLD = 0.4

# Frames with RMS below this are unvoiced for the classical pitch trackers.
# 1e-3 is far below the 0.8 peak normalization of the clean corpus.
SILENCE_RMS = 1e-3

# Spectral-flux peak picker. See mir_demo.onset for the definition.
FLUX_LOCAL_RADIUS = 5  # frames, 50 ms at the 10 ms hop
FLUX_PEAK_FRACTION = 0.3  # fraction of the maximum residual flux

# NMF. Rank 8 is the scored decomposition. The rank sweep is only a
# reconstruction-error curve, not a second transcription system.
NMF_RANK = 8
NMF_RANK_SWEEP = (2, 4, 8, 16)
NMF_MAX_ITER = 400
NMF_TOL = 1e-4
NMF_RANDOM_STATE = 0

# mir_eval 0.8.2 defaults used everywhere in this demo.
CENT_TOLERANCE = 50.0
ONSET_TOLERANCE_S = 0.05
NOTE_ONSET_TOLERANCE_S = 0.05
NOTE_PITCH_TOLERANCE_CENTS = 50.0
NOTE_OFFSET_RATIO = 0.2
NOTE_OFFSET_MIN_TOLERANCE_S = 0.05

# Basic Pitch 0.4.0 predict() defaults. Do not retune them on this corpus.
BASIC_PITCH_ONSET_THRESHOLD = 0.5
BASIC_PITCH_FRAME_THRESHOLD = 0.3
BASIC_PITCH_MINIMUM_NOTE_LENGTH_MS = 127.70
BASIC_PITCH_MELODIA_TRICK = True

# Synthesis.
FLUIDSYNTH_GAIN = 0.5
PEAK_NORMALIZE = 0.8
SOUND_FONT_CANDIDATES = (
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    REPO_ROOT / "data" / "soundfonts" / "FluidR3_GM.sf2",
)
# SHA-256 of the FluidR3_GM.sf2 file used to render the committed corpus.
# Ubuntu package fluid-soundfont-gm 3.1-5.3.
EXPECTED_SOUNDFONT_SHA256 = (
    "74594e8f4250680adf590507a306655a299935343583256f3b722c48a1bc1cb0"
)

# Official ONNX serialization shipped in basic-pitch 0.4.0.
BASIC_PITCH_ONNX = REPO_ROOT / "models" / "basic_pitch" / "nmp.onnx"
EXPECTED_ONNX_SHA256 = (
    "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
)

MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
METRICS_PATH = REPO_ROOT / "outputs" / "metrics" / "results.json"
METRICS_CSV_PATH = REPO_ROOT / "outputs" / "metrics" / "results.csv"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

NOISE_SNR_DB = (20, 10, 0)
NOISE_SOURCE_IDS = (
    "A1_scale_piano",
    "B1_block_chords",
    "C1_piano_bass",
)
RNG_SEED_BASE = 20261112

INSTRUMENT_NAMES = {
    0: "Acoustic Grand Piano",
    32: "Acoustic Bass",
    73: "Flute",
}
