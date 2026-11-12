"""Write reference MIDI and render it with FluidSynth.

The committed WAV files are the corpus that metrics were computed on.
Re-running this module with the same soundfont hash reproduces those files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from mir_demo.constants import (
    EXPECTED_SOUNDFONT_SHA256,
    FLUIDSYNTH_GAIN,
    MANIFEST_PATH,
    NOISE_SNR_DB,
    NOISE_SOURCE_IDS,
    PEAK_NORMALIZE,
    RNG_SEED_BASE,
    SAMPLE_RATE,
    SOUND_FONT_CANDIDATES,
)
from mir_demo.corpus_spec import CLEAN_EXAMPLES, assert_monophonic, iter_notes


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_soundfont() -> Path:
    for candidate in SOUND_FONT_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "FluidR3_GM.sf2 was not found. On Ubuntu or Pop!_OS install it with "
        "'sudo apt-get install fluid-soundfont-gm'. "
        f"Looked in: {', '.join(str(p) for p in SOUND_FONT_CANDIDATES)}"
    )


_SOUNDFONT_REPORT_CACHE: dict = {}


def soundfont_report(path: Path | None = None) -> dict:
    """Say whether corpus regeneration is allowed.

    Playback of the committed WAVs and the cached benchmark do not read the
    soundfont. A missing file or a different hash disables regeneration only.
    This function does not raise.
    """
    if path is None:
        try:
            path = find_soundfont()
        except FileNotFoundError:
            return {
                "regeneration": "disabled",
                "path": None,
                "sha256": None,
                "message": (
                    "FluidR3_GM.sf2 is not installed. The app is using the committed "
                    "WAV files and cached benchmark. Do not regenerate the corpus."
                ),
            }
    if not path.is_file():
        return {
            "regeneration": "disabled",
            "path": str(path),
            "sha256": None,
            "message": (
                f"Soundfont not found at {path}. The app is using the committed "
                "WAV files and cached benchmark. Do not regenerate the corpus."
            ),
        }
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _SOUNDFONT_REPORT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = sha256_file(path)
    if digest != EXPECTED_SOUNDFONT_SHA256:
        report = {
            "regeneration": "disabled",
            "path": str(path),
            "sha256": digest,
            "message": (
                "The installed FluidR3_GM file is not the build that rendered "
                f"data/audio (found {digest[:12]}…). Playback and cached scores "
                "are unchanged. Do not regenerate the corpus with this file."
            ),
        }
    else:
        report = {
            "regeneration": "available",
            "path": str(path),
            "sha256": digest,
            "message": (
                "Installed FluidR3_GM matches the corpus build. "
                "Regeneration is possible and is not part of the talk."
            ),
        }
    _SOUNDFONT_REPORT_CACHE[cache_key] = report
    return report


def fluidsynth_version() -> str:
    result = subprocess.run(
        ["fluidsynth", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    first = result.stdout.splitlines()[0].strip()
    return first


def write_midi(example: dict, path: Path) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for track in example["tracks"]:
        instrument = pretty_midi.Instrument(program=track["program"], name=track["name"])
        for note in track["notes"]:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=int(note["velocity"]),
                    pitch=int(note["pitch"]),
                    start=float(note["start"]),
                    end=float(note["end"]),
                )
            )
        midi.instruments.append(instrument)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
    return midi


def render_midi(midi_path: Path, wav_path: Path, soundfont: Path) -> None:
    """Render a stereo float WAV. Reverb and chorus are off.

    FluidSynth's file renderer writes stereo float samples at ``-r``.
    ``-R 0`` and ``-C 0`` disable reverb and chorus so the recording is
    the dry sample, not a room simulation. Gain ``-g`` is the synth gain.
    """
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "fluidsynth",
        "-ni",
        "-q",
        "-R",
        "0",
        "-C",
        "0",
        "-g",
        str(FLUIDSYNTH_GAIN),
        "-r",
        str(SAMPLE_RATE),
        "-F",
        str(wav_path),
        str(soundfont),
        str(midi_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "fluidsynth failed\n"
            f"command: {' '.join(command)}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )


def load_mono_float(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(path), always_2d=True, dtype="float64")
    mono = audio.mean(axis=1)
    return mono, int(sample_rate)


def peak_normalize(audio: np.ndarray, peak: float = PEAK_NORMALIZE) -> np.ndarray:
    current = float(np.max(np.abs(audio))) if audio.size else 0.0
    if current == 0.0:
        raise RuntimeError("Rendered audio is silent. The soundfont or MIDI did not sound.")
    return (audio / current) * peak


def add_white_noise(audio: np.ndarray, snr_db: float, seed: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Add white Gaussian noise at a target power SNR.

    SNR is ``10 * log10(sum(x**2) / sum(n**2))``. The returned measured
    value uses that same definition on the realized noise draw. The noisy
    mixture is not peak-normalized again.
    """
    signal_energy = float(np.sum(audio**2))
    if signal_energy <= 0.0:
        raise ValueError("Cannot add noise to a silent signal.")
    noise_energy = signal_energy / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=audio.shape)
    noise *= np.sqrt(noise_energy / float(np.sum(noise**2)))
    measured = 10.0 * np.log10(signal_energy / float(np.sum(noise**2)))
    mixed = audio + noise
    return mixed.astype(np.float64), float(measured), noise


def noise_seed(example_id: str) -> int:
    return int(RNG_SEED_BASE + (zlib.crc32(example_id.encode("utf-8")) % 100000))


# First sample above this fraction of the peak counts as the acoustic onset
# for alignment. This is a silence detector, not the spectral-flux algorithm
# used later as a method under test.
ALIGNMENT_PEAK_FRACTION = 1e-4
# Piano MIDI pitches and times used only to measure a constant render delay.
# They are not corpus items.
ALIGNMENT_CALIBRATION = (
    {"pitch": 60, "start": 0.0, "end": 0.6, "velocity": 90},
    {"pitch": 60, "start": 0.5, "end": 1.1, "velocity": 90},
    {"pitch": 60, "start": 1.0, "end": 1.6, "velocity": 90},
)


def first_energy_time(audio: np.ndarray, sample_rate: int, peak_fraction: float = ALIGNMENT_PEAK_FRACTION) -> float:
    """Time of the first sample whose absolute value exceeds ``peak_fraction`` of the peak."""
    audio = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak == 0.0:
        raise RuntimeError("Cannot measure an onset in a silent render.")
    index = int(np.argmax(np.abs(audio) > peak_fraction * peak))
    return index / float(sample_rate)


def render_isolated_note(
    pitch: int,
    start: float,
    end: float,
    soundfont: Path,
    directory: Path,
    velocity: int = 90,
    program: int = 0,
) -> tuple[np.ndarray, int]:
    """Render one note and return the raw mono downmix, with no trim and no normalization."""
    example = {
        "id": "alignment_probe",
        "tracks": [
            {
                "program": program,
                "name": "probe",
                "notes": [{"pitch": pitch, "start": start, "end": end, "velocity": velocity}],
            }
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    midi_path = directory / "probe.mid"
    wav_path = directory / "probe.wav"
    write_midi(example, midi_path)
    render_midi(midi_path, wav_path, soundfont)
    audio, sample_rate = load_mono_float(wav_path)
    return audio, sample_rate


def measure_alignment(soundfont: Path, work_dir: Path | None = None) -> dict:
    """Measure FluidSynth's constant onset delay and choose a trim.

    On the development VM, an isolated FluidR3 piano note does not start at
    the MIDI time. The waveform stays at zero for a few milliseconds, then
    the sample attack begins. The delay is not identical for every note
    (it moves by about 2 ms), so it is not a single buffer we can remove
    perfectly. The trim is the minimum measured delay, in samples, so the
    earliest calibration note is aligned and later notes are not cut into
    their attack by more than that spread.

    Reference MIDI times are not edited. Only leading samples are removed,
    which is a constant shift of the whole file.
    """
    work_dir = work_dir or Path("/tmp/mir-demo-alignment")
    delays = []
    for note in ALIGNMENT_CALIBRATION:
        audio, sample_rate = render_isolated_note(
            pitch=note["pitch"],
            start=note["start"],
            end=note["end"],
            soundfont=soundfont,
            directory=work_dir / f"p{note['pitch']}_t{note['start']}",
            velocity=note["velocity"],
        )
        if sample_rate != SAMPLE_RATE:
            raise RuntimeError(f"Alignment probe rendered at {sample_rate} Hz")
        onset = first_energy_time(audio, sample_rate)
        delays.append(
            {
                "pitch": note["pitch"],
                "midi_onset_s": note["start"],
                "acoustic_onset_s": onset,
                "delay_s": onset - note["start"],
                "peak_fraction": ALIGNMENT_PEAK_FRACTION,
            }
        )
    min_delay = min(item["delay_s"] for item in delays)
    if min_delay < 0.0:
        trim_samples = 0
    else:
        trim_samples = int(np.round(min_delay * SAMPLE_RATE))
    return {
        "procedure": (
            "Render three isolated Acoustic Grand Piano C4 notes at MIDI times "
            "0.0, 0.5, and 1.0 s with the corpus FluidSynth settings. "
            f"Acoustic onset is the first sample above {ALIGNMENT_PEAK_FRACTION} "
            "of the peak absolute value. trim_samples is the minimum delay, "
            "rounded to an integer sample. That many samples are dropped from "
            "the start of every corpus render before peak normalization. "
            "MIDI reference times are unchanged. Residual delay after the trim "
            "is the note-to-note spread, not a second per-file edit. "
            "Instrument attack after the first audible sample (for example the "
            "flute's slower rise) is not removed."
        ),
        "peak_fraction": ALIGNMENT_PEAK_FRACTION,
        "calibration": delays,
        "min_delay_s": float(min_delay),
        "trim_samples": int(trim_samples),
        "trim_s": float(trim_samples / SAMPLE_RATE),
    }


def apply_alignment_trim(audio: np.ndarray, trim_samples: int) -> np.ndarray:
    if trim_samples < 0:
        raise ValueError("trim_samples must be >= 0")
    if trim_samples == 0:
        return audio
    if audio.shape[0] <= trim_samples + SAMPLE_RATE // 10:
        raise RuntimeError(
            f"Refusing to trim {trim_samples} samples from a signal of length {audio.shape[0]}."
        )
    return audio[trim_samples:]


def _example_record(
    example: dict,
    midi_path: Path,
    audio_path: Path,
    audio: np.ndarray,
    sample_rate: int,
    noise_target: float | None,
    noise_measured: float | None,
    seed: int | None,
    source_id: str | None,
) -> dict:
    notes = list(iter_notes(example))
    midi_end = max(note["end"] for note in notes)
    return {
        "id": example["id"] if source_id is None else None,  # filled by caller
        "condition": example["condition"],
        "polyphony": example["polyphony"],
        "description": example["description"],
        "midi": str(midi_path.relative_to(MANIFEST_PATH.parents[1])),
        "audio": str(audio_path.relative_to(MANIFEST_PATH.parents[1])),
        "sample_rate": sample_rate,
        "n_samples": int(audio.shape[0]),
        "audio_duration_s": float(audio.shape[0] / sample_rate),
        "midi_end_s": float(midi_end),
        "peak_abs": float(np.max(np.abs(audio))),
        "noise_snr_db_target": noise_target,
        "noise_snr_db_measured": noise_measured,
        "noise_seed": seed,
        "source_example": source_id,
        "notes": notes,
        "sha256_wav": sha256_file(audio_path),
        "sha256_mid": sha256_file(midi_path),
    }


def build_corpus(force: bool = False) -> dict:
    for example in CLEAN_EXAMPLES:
        assert_monophonic(example)

    soundfont = find_soundfont()
    soundfont_hash = sha256_file(soundfont)
    if soundfont_hash != EXPECTED_SOUNDFONT_SHA256:
        raise RuntimeError(
            "Soundfont SHA-256 does not match the file this corpus was specified with.\n"
            f"path: {soundfont}\n"
            f"found:    {soundfont_hash}\n"
            f"expected: {EXPECTED_SOUNDFONT_SHA256}\n"
            "Refusing to regenerate. The Streamlit app does not need this file: "
            "it plays the committed WAVs and reads the cached metrics."
        )

    root = MANIFEST_PATH.parents[1]
    midi_dir = root / "data" / "midi"
    audio_dir = root / "data" / "audio"
    midi_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    alignment = measure_alignment(soundfont, work_dir=root / "outputs" / "tmp" / "alignment")
    trim_samples = int(alignment["trim_samples"])

    clean_audio: dict[str, np.ndarray] = {}
    records = []

    for example in CLEAN_EXAMPLES:
        midi_path = midi_dir / f"{example['id']}.mid"
        wav_path = audio_dir / f"{example['id']}.wav"
        write_midi(example, midi_path)
        raw_path = audio_dir / f".{example['id']}.stereo.wav"
        render_midi(midi_path, raw_path, soundfont)
        mono, sample_rate = load_mono_float(raw_path)
        if sample_rate != SAMPLE_RATE:
            raise RuntimeError(f"{example['id']} rendered at {sample_rate}, expected {SAMPLE_RATE}")
        mono = apply_alignment_trim(mono, trim_samples)
        normalized = peak_normalize(mono)
        sf.write(str(wav_path), normalized.astype(np.float32), sample_rate, subtype="FLOAT")
        raw_path.unlink(missing_ok=True)
        clean_audio[example["id"]] = normalized
        record = _example_record(
            example, midi_path, wav_path, normalized, sample_rate, None, None, None, None
        )
        record["id"] = example["id"]
        records.append(record)

    for source_id in NOISE_SOURCE_IDS:
        source = next(example for example in CLEAN_EXAMPLES if example["id"] == source_id)
        clean = clean_audio[source_id]
        midi_path = midi_dir / f"{source_id}.mid"
        for snr in NOISE_SNR_DB:
            noisy_id = f"{source_id}__snr{snr:02d}db"
            seed = noise_seed(noisy_id)
            mixed, measured, _noise = add_white_noise(clean, float(snr), seed)
            wav_path = audio_dir / f"{noisy_id}.wav"
            sf.write(str(wav_path), mixed.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
            record = _example_record(
                source,
                midi_path,
                wav_path,
                mixed,
                SAMPLE_RATE,
                float(snr),
                measured,
                seed,
                source_id,
            )
            record["id"] = noisy_id
            record["condition"] = "D"
            record["description"] = (
                f"White Gaussian noise added to {source_id} at a target SNR of {snr} dB. "
                f"Measured SNR is {measured:.4f} dB. "
                "SNR = 10*log10(sum of squares of the clean signal / sum of squares of the noise). "
                "The mixture was not peak-normalized."
            )
            records.append(record)

    version = fluidsynth_version()
    manifest = {
        "sample_rate": SAMPLE_RATE,
        "synthesis": {
            "engine": "fluidsynth",
            "engine_version": version,
            "command_flags": {
                "gain": FLUIDSYNTH_GAIN,
                "reverb": 0,
                "chorus": 0,
                "sample_rate": SAMPLE_RATE,
                "fast_render": True,
                "no_shell": True,
                "no_midi_in": True,
            },
            "soundfont_path_on_build_machine": str(soundfont),
            "soundfont_filename": soundfont.name,
            "soundfont_package": "fluid-soundfont-gm 3.1-5.3 (Ubuntu/Pop!_OS apt package)",
            "soundfont_sha256": soundfont_hash,
            "soundfont_license": (
                "MIT, Frank Wen, as quoted by the Debian copyright file for "
                "fluid-soundfont-gm. See docs/licenses/FLUIDR3_GM.txt."
            ),
            "channels_rendered": 2,
            "downmix": "arithmetic mean of the two rendered channels",
            "peak_normalize_clean": PEAK_NORMALIZE,
            "wav_subtype": "FLOAT",
            "wav_dtype": "float32",
            "mono": True,
            "note": (
                "Audio is longer than midi_end_s because the soundfont has a release tail "
                "after note-off. Reference offsets are the MIDI note-off times, not the "
                "end of the acoustic decay. Reverb and chorus were disabled."
            ),
        },
        "alignment": alignment,
        "noise": {
            "distribution": "white Gaussian, independent samples, zero mean",
            "snr_definition": "10*log10(sum(clean**2) / sum(noise**2))",
            "levels_db": list(NOISE_SNR_DB),
            "applied_to": list(NOISE_SOURCE_IDS),
            "renormalized_after_mixing": False,
            "seed_formula": "20261112 + (crc32(example_id) % 100000)",
        },
        "examples": records,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {MANIFEST_PATH}. Run `python scripts/build_corpus.py` first."
        )
    return json.loads(MANIFEST_PATH.read_text())


def load_example_audio(example: dict) -> tuple[np.ndarray, int]:
    root = MANIFEST_PATH.parents[1]
    path = root / example["audio"]
    audio, sample_rate = sf.read(str(path), always_2d=False, dtype="float64")
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError(f"{path} is not mono.")
    if int(sample_rate) != int(example["sample_rate"]):
        raise ValueError(
            f"{path} sample rate {sample_rate} does not match the manifest "
            f"({example['sample_rate']})."
        )
    return audio, int(sample_rate)


def require_fluidsynth() -> str:
    if shutil.which("fluidsynth") is None:
        raise FileNotFoundError(
            "fluidsynth is not on PATH. Install it with "
            "'sudo apt-get install fluidsynth fluid-soundfont-gm'."
        )
    return fluidsynth_version()
