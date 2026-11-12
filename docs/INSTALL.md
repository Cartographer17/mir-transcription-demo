# Install and run

Measured environment: Ubuntu 24.04, CPython 3.12.3, recorded in `docs/AUDIT.md`. Those timings are not the System76 laptop. The laptop steps below were written for Pop!_OS and were not executed on a Pop!_OS machine. `./setup.sh --check` was run on the Ubuntu VM: it selected `/usr/bin/python3.12` and did not modify `/usr/bin/python3`.

`./setup.sh` never changes the system default interpreter. It creates `.venv` from a 3.12 binary.

## Pop!_OS 24.04

Python 3.12 is in the default archives. Installing the `python3.12` package does not retarget `/usr/bin/python3`.

```bash
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv
python3 --version
python3.12 --version
cd mir-transcription-demo
chmod +x setup.sh start.sh
./setup.sh
.venv/bin/python scripts/warmup.py
./start.sh
```

`fluidsynth` and `fluid-soundfont-gm` are optional. If apt cannot install them, or the soundfont hash does not match, setup prints a warning and continues. The app plays `data/audio` and reads `outputs/metrics`.

## Fresh install of tag `presentation-v1` on Pop!_OS 22.04

These commands were not run on a Pop!_OS machine. The development VM is Ubuntu 24.04, where `python3` is already 3.12 and `./setup.sh` was run. On Pop!_OS 22.04, `python3` is 3.10. Do not run `update-alternatives`. Do not replace `/usr/bin/python3`.

`ffmpeg` is not required. The talk plays committed WAV files. `fluidsynth` and `fluid-soundfont-gm` are optional: `./setup.sh` tries to install them and continues if they are missing. The synthesized piano files under `outputs/presentation_demo/` are already in the tag. `libsndfile1` is what the `soundfile` package uses to read those WAVs. `git` is required to clone.

```bash
python3 --version
sudo apt-get update
sudo apt-get install -y git libsndfile1
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv
python3 --version
python3.12 --version
gh auth login
gh repo clone Cartographer17/mir-transcription-demo
cd mir-transcription-demo
git fetch --tags
git checkout presentation-v1
./setup.sh
./start.sh
```

`./setup.sh` selects `python3.12`, creates `.venv` with that binary, runs `pip install -r requirements.txt`, then `pip install "basic-pitch==0.4.0" --no-deps`. It does not change `/usr/bin/python3`. After the two version commands, `python3` should still be 3.10 and `python3.12` should be 3.12.

If `gh` is not logged in, clone with SSH instead of `gh repo clone`:

```bash
git clone git@github.com:Cartographer17/mir-transcription-demo.git
```

The deadsnakes and `gh auth login` steps were not executed on the Ubuntu 24.04 VM.

## Check out and verify tag `presentation-v1`

```bash
cd mir-transcription-demo
git fetch --tags
git checkout presentation-v1
git rev-parse HEAD
git rev-parse presentation-v1^{}
git status --short
sha256sum outputs/metrics/results.csv outputs/metrics/results.json
.venv/bin/python -m pytest -q
```

Expected hashes:

- `outputs/metrics/results.csv` `c5c20eaa938d6fa84ad579e5a008f99c07ee236dd3c81e0af4252d7ec8738d44`
- `outputs/metrics/results.json` `14ec5eb43468770aefe083553961df8a174ce9cac7feeda093dcfe6c0b1cbef1`

`git rev-parse HEAD` and `git rev-parse presentation-v1^{}` should print the same commit. This repository has no annotated-tag signature to check with `git tag -v`. `git status --short` should be empty. If `.venv` is missing, run `./setup.sh` first. The pytest line was run on the Ubuntu 24.04 VM against the tag after it was created. It was not run on Pop!_OS.

## Pop!_OS 22.04, shorter form already in this file

`python3` on 22.04 is 3.10. Leave that binary in place. Python 3.12 is not in the default 22.04 archives. This deadsnakes sequence was not run on the development VM:

```bash
python3 --version
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv
python3 --version
python3.12 --version
cd mir-transcription-demo
./setup.sh
.venv/bin/python scripts/warmup.py
./start.sh
```

After those commands, `python3 --version` should still report 3.10 and `python3.12 --version` should report 3.12. `./setup.sh` uses `python3.12`.

If you do not want a PPA, install a user-local 3.12 with uv. This installer was also not run on the VM:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# open a new shell so ~/.local/bin is on PATH
uv python install 3.12
cd mir-transcription-demo
PYTHON="$(uv python find 3.12)" ./setup.sh
```

`pyenv` is accepted the same way: once `pyenv which python3.12` works, `./setup.sh` selects it.

A binary you already trust:

```bash
PYTHON=/path/to/python3.12 ./setup.sh
```

## What setup does

1. Selects a 3.12 interpreter (`python3.12`, then `python3` if it is 3.12, then `uv python find 3.12`, then `pyenv which python3.12`).
2. If none of those exist and apt has a `python3.12` package, installs `python3.12` and `python3.12-venv` only. No `update-alternatives`.
3. Creates `.venv` with that interpreter, installs `requirements.txt`, then `basic-pitch==0.4.0` with `--no-deps`.
4. Checks the ONNX file hash. A mismatch stops setup, because the checkpoint must be the committed file. It does not download a replacement.
5. Reports the soundfont. A missing file or a different hash prints `SOUNDFONT_REGENERATION=disabled` and does not stop setup.

Check the choice without installing:

```bash
./setup.sh --check
SOUNDFONT_PATH=/tmp/not-the-font.sf2 ./setup.sh --check
```

The second command must exit 0 and print `SOUNDFONT_REGENERATION=disabled`.

`scripts/warmup.py` is optional. It runs in its own process and exits. pYIN may reuse a numba cache later. The ONNX session does not stay open for Streamlit, so the first live Basic Pitch click can still be slow. Show the cached rows.

## In class, including with Wi-Fi off

```bash
./start.sh
```

Streamlit serves `http://localhost:8501` from local files. The sidebar opens on **Cached genuine results**.

Do not run `python scripts/run_benchmarks.py` or `python scripts/build_corpus.py` in the room. The benchmark is already in `outputs/`. Regeneration is refused when the soundfont hash does not match, and it is unnecessary when the hash does match.

## Why 3.12

`basic-pitch` 0.4.0 depends on `tensorflow<2.15.1` for its SavedModel. That TensorFlow pin has no Python 3.12 wheel. This demo does not use that SavedModel. It loads the ONNX file shipped in the same package. The pins in `requirements.txt` were resolved on 3.12.
