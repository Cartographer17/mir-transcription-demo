# Install and run

The commands were written for the development VM (Ubuntu 24.04, Python 3.12.3) and for a System76 laptop on Pop!_OS, which uses the same `apt` packages. Timings in `docs/AUDIT.md` were measured on the VM, not on that laptop.

## Once, with a network connection

From the repository root:

```bash
chmod +x setup.sh start.sh
./setup.sh
```

`setup.sh` installs `python3.12-venv`, FluidSynth, and the MIT-licensed FluidR3_GM soundfont (`fluid-soundfont-gm`), creates `.venv`, installs `requirements.txt`, then installs `basic-pitch==0.4.0` with `--no-deps`. The ONNX checkpoint is already in `models/basic_pitch/nmp.onnx`. The script checks its SHA-256 and the soundfont SHA-256. It does not download a model.

Python must be 3.12. The published Basic Pitch 0.4.0 package asks for `tensorflow<2.15.1`, which has no Python 3.12 wheel. The demo uses the ONNX file from that same package instead.

## In class, including offline

```bash
./start.sh
```

That runs Streamlit on `http://localhost:8501`. It reads `data/` and `outputs/`. It does not download weights.

Optional checks:

```bash
source .venv/bin/activate
python -m pytest -q
```

Re-rendering the corpus is optional and needs the matching soundfont:

```bash
source .venv/bin/activate
python scripts/build_corpus.py
python scripts/run_benchmarks.py
```

Do not re-render with a different soundfont. The expected FluidR3_GM SHA-256 is in `mir_demo/constants.py` and `docs/licenses/FLUIDR3_GM.txt`.

## What you should see

The sidebar opens on **Cached genuine results**. The top of the page says **CACHED GENUINE RESULT**. That view is the one to use if the room network is down or a live model is slow.

**Live inference** runs the selected method after the button press and labels the page **LIVE INFERENCE**.

**Illustrative math example** builds a sinusoid in the browser process. It is not a score.
