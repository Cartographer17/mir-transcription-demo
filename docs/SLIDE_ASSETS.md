# Slide assets

These files were exported for the talk. The PowerPoint was not edited. Each figure is one task. The numbers come from `outputs/metrics/comparisons/`, which is the newer comparison run, not the reviewed baseline `results.json`.

| File | What it shows | Source data |
| --- | --- | --- |
| `outputs/slides/pitch_accuracy_vs_noise.png` | Raw pitch accuracy versus noise on A1, four estimators | `outputs/metrics/comparisons/monophonic_pitch.csv` and `outputs/slides/pitch_A1.csv` |
| `outputs/slides/onset_f1_vs_noise.png` | Onset F1 versus noise for A1, B1, and C1 | `outputs/metrics/comparisons/onset_comparison.csv` and `outputs/slides/onsets.csv` |
| `outputs/slides/onset_f1.png` | Onset F1 for the A1 noise series and clean C2 | same onset CSV |
| `outputs/slides/monophonic_note_f1_vs_noise.png` | Note F1 with and without offsets, pYIN + flux versus Basic Pitch, A1 noise series | `outputs/metrics/comparisons/monophonic_pipeline.csv` and `outputs/slides/monophonic_notes.csv` |
| `outputs/slides/polyphonic_note_f1_vs_noise.png` | Note F1 without offsets, naive NMF decoder versus Basic Pitch, B1 and C1 | `outputs/metrics/comparisons/nmf_vs_basic_pitch.csv` |
| `outputs/slides/multi_instrument_notes.csv` | The C-series rows of that same note table | `outputs/metrics/comparisons/nmf_vs_basic_pitch.csv` |

Regenerate with `python scripts/make_slide_assets.py`. That script only reads existing tables. It does not rerun models.

| `outputs/slides/mt3_note_f1_vs_noise.png` | MT3 pitched-note F1 versus noise for A1, B1, and C1. Drum hits are excluded from this curve | `outputs/metrics/neural_models/mt3/scores.csv` and `outputs/slides/mt3_scores.csv` |

There is no Onsets and Frames figure. That model did not run. See `docs/NEURAL_MODELS.md`.
