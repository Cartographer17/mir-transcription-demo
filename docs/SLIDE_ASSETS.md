# Slide assets

These files were exported for the talk. The PowerPoint was not edited. Each figure is one task. Do not paste the numbers onto one leaderboard.

Regenerate the plots with `python scripts/make_slide_assets.py`. That script only reads existing tables. It does not rerun models. The joined note tables come from `python scripts/build_like_for_like.py`, which also only reads.

| File | What it shows | Source data |
| --- | --- | --- |
| `outputs/slides/pitch_accuracy_vs_noise.png` | Raw pitch accuracy versus noise on A1 | `outputs/metrics/comparisons/monophonic_pitch.csv` and `outputs/slides/pitch_A1.csv` |
| `outputs/slides/onset_f1_vs_noise.png` | Onset F1 versus noise for A1, B1, and C1 | `outputs/metrics/comparisons/onset_comparison.csv` and `outputs/slides/onsets.csv` |
| `outputs/slides/onset_f1.png` | Onset F1 for the A1 noise series and clean C2 | same onset CSV |
| `outputs/slides/monophonic_note_f1_vs_noise.png` | Note F1 with and without offsets, pYIN + flux versus Basic Pitch, A1 noise series | `outputs/metrics/comparisons/monophonic_pipeline.csv` and `outputs/slides/monophonic_notes.csv` |
| `outputs/slides/polyphonic_note_f1_vs_noise.png` | Note F1 without offsets, naive NMF decoder versus Basic Pitch, B1 and C1 | `outputs/metrics/comparisons/nmf_vs_basic_pitch.csv` |
| `outputs/slides/multi_instrument_notes.csv` | The C-series rows of that comparison, before MT3 was joined | `outputs/metrics/comparisons/nmf_vs_basic_pitch.csv` |
| `outputs/slides/mt3_note_f1_vs_noise.png` | MT3 pitched-note F1 versus noise. Drum hits are not in the curve | `outputs/metrics/neural_models/mt3/scores.csv` |
| `outputs/slides/mt3_pitched_f1_and_drum_counts.png` | The same F1, with the drum count annotated on each point, and the counts plotted beside it | `outputs/metrics/neural_models/mt3/scores.csv` and `outputs/slides/mt3_scores.csv` |
| `outputs/slides/piano_note_f1_by_method.png` | A1 and B1 note F1 versus noise for every method that was scored on that clip, including Onsets and Frames | `outputs/metrics/like_for_like/monophonic_notes.csv` and `polyphonic_piano_notes.csv` |
| `outputs/slides/method_taxonomy.png` | Transform, feature, decomposition, pipeline, neural model | No numeric series. The labels match `docs/METHOD_NOTES.md` |
| `outputs/slides/audio_to_midi_workflow.png` | WAV, STFT, feature or network, notes, MIDI | No numeric series. The A1 workflow view in the app uses `data/audio/A1_scale_piano.wav` and `outputs/predictions/A1_scale_piano/basic_pitch.mid` |
| `outputs/slides/like_for_like.md` | The three joined note tables, with `n_drum_notes` on the MT3 rows | `outputs/metrics/like_for_like/*.csv` |
| `outputs/slides/synthetic_vs_real_onsets.png` | Onset F1 only: synthetic A1 and B1 versus two MAESTRO excerpts | `outputs/metrics/comparisons/onset_comparison.csv` and `outputs/real_audio/scores.csv` |
| `outputs/slides/synthetic_vs_real_notes.png` | Note F1 only, without and with offsets. MT3 drum counts are annotated. Synthetic column is clean B1 | `outputs/metrics/comparisons/nmf_vs_basic_pitch.csv`, `outputs/metrics/neural_models/onsets_and_frames/scores.csv`, `outputs/metrics/neural_models/mt3/scores.csv`, `outputs/real_audio/scores.csv` |
| `outputs/real_audio/bach_bwv850_2017/figures/` | Spectrogram, onset bar, note bar, and one piano roll per method for the Bach excerpt | `outputs/real_audio/bach_bwv850_2017/scores.csv` and `excerpt.wav` |
| `outputs/real_audio/chopin_op15_no1_2015/figures/` | The same figures for the Chopin excerpt | `outputs/real_audio/chopin_op15_no1_2015/scores.csv` and `excerpt.wav` |

Talk outline these figures support: acoustics and representations (workflow, spectrogram in the app), traditional methods (pitch, onset, taxonomy), neural architectures (taxonomy and `docs/METHOD_NOTES.md`), pretrained systems (`docs/MODEL_CARDS.md`), and the per-objective benchmarks (`docs/BENCHMARK_SUMMARY.md`).

The audience view is the Streamlit page **Presentation demo**, not a slide. It plays `outputs/real_audio/<excerpt>/excerpt.wav` and shows a cursor over a spectrogram and the two piano rolls. Cached note F1 comes from `outputs/real_audio/scores.csv`. Piano renders of the reference and of each prediction are in `outputs/presentation_demo/<excerpt>/`. They are labeled synthesized MIDI, not the original recording. Provenance is `outputs/presentation_demo/PROVENANCE.json`.
