# Like-for-like note tables

Generated from the CSVs below. MT3 drum counts are a column on the same row as F1.
These are this corpus only.

## monophonic_notes.csv

| objective | example_id | snr | method | f1_without_offsets | f1_with_offsets | mean_abs_onset_error_s | mean_abs_offset_error_s | n_reference | n_estimated | n_drum_notes | runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| monophonic_notes | A1_scale_piano | clean | pyin_plus_spectral_flux | 0.966 | 0.966 | 0.003 | 0.020 | 15 | 14 | 0 | 2.160 |
| monophonic_notes | A2_melody_rests | clean | pyin_plus_spectral_flux | 1.000 | 0.500 | 0.006 | 0.303 | 6 | 6 | 0 | 1.607 |
| monophonic_notes | A3_leaps | clean | pyin_plus_spectral_flux | 1.000 | 0.875 | 0.004 | 0.128 | 8 | 8 | 0 | 1.391 |
| monophonic_notes | A1_scale_piano__snr20db | 20 dB | pyin_plus_spectral_flux | 0.929 | 0.929 | 0.003 | 0.020 | 15 | 13 | 0 | 2.192 |
| monophonic_notes | A1_scale_piano__snr10db | 10 dB | pyin_plus_spectral_flux | 1.000 | 1.000 | 0.003 | 0.035 | 15 | 15 | 0 | 2.125 |
| monophonic_notes | A1_scale_piano__snr00db | 0 dB | pyin_plus_spectral_flux | 0.720 | 0.320 | 0.004 | 0.126 | 15 | 10 | 0 | 2.149 |
| monophonic_notes | A1_scale_piano | clean | basic_pitch | 0.968 | 0.774 | 0.007 | 0.075 | 15 | 16 | 0 | 0.638 |
| monophonic_notes | A2_melody_rests | clean | basic_pitch | 1.000 | 0.333 | 0.007 | 0.252 | 6 | 6 | 0 | 0.055 |
| monophonic_notes | A3_leaps | clean | basic_pitch | 0.842 | 0.421 | 0.006 | 0.114 | 8 | 11 | 0 | 0.052 |
| monophonic_notes | A1_scale_piano__snr20db | 20 dB | basic_pitch | 0.968 | 0.903 | 0.009 | 0.043 | 15 | 16 | 0 | 0.087 |
| monophonic_notes | A1_scale_piano__snr10db | 10 dB | basic_pitch | 1.000 | 0.933 | 0.006 | 0.038 | 15 | 15 | 0 | 0.087 |
| monophonic_notes | A1_scale_piano__snr00db | 0 dB | basic_pitch | 0.968 | 0.710 | 0.007 | 0.090 | 15 | 16 | 0 | 0.095 |
| monophonic_notes | A1_scale_piano | clean | mt3 | 1.000 | 1.000 | 0.001 | 0.005 | 15 | 15 | 0 | nan |
| monophonic_notes | A2_melody_rests | clean | mt3 | 1.000 | 1.000 | 0.005 | 0.010 | 6 | 6 | 0 | nan |
| monophonic_notes | A3_leaps | clean | mt3 | 1.000 | 1.000 | 0.000 | 0.001 | 8 | 8 | 0 | nan |
| monophonic_notes | A1_scale_piano__snr20db | 20 dB | mt3 | 1.000 | 1.000 | 0.002 | 0.002 | 15 | 15 | 26 | nan |
| monophonic_notes | A1_scale_piano__snr10db | 10 dB | mt3 | 1.000 | 1.000 | 0.001 | 0.002 | 15 | 15 | 37 | nan |
| monophonic_notes | A1_scale_piano__snr00db | 0 dB | mt3 | 0.938 | 0.938 | 0.002 | 0.008 | 15 | 17 | 66 | nan |
| monophonic_notes | A1_scale_piano | clean | onsets_and_frames | 1.000 | 1.000 | 0.019 | 0.036 | 15 | 15 | 0 | 2.147 |
| monophonic_notes | A2_melody_rests | clean | onsets_and_frames | 1.000 | 1.000 | 0.017 | 0.026 | 6 | 6 | 0 | 1.356 |
| monophonic_notes | A3_leaps | clean | onsets_and_frames | 1.000 | 0.875 | 0.018 | 0.090 | 8 | 8 | 0 | 1.316 |
| monophonic_notes | A1_scale_piano__snr20db | 20 dB | onsets_and_frames | 1.000 | 1.000 | 0.015 | 0.036 | 15 | 15 | 0 | 1.426 |
| monophonic_notes | A1_scale_piano__snr10db | 10 dB | onsets_and_frames | 1.000 | 1.000 | 0.017 | 0.038 | 15 | 15 | 0 | 1.571 |
| monophonic_notes | A1_scale_piano__snr00db | 0 dB | onsets_and_frames | 0.556 | 0.556 | 0.021 | 0.035 | 15 | 39 | 0 | 1.665 |

## polyphonic_piano_notes.csv

| objective | example_id | snr | method | f1_without_offsets | f1_with_offsets | mean_abs_onset_error_s | mean_abs_offset_error_s | n_reference | n_estimated | n_drum_notes | runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| polyphonic_piano_notes | B1_block_chords | clean | nmf_naive_decoder | 0.500 | 0.100 | 0.026 | 0.748 | 12 | 8 | 0 | 0.886 |
| polyphonic_piano_notes | B2_two_voices | clean | nmf_naive_decoder | 0.741 | 0.370 | 0.013 | 0.212 | 15 | 12 | 0 | 0.179 |
| polyphonic_piano_notes | B3_staggered_chord | clean | nmf_naive_decoder | 0.615 | 0.000 | 0.014 | 1.132 | 6 | 7 | 0 | 0.264 |
| polyphonic_piano_notes | B1_block_chords__snr20db | 20 dB | nmf_naive_decoder | 0.400 | 0.000 | 0.017 | 0.756 | 12 | 8 | 0 | 0.317 |
| polyphonic_piano_notes | B1_block_chords__snr10db | 10 dB | nmf_naive_decoder | 0.320 | 0.000 | 0.027 | 0.365 | 12 | 13 | 0 | 0.180 |
| polyphonic_piano_notes | B1_block_chords__snr00db | 0 dB | nmf_naive_decoder | 0.308 | 0.000 | 0.022 | 0.781 | 12 | 14 | 0 | 0.209 |
| polyphonic_piano_notes | B1_block_chords | clean | basic_pitch | 0.774 | 0.645 | 0.010 | 0.057 | 12 | 19 | 0 | 0.104 |
| polyphonic_piano_notes | B2_two_voices | clean | basic_pitch | 0.882 | 0.706 | 0.008 | 0.104 | 15 | 19 | 0 | 0.121 |
| polyphonic_piano_notes | B3_staggered_chord | clean | basic_pitch | 0.706 | 0.118 | 0.009 | 0.873 | 6 | 11 | 0 | 0.116 |
| polyphonic_piano_notes | B1_block_chords__snr20db | 20 dB | basic_pitch | 0.857 | 0.857 | 0.008 | 0.055 | 12 | 16 | 0 | 0.108 |
| polyphonic_piano_notes | B1_block_chords__snr10db | 10 dB | basic_pitch | 0.889 | 0.444 | 0.008 | 0.216 | 12 | 15 | 0 | 0.125 |
| polyphonic_piano_notes | B1_block_chords__snr00db | 0 dB | basic_pitch | 0.889 | 0.296 | 0.008 | 0.411 | 12 | 15 | 0 | 0.100 |
| polyphonic_piano_notes | B1_block_chords | clean | mt3 | 1.000 | 1.000 | 0.002 | 0.005 | 12 | 12 | 0 | nan |
| polyphonic_piano_notes | B2_two_voices | clean | mt3 | 1.000 | 0.933 | 0.005 | 0.040 | 15 | 15 | 0 | nan |
| polyphonic_piano_notes | B3_staggered_chord | clean | mt3 | 1.000 | 1.000 | 0.000 | 0.011 | 6 | 6 | 0 | nan |
| polyphonic_piano_notes | B1_block_chords__snr20db | 20 dB | mt3 | 1.000 | 1.000 | 0.007 | 0.007 | 12 | 12 | 0 | nan |
| polyphonic_piano_notes | B1_block_chords__snr10db | 10 dB | mt3 | 0.857 | 0.857 | 0.003 | 0.033 | 12 | 9 | 57 | nan |
| polyphonic_piano_notes | B1_block_chords__snr00db | 0 dB | mt3 | 0.632 | 0.632 | 0.009 | 0.066 | 12 | 7 | 17 | nan |
| polyphonic_piano_notes | B1_block_chords | clean | onsets_and_frames | 1.000 | 1.000 | 0.011 | 0.027 | 12 | 12 | 0 | 1.296 |
| polyphonic_piano_notes | B2_two_voices | clean | onsets_and_frames | 1.000 | 1.000 | 0.017 | 0.034 | 15 | 15 | 0 | 1.289 |
| polyphonic_piano_notes | B3_staggered_chord | clean | onsets_and_frames | 1.000 | 1.000 | 0.018 | 0.040 | 6 | 6 | 0 | 1.262 |
| polyphonic_piano_notes | B1_block_chords__snr20db | 20 dB | onsets_and_frames | 0.960 | 0.960 | 0.013 | 0.027 | 12 | 13 | 0 | 1.289 |
| polyphonic_piano_notes | B1_block_chords__snr10db | 10 dB | onsets_and_frames | 0.889 | 0.889 | 0.011 | 0.030 | 12 | 15 | 0 | 1.509 |
| polyphonic_piano_notes | B1_block_chords__snr00db | 0 dB | onsets_and_frames | 0.706 | 0.647 | 0.010 | 0.103 | 12 | 22 | 0 | 1.280 |

## multi_instrument_notes.csv

| objective | example_id | snr | method | f1_without_offsets | f1_with_offsets | mean_abs_onset_error_s | mean_abs_offset_error_s | n_reference | n_estimated | n_drum_notes | runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multi_instrument_notes | C1_piano_bass | clean | basic_pitch | 0.889 | 0.815 | 0.007 | 0.059 | 12 | 15 | 0 | 0.114 |
| multi_instrument_notes | C2_flute_piano | clean | basic_pitch | 0.667 | 0.455 | 0.010 | 0.250 | 28 | 38 | 0 | 0.152 |
| multi_instrument_notes | C1_piano_bass__snr20db | 20 dB | basic_pitch | 0.923 | 0.923 | 0.007 | 0.037 | 12 | 14 | 0 | 0.104 |
| multi_instrument_notes | C1_piano_bass__snr10db | 10 dB | basic_pitch | 0.923 | 0.692 | 0.006 | 0.085 | 12 | 14 | 0 | 0.107 |
| multi_instrument_notes | C1_piano_bass__snr00db | 0 dB | basic_pitch | 0.750 | 0.250 | 0.010 | 0.311 | 12 | 12 | 0 | 0.130 |
| multi_instrument_notes | C1_piano_bass | clean | mt3 | 0.609 | 0.609 | 0.004 | 0.010 | 12 | 11 | 0 | nan |
| multi_instrument_notes | C2_flute_piano | clean | mt3 | 0.923 | 0.808 | 0.008 | 0.058 | 28 | 24 | 0 | nan |
| multi_instrument_notes | C1_piano_bass__snr20db | 20 dB | mt3 | 0.667 | 0.667 | 0.003 | 0.008 | 12 | 12 | 20 | nan |
| multi_instrument_notes | C1_piano_bass__snr10db | 10 dB | mt3 | 0.636 | 0.636 | 0.000 | 0.001 | 12 | 10 | 13 | nan |
| multi_instrument_notes | C1_piano_bass__snr00db | 0 dB | mt3 | 0.696 | 0.696 | 0.008 | 0.040 | 12 | 11 | 36 | nan |

