# Cross-Session Robust and Energy-Aware EMG Gesture Recognition on a Microcontroller

Code and firmware for cross-session sEMG gesture recognition with INT8 quantization and on-device calibration on an ESP32 microcontroller.

Data: NinaPro DB6 (https://ninapro.hevs.ch/instructions/DB6.html). Raw `.mat` files are not included in this repository.

## Structure

- `src/emg/config.py` - sampling rate, windowing, gesture classes, calibration budgets
- `src/emg/data.py` - causal bandpass/notch filtering and time-domain feature extraction
- `src/emg/models.py` - z-score normalization, LDA, and compact MLP (16-32)
- `src/emg/quantization.py` - symmetric INT8 quantization and integer inference
- `src/emg/calibration.py` - no-cal, re-normalization, prototypes, and last-layer fine-tuning
- `src/emg/experiments.py` - RQ1, re-normalization, board methods, and RQ4 channel/window studies
- `src/emg/export.py` - C header generator (`model_data.h`) for ESP32
- `src/emg/summary.py` - across-subject aggregation and Wilcoxon tests with Holm correction
- `notebooks/01_features.ipynb` - download DB6 and extract features for all 10 subjects
- `notebooks/02_experiments.ipynb` - run single-subject experiments and export `model_data.h`
- `notebooks/03_all_subjects.ipynb` - run across-subject evaluation and statistical tests
- `firmware/emg_esp32/emg_esp32.ino` - Arduino sketch for on-device inference and calibration

## Workflow

1. Run `notebooks/01_features.ipynb` in Colab to save `features_S1.npz` .. `features_S10.npz` to Google Drive.
2. Run `notebooks/03_all_subjects.ipynb` to generate across-subject summaries and Wilcoxon tests.
3. Run `notebooks/02_experiments.ipynb` to generate `model_data.h` for a selected subject.
4. Place `model_data.h` into `firmware/emg_esp32/`, flash `emg_esp32.ino` to ESP32, and open Serial Monitor at 115200 baud.