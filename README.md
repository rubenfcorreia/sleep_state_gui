# Sleep State GUI and Scoring

PyQt6 GUI plus offline scorer for mouse sleep/wake states.

- GUI: `sleep_state_gui.py`
- Scoring pipeline: `sleep_score.py`

## Install

Use Python 3.9+ and install:

- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `opencv-python`
- `PyQt6`

The code expects your data paths to be resolved by `organise_paths.find_paths(user_id, exp_id)`.

## Start the GUI

```bash
python sleep_state_gui.py
```

## Quick workflow

1. Enter `User ID` and `Exp ID`.
2. Click **Load Data**.
3. If sleep-state data is missing/outdated, run **Run Sleep Scoring**.
4. Review traces/videos and adjust thresholds.
5. Click **Rescore** (or enable **Auto rescore** in threshold mode).
6. Edit state labels manually if needed.
7. Click **Save scoring**.

## What the GUI can do

### Data loading and scoring

- Loads existing sleep-state file from:
  - `<processed_exp_dir>/sleep_score/sleep_state.pickle`
  - or simulation mode: `<processed_exp_dir>/sleep_score/sleep_state_sim.pickle`
- Runs full scoring from raw/simulated data.
- Supports simulation mode (`sample_data/*.npz`) using the `_sim` suffix.

### Playback and navigation

- Timeline slider at 10 Hz.
- Play/Stop controls.
- Jump to typed time (seconds).
- Jump to current view center.
- Matplotlib zoom/pan toolbar.

### Eye videos and pupil overlay

- Show/hide videos.
- Show/hide pupil overlay.
- Motion smoothing control (seconds).
- Double-click left/right eye video to set a crop (zoom region).
- Double-click again to clear that eye crop.
- Eye crop settings are saved and restored per experiment.

### Plot controls

- Line visibility checkboxes (all enabled by default):
  - Left pupil
  - Right pupil
  - EMG
  - Wheel
  - Motion
  - EEG
  - Low-freq
  - Ratio
  - State
- Pupil diameter traces shown when available (left/right selectable independently, clipped at 80th percentile).
- Wheel and motion axes are centered around zero.

### NREM pupil substates

- Pupil substates are not created automatically for every ExpID.
- Click **NREM pupil scoring** to open one combined preview and review window. Enter multiple ExpIDs from the same animal, including recordings from different days, and choose **Preview selected ExpIDs** to pool their valid NREM pupil diameters. Choose **Apply** to update the current ExpID in memory for review, then choose **Save NREM pupil scoring** to write the shared sextile cutoffs and per-frame categories to every selected ExpID. Mixed-animal selections are rejected.
- Before creation, the window shows pupil-detection coverage, the proposed NREM histogram, sextile cutoffs, and category counts.
- Creation is a manual decision; sparse detection produces a warning but is never silently applied.
- After creation, the same window shows the saved distribution and provides access to NREM substate review with filters and Previous/Next bout navigation.
- Creating or recreating scoring asks you to save sleep-state edits first; review can be opened before saving so you can inspect current edits.
- Valid left/right pupil diameters are averaged per eye frame, with one-eye fallback when needed.
- The distribution is divided into six sextiles: extra-small (S1), small (S2), medium (S3 and S4), big (S5), and extra-big (S6). Exact cutoff values use deterministic lower-inclusive boundaries.
- Pupil categories are substates layered on top of the normal sleep-state classification; they do not replace `state_epoch` or `state_10hz`.
- The aligned substate mask uses `-1` for every non-NREM frame and every NREM frame without valid pupil data.
- Saved scoring files store the creation status, pupil substate array, aligned diameters, and sextile metadata separately from the sleep-state labels.

### Pupil-assisted sleep addon

- Click **Run pupil calibration** after loading sleep scoring data to calculate radius-based pupil evidence without changing the canonical EEG/EMG labels.
- Left/right radii are averaged when both are valid, with one-eye fallback. Missing, occluded, tracking-failure, and out-of-range samples are retained in the saved quality mask.
- Pupil velocity is calculated only across adjacent valid eye frames.
- REM support requires small pupil radius, compatible pupil velocity, sleep-state context, and persistence for at least min_sleep_state_sec; velocity alone never creates REM.
- In pupil-only scoring, wheel locomotion above locomotion_threshold is the only behavioral evidence that directly assigns **active wake**. Face motion is stored as a separate movement/conflict flag: it can block automatic REM assignment and trigger review, but it does not by itself assign active wake.
- When no face-motion threshold is supplied, the threshold is estimated from the signal as median + 3 × MAD. Face motion blocks automatic REM, but pupil-radius evidence still determines whether the non-REM result is NREM, quiet wake, or unassigned.
- EEG/EMG scoring remains independent: its active-wake rule uses wheel locomotion and EMG activity, not the pupil-video face-motion metric.
- Invalid pupil data never imply wake or sleep. Existing EEG/EMG labels remain the fallback.
- Results are saved under pupil_classifier, including radius, velocity, quality, confidence, movement evidence, disagreement, calibration, and replacement-preview arrays. Movement evidence is stored separately for wheel-active, face-motion, and combined movement flags.

#### Pupil calibration

- **Run pupil calibration** calculates radius-based pupil evidence. After calibration exists, the button becomes **Pupil calibration** and opens the calibration window.
- Calibration controls include pooled state cut-offs for REM, NREM, and quiet wake. **Apply** saves the shared cut-offs to all selected calibration ExpIDs and refreshes the pupil and combined results; **Reset** restores the calculated values.
- Cut-off examples are pooled across all selected calibration ExpIDs. They are selected by pupil radius relative to the selected cut-off:
  - **Smaller radius than cut-off** uses valid samples with radius < cut-off.
  - **Larger radius than cut-off** uses valid samples with radius >= cut-off.
- The examples are not temporal before/after samples. Each card shows the corresponding single eye frame, pooled radius, ExpID, timestamp, source state, and selected eye.
- The selected ExpID changes only the individual radius trace; it does not restrict the pooled examples.

#### Sleep-state review

- **Sleep-state review** is a separate button from **Pupil calibration** and opens a compact review window with **Disagreements** and **Unassigned states** tabs.
- The Disagreements tab reviews EEG/pupil conflicts on 10-second epochs. It shows EEG, pupil, current combined state, review status, and pupil movement sources (wheel, face motion, or none).
- **Show in main viewer** moves the main timeline and graphs to the selected epoch while preserving the current zoom.
- **Keep EEG**, **Keep pupil**, and **Set unassigned** update the reviewed combined classification and automatically advance to the next disagreement.
- The Unassigned states tab is unlocked only after every disagreement has a decision. It then lists all epochs whose reviewed combined state is unassigned, including epochs deliberately set unassigned during disagreement review.
- Unassigned review shows the EEG state, pupil state, current state, and pupil unassigned reason. It supports **Use EEG**, **Use pupil**, manual **REM**, **NREM**, **Quiet wake**, **Active wake**, and **Keep unassigned** decisions, with automatic advance after each decision.
- Decisions are persisted per epoch with their selected source and final state. The obsolete REM-candidate navigation/confirmation section is no longer part of the calibration workflow.

#### Classification modes

- Available modes are **EEG/EMG**, **Pupil-only**, **Combined**, and **Reviewed combined**.
- **Pupil-only** applies pupil classifications explicitly and archives the prior EEG/EMG arrays for restoration.
- **Combined** accepts epochs where EEG/EMG and pupil agree and marks conflicts for review. Missing or unassigned EEG/pupil states remain unassigned rather than being treated as agreement.
- **Reviewed combined** applies the decisions made in Sleep-state review. Decisions are persisted per epoch with their selected source (EEG, pupil, manual, or unassigned) and final state.
- Without a trusted REM reference, pupil-only scoring does not assign REM; ambiguous periods use state -1 with an unassigned reason.

### Spectrogram display controls

- Saturation percentile input for 0-20 Hz view.
- Manual min/max percentile sliders for spectrogram color scaling.
- Manual slider changes override automatic saturation mapping.

### State editing

- **Selection mode**:
  - Drag-select a time span.
  - Assign state via buttons (or numeric shortcuts).
- **Threshold mode**:
  - Drag horizontal threshold lines on plots.
  - Use threshold sliders.
  - Use threshold text boxes.

### Threshold management

- Editable thresholds:
  - EMG RMS threshold
  - Low-frequency threshold
  - Theta ratio threshold
  - Locomotion threshold
- Per-threshold **Revert** button (back to last saved value).
- Global **Revert thresholds** button.
- Slider ranges auto-expand if you manually enter out-of-range values.

### Exclusion modes

The GUI provides two mutually exclusive exclusion modes:

- Neither option selected: normal classification, PCA, threshold estimation, and plotting.
- **Exclude locomotion epochs**: excludes locomotion epochs from EEG-derived threshold/PCA distributions.
- **Exclude broadband artifact epochs**: detects unusually high broadband power in either EEG or EMG and excludes those 10 s epochs from PCA, automatic thresholds, and relevant plots.

Selecting one option automatically clears the other. In broadband-artifact mode, an artifact epoch with locomotion is classified as **Active wake** (`0`); an artifact epoch without locomotion is **Unassigned** (`-1`). The same mode is available in the combined-`expIDs` threshold window and is applied per experiment before pooling. Spectrogram display saturation is a separate visualization control.

### Band configuration

- Editable scoring bands:
  - Delta band low/high
  - Theta band low/high
  - Low-freq max (Hz)
- If band settings change, **Rescore** triggers full scoring rerun.

## Classification logic

Per 10 s epoch (`score_from_epoch_features`), states are assigned in this order:

1. If locomotion (`wheel_speed_mean`) > `locomotion_threshold` -> **Active wake** (`0`)
2. Else if low-freq power >= `low_freq_threshold` -> **NREM** (`2`)
3. Else if theta/delta ratio >= `theta_ratio_threshold` and EMG < `emg_rms_threshold` -> **REM** (`3`)
4. Else if EMG >= `emg_rms_threshold` -> **Active wake** (`0`)
5. Else -> **Quiet wake** (`1`)

When broadband-artifact exclusion is enabled, artifact labels override the normal result after this classification: locomotion artifacts become Active wake (`0`), and non-locomotion artifacts become Unassigned (`-1`).

Defaults include:

- `locomotion_threshold = 0.05`
- `theta_ratio_threshold` auto-estimated when scoring
- `low_freq_max_hz = 20.0`

## Output file location and format

### Main output

Saved as a Python pickle dictionary:

- Real data: `<processed_exp_dir>/sleep_score/sleep_state.pickle`
- Sim mode: `<processed_exp_dir>/sleep_score/sleep_state_sim.pickle`

### Key fields

- `state_epoch`, `state_epoch_t`: classified state per 10 s epoch and epoch center times.
- `state_10hz`, `state_10hz_t`: nearest-neighbor interpolated state timeline at 10 Hz.
- `state_labels`: numeric state labels, including `-1` for unassigned artifact periods.
- `broadband_artifact_mask`: boolean artifact mask at 10 s epoch resolution.
- `exclude_locomotion_epochs`, `exclude_broadband_artifacts`: persisted exclusion-mode settings.
- Thresholds:
  - `emg_rms_threshold`
  - `theta_ratio_threshold` (also mirrored as `theta_delta_ratio_threshold`)
  - `low_freq_threshold` (also mirrored as `delta_power_threshold`)
  - `locomotion_threshold`
- Band metadata:
  - `delta_band`
  - `theta_band`
  - `low_freq_max_hz`
- Traces:
  - `eeg_10hz`, `emg_10hz`, `emg_rms_10hz`, `wheel_10hz`, `face_motion_10hz`
  - each with corresponding `*_t` time vectors
- Spectrogram:
  - `eeg_spectrogram`
  - `eeg_spectrogram_freqs`
  - `eeg_spectrogram_t`
- Cached rescoring features:
  - `epoch_features`
- Eye zoom persistence:
  - `left_video_crop`
  - `right_video_crop`
- NREM pupil substates:
  - `pupil_nrem_scoring_created`: whether the user explicitly created NREM pupil scoring for the ExpID.
  - `pupil_nrem_diameter`: pupil diameter aligned to `eye_frame_times`.
  - `pupil_nrem_category`: aligned substate mask (`-1` non-NREM/invalid, `0` extra-small, `1` small, `2` medium, `3` big, `4` extra-big).
  - `pupil_nrem_sextiles`: S1 through S5 cutoff values defining six equal-distribution bands; S3 and S4 are grouped as medium.
  - `pupil_nrem_category_labels`
  - `pupil_nrem_analysis_version`

## Batch scoring (without GUI)

```python
from sleep_score import run_sleep_scoring

sleep_state = run_sleep_scoring(
    user_id="pmateosaparicio",
    exp_id="2025-06-12_04_ESPM135",
    delta_band=(1.0, 4.0),
    theta_band=(5.0, 10.0),
    low_freq_max_hz=20.0,
    simulated_npz=None,     # or path to sample_data/*.npz
    filename_suffix="",    # use "_sim" for simulated
    exclude_locomotion_epochs=False,
    exclude_broadband_artifacts=False,
)
```

## Notes

- `state_epoch_t` / `state_10hz_t` are in experiment timeline seconds and align plotting/state assignment to timeline time.
- State arrays use `int8`; unassigned is represented by `-1`, not `999`.
- Broadband artifact detection is recording-relative and can flag an artifact in either EEG or EMG.
- `2026-11-02_02_ESRC039` is an artifact-containing validation recording; `2026-01-14_03_ESRC023` is a clean control.
- `sleep_score/face_motion.npy` is used as a cache for computed face-motion data when available.
