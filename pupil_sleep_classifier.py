"""Pupil-derived sleep-state evidence for sleep ExpIDs.

This module deliberately does not replace the canonical EEG/EMG labels.  It
creates quality-aware pupil evidence and a conservative replacement preview.
All pupil measurements remain in the radius units produced by the eye
detector.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import signal


PUPIL_UNKNOWN = -1
PUPIL_ACTIVE_WAKE = 0
PUPIL_QUIET_WAKE = 1
PUPIL_NREM = 2
PUPIL_REM = 3
PUPIL_NOT_VISIBLE = 4

RADIUS_BAND_LABELS = ("small", "medium", "large", "extra_large")

QUALITY_VALID = 0
QUALITY_OCCLUDED = 1
QUALITY_TRACKING_FAILURE = 2
QUALITY_OUT_OF_RANGE = 3
QUALITY_MISSING = 4

UNASSIGNED_PUPIL_NOT_VISIBLE = "pupil_not_visible"
UNASSIGNED_TRACKING_FAILURE = "tracking_failure"
UNASSIGNED_OUT_OF_RANGE = "out_of_range"
UNASSIGNED_AMBIGUOUS = "ambiguous_sleep_wake"
UNASSIGNED_REM_UNCALIBRATED = "rem_uncalibrated"
UNASSIGNED_INSUFFICIENT_CALIBRATION = "insufficient_calibration"

QUALITY_LABELS = {
    QUALITY_VALID: "valid",
    QUALITY_OCCLUDED: "occluded_or_not_visible",
    QUALITY_TRACKING_FAILURE: "tracking_failure",
    QUALITY_OUT_OF_RANGE: "out_of_range",
    QUALITY_MISSING: "missing",
}


def _as_1d(values, dtype=float):
    arr = np.asarray(values, dtype=dtype).reshape(-1)
    return arr


def _nearest_resample(source_t, source_values, target_t, fill_value=np.nan):
    source_t = _as_1d(source_t)
    source_values = _as_1d(source_values)
    target_t = _as_1d(target_t)
    out = np.full(target_t.shape, fill_value, dtype=source_values.dtype if source_values.size else float)
    n = min(source_t.size, source_values.size)
    if n == 0 or target_t.size == 0:
        return out
    times = source_t[:n]
    values = source_values[:n]
    finite = np.isfinite(times)
    if not np.any(finite):
        return out
    times = times[finite]
    values = values[finite]
    order = np.argsort(times)
    times = times[order]
    values = values[order]
    indices = np.searchsorted(times, target_t, side="left").clip(0, times.size - 1)
    previous = np.maximum(indices - 1, 0)
    use_previous = np.abs(target_t - times[previous]) < np.abs(target_t - times[indices])
    indices[use_previous] = previous[use_previous]
    in_range = np.isfinite(target_t) & (target_t >= times[0]) & (target_t <= times[-1])
    out[in_range] = values[indices[in_range]]
    return out


def _smooth_valid_runs(values, valid, window=11):
    values = _as_1d(values)
    valid = _as_1d(valid, dtype=bool) & np.isfinite(values)
    output = np.full(values.shape, np.nan, dtype=float)
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return output
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[breaks + 1]]
    stops = np.r_[indices[breaks] + 1, indices[-1] + 1]
    for start, stop in zip(starts, stops):
        run = values[start:stop]
        if run.size < 3:
            output[start:stop] = run
            continue
        win = min(int(window), run.size if run.size % 2 else run.size - 1)
        if win < 3:
            output[start:stop] = run
        else:
            poly = min(2, win - 1)
            output[start:stop] = signal.savgol_filter(run, win, poly, mode="nearest")
    return output


def combine_pupil_radius(
    eye_times,
    left_radius,
    right_radius,
    *,
    max_radius: Optional[float] = None,
    smooth_window: int = 11,
):
    """Combine detector radii and return radius, velocity, quality, validity."""
    eye_times = _as_1d(eye_times)
    left = _as_1d(left_radius)
    right = _as_1d(right_radius)
    n = eye_times.size
    radius = np.full(n, np.nan, dtype=float)
    quality = np.full(n, QUALITY_MISSING, dtype=np.int8)
    if n == 0:
        return {
            "radius": radius,
            "radius_smoothed": radius.copy(),
            "velocity": radius.copy(),
            "quality": quality,
            "valid_mask": np.zeros(0, dtype=bool),
        }

    left_aligned = np.full(n, np.nan, dtype=float)
    right_aligned = np.full(n, np.nan, dtype=float)
    left_aligned[: min(n, left.size)] = left[:n]
    right_aligned[: min(n, right.size)] = right[:n]
    left = left_aligned
    right = right_aligned
    left_valid = np.isfinite(left) & (left > 0)
    right_valid = np.isfinite(right) & (right > 0)
    both = left_valid & right_valid
    radius[both] = (left[both] + right[both]) / 2.0
    radius[left_valid & ~right_valid] = left[left_valid & ~right_valid]
    radius[right_valid & ~left_valid] = right[right_valid & ~left_valid]
    quality[np.isfinite(radius)] = QUALITY_VALID

    if max_radius is not None and np.isfinite(max_radius):
        too_large = np.isfinite(radius) & (radius > float(max_radius))
        quality[too_large] = QUALITY_OUT_OF_RANGE
        radius[too_large] = np.nan

    finite_times = np.isfinite(eye_times)
    quality[~finite_times] = QUALITY_MISSING
    radius[~finite_times] = np.nan
    valid = quality == QUALITY_VALID
    smoothed = _smooth_valid_runs(radius, valid, window=smooth_window)
    velocity = np.full(n, np.nan, dtype=float)
    valid_indices = np.flatnonzero(valid & np.isfinite(smoothed))
    if valid_indices.size >= 2:
        for current, previous in zip(valid_indices[1:], valid_indices[:-1]):
            dt = eye_times[current] - eye_times[previous]
            if np.isfinite(dt) and dt > 0 and current == previous + 1:
                velocity[current] = (smoothed[current] - smoothed[previous]) / dt
    return {
        "radius": radius,
        "radius_smoothed": smoothed,
        "velocity": velocity,
        "quality": quality,
        "valid_mask": valid,
    }


def assign_radius_bands(radius, cutoffs):
    """Assign valid radii to four bands separated by three cut-offs."""
    radius = _as_1d(radius)
    cutoffs = np.sort(_as_1d(cutoffs))
    output = np.full(radius.size, -1, dtype=np.int8)
    valid = np.isfinite(radius) & (radius > 0)
    if cutoffs.size != 3 or not np.all(np.isfinite(cutoffs)):
        return output
    output[valid & (radius < cutoffs[0])] = 0
    output[valid & (radius >= cutoffs[0]) & (radius < cutoffs[1])] = 1
    output[valid & (radius >= cutoffs[1]) & (radius < cutoffs[2])] = 2
    output[valid & (radius >= cutoffs[2])] = 3
    return output


def _best_state_boundary(lower, upper, min_valid_samples=20):
    """Choose a threshold separating two labelled radius distributions."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    lower = lower[np.isfinite(lower) & (lower > 0)]
    upper = upper[np.isfinite(upper) & (upper > 0)]
    if lower.size < int(min_valid_samples) or upper.size < int(min_valid_samples):
        return np.nan
    values = np.unique(np.r_[lower, upper])
    if values.size < 2:
        return np.nan
    candidates = (values[:-1] + values[1:]) / 2.0
    errors = np.array([
        np.count_nonzero(lower > threshold) + np.count_nonzero(upper <= threshold)
        for threshold in candidates
    ])
    return float(candidates[int(np.argmin(errors))])


def derive_state_cutoffs(radius, state_labels, min_valid_samples=20):
    """Derive ordered REM/NREM/quiet-wake radius boundaries."""
    radius = _as_1d(radius)
    states = _as_1d(state_labels, dtype=int)
    n = min(radius.size, states.size)
    valid = np.isfinite(radius[:n]) & (radius[:n] > 0)
    rem = radius[:n][valid & (states[:n] == PUPIL_REM)]
    nrem = radius[:n][valid & (states[:n] == PUPIL_NREM)]
    quiet = radius[:n][valid & (states[:n] == PUPIL_QUIET_WAKE)]
    rem_nrem = _best_state_boundary(rem, nrem, min_valid_samples)
    nrem_quiet = _best_state_boundary(nrem, quiet, min_valid_samples)
    quiet_upper = float(np.nanpercentile(quiet, 95.0)) if quiet.size >= int(min_valid_samples) else np.nan
    values = np.asarray([rem_nrem, nrem_quiet, quiet_upper], dtype=float)
    available = np.isfinite(values)
    if np.any(available):
        finite_values = values[available]
        values[available] = np.maximum.accumulate(finite_values)
        # Make the available boundaries strictly increasing without inventing
        # a threshold for a state that had insufficient calibration samples.
        previous = -np.inf
        for idx, value in enumerate(values):
            if np.isfinite(value):
                values[idx] = max(float(value), previous + np.finfo(float).eps)
                previous = values[idx]
    return {
        "state_cutoffs": values.tolist(),
        "rem_cutoff": float(values[0]),
        "nrem_cutoff": float(values[1]),
        "quiet_wake_cutoff": float(values[2]),
        "state_cutoff_source": "labelled_state_boundaries",
        "state_sample_counts": {
            "rem": int(rem.size), "nrem": int(nrem.size), "quiet_wake": int(quiet.size)
        },
    }


def _state_band_summary(radius, state_labels, cutoffs):
    radius = _as_1d(radius)
    states = _as_1d(state_labels, dtype=int)
    n = min(radius.size, states.size)
    bands = assign_radius_bands(radius[:n], cutoffs)
    state_ids = (PUPIL_QUIET_WAKE, PUPIL_NREM, PUPIL_REM)
    counts = {str(state): [int(np.count_nonzero((states[:n] == state) & (bands == band))) for band in range(4)] for state in state_ids}
    probabilities = {}
    for state in state_ids:
        values = np.asarray(counts[str(state)], dtype=float)
        total = float(values.sum())
        probabilities[str(state)] = (values / total if total else np.zeros(4, dtype=float)).tolist()
    return counts, probabilities, bands


def build_pupil_calibration(
    radius,
    velocity,
    *,
    state_labels=None,
    nrem_mask=None,
    nrem_sextiles=None,
    exp_ids=None,
    animal_id=None,
    percentile_cutoffs=(25.0, 50.0, 75.0),
    min_valid_samples=20,
):
    """Build pooled radius-band and REM thresholds from quality-filtered data."""
    radius = _as_1d(radius)
    velocity = _as_1d(velocity)
    valid_radius = radius[np.isfinite(radius) & (radius > 0)]
    if valid_radius.size < int(min_valid_samples):
        raise ValueError("insufficient valid pupil-radius samples for calibration")
    percentiles = np.asarray(percentile_cutoffs, dtype=float).reshape(-1)
    if percentiles.size != 3 or not np.all(np.isfinite(percentiles)):
        raise ValueError("percentile_cutoffs must contain three finite values")
    percentiles = np.sort(np.clip(percentiles, 0.0, 100.0))
    cutoffs = np.nanpercentile(valid_radius, percentiles).astype(float)
    threshold_source = "pooled_valid_radius_percentiles"
    if np.any(np.diff(cutoffs) <= 0):
        cutoffs = np.maximum.accumulate(cutoffs + np.arange(3, dtype=float) * np.finfo(float).eps)

    if state_labels is None:
        if nrem_mask is not None:
            state_labels = np.where(_as_1d(nrem_mask, dtype=bool), PUPIL_NREM, -1)
        else:
            state_labels = np.full(radius.size, -1, dtype=int)
    states = _as_1d(state_labels, dtype=int)
    state_counts, state_probabilities, _ = _state_band_summary(radius, states, cutoffs)
    state_cutoff_result = derive_state_cutoffs(radius, states, min_valid_samples)
    rem_mask = states[:min(states.size, radius.size)] == PUPIL_REM
    rem_values = radius[:min(states.size, radius.size)][rem_mask & np.isfinite(radius[:min(states.size, radius.size)])]
    rem_values = rem_values[rem_values > 0]
    abs_velocity = np.abs(velocity[np.isfinite(velocity)])
    rem_anchor = rem_values.size >= int(min_valid_samples)
    if rem_anchor:
        rem_radius_threshold = float(np.nanpercentile(rem_values, 75.0))
    else:
        rem_radius_threshold = float("nan")
    velocity_threshold = float(np.nanpercentile(abs_velocity, 75.0)) if abs_velocity.size else float("nan")
    return {
        "animal_id": animal_id,
        "exp_ids": list(exp_ids or []),
        "percentile_cutoffs": percentiles.tolist(),
        # Keep radius_cutoffs for older saved results; new code uses the
        # biologically labelled state_cutoffs below.
        "radius_cutoffs": cutoffs.tolist(),
        "calculated_radius_cutoffs": cutoffs.tolist(),
        "state_cutoffs": list(state_cutoff_result["state_cutoffs"]),
        "rem_cutoff": state_cutoff_result["rem_cutoff"],
        "nrem_cutoff": state_cutoff_result["nrem_cutoff"],
        "quiet_wake_cutoff": state_cutoff_result["quiet_wake_cutoff"],
        "state_cutoff_source": state_cutoff_result["state_cutoff_source"],
        "state_sample_counts": state_cutoff_result["state_sample_counts"],
        "small_radius_threshold": float(state_cutoff_result["rem_cutoff"]),
        "sleep_radius_threshold": float(cutoffs[0]),
        "rem_radius_threshold": rem_radius_threshold,
        "rem_threshold_source": "rem_anchor_75th_percentile" if rem_anchor else "unavailable",
        "velocity_threshold": velocity_threshold,
        "threshold_source": threshold_source,
        "state_band_counts": state_counts,
        "state_band_probabilities": state_probabilities,
        "rem_anchor_samples": int(rem_values.size),
        "rem_enabled": bool(rem_anchor and np.isfinite(velocity_threshold)),
        "min_valid_samples": int(min_valid_samples),
        "valid_radius_samples": int(valid_radius.size),
        "analysis_version": 4,
    }

def apply_radius_cutoffs(calibration, radius, state_labels, cutoffs):
    """Return a calibration copy with user-edited radius cut-offs applied."""
    values = np.sort(_as_1d(cutoffs))
    if values.size != 3 or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0):
        raise ValueError("radius cut-offs must be three strictly increasing finite values")
    counts, probabilities, _ = _state_band_summary(radius, state_labels, values)
    updated = dict(calibration)
    updated["radius_cutoffs"] = values.tolist()
    updated["applied_radius_cutoffs"] = values.tolist()
    # Legacy radius-band cut-offs remain supported separately from the
    # biologically labelled state boundaries.
    updated["small_radius_threshold"] = float(values[0])
    updated["sleep_radius_threshold"] = float(values[0])
    updated["state_band_counts"] = counts
    updated["state_band_probabilities"] = probabilities
    updated["analysis_version"] = 3
    return updated


def apply_state_cutoffs(calibration, cutoffs):
    """Return calibration with manually edited REM/NREM/quiet-wake boundaries."""
    values = np.asarray(cutoffs, dtype=float).reshape(-1)
    if values.size != 3 or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0) or np.any(values <= 0):
        raise ValueError("state cut-offs must be three strictly increasing positive values")
    updated = dict(calibration)
    updated["state_cutoffs"] = values.tolist()
    updated["rem_cutoff"] = float(values[0])
    updated["nrem_cutoff"] = float(values[1])
    updated["quiet_wake_cutoff"] = float(values[2])
    updated["radius_cutoffs"] = values.tolist()
    updated["small_radius_threshold"] = float(values[0])
    updated["sleep_radius_threshold"] = float(values[0])
    updated["applied_state_cutoffs"] = values.tolist()
    updated["rem_radius_threshold"] = float(values[0])
    updated["rem_enabled"] = True
    updated["state_cutoff_source"] = "manual_review"
    updated["analysis_version"] = 4
    return updated


def apply_rem_threshold(calibration, threshold):
    """Return a calibration copy with an independently edited REM threshold."""
    value = float(threshold)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("REM radius threshold must be a positive finite value")
    updated = dict(calibration)
    updated["rem_radius_threshold"] = value
    updated["applied_rem_radius_threshold"] = value
    updated["rem_enabled"] = True
    updated["rem_threshold_source"] = "manual_review"
    updated["analysis_version"] = 4
    return updated


def _keep_runs(mask, min_length):
    mask = _as_1d(mask, dtype=bool)
    output = np.zeros(mask.size, dtype=bool)
    if mask.size == 0:
        return output
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return output
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[breaks + 1]]
    stops = np.r_[indices[breaks], indices[-1]] + 1
    for start, stop in zip(starts, stops):
        if stop - start >= int(min_length):
            output[start:stop] = True
    return output


def _epoch_reduce(times, values, epoch_times, reducer="median"):
    times = _as_1d(times)
    values = _as_1d(values)
    epoch_times = _as_1d(epoch_times)
    output = np.full(epoch_times.size, np.nan, dtype=float)
    if epoch_times.size == 0 or times.size == 0 or values.size == 0:
        return output
    edges = np.empty(epoch_times.size + 1, dtype=float)
    if epoch_times.size == 1:
        edges[:] = [epoch_times[0] - 5.0, epoch_times[0] + 5.0]
    else:
        edges[1:-1] = (epoch_times[:-1] + epoch_times[1:]) / 2.0
        edges[0] = epoch_times[0] - (edges[1] - epoch_times[0])
        edges[-1] = epoch_times[-1] + (epoch_times[-1] - edges[-2])
    for idx in range(epoch_times.size):
        selected = values[(times >= edges[idx]) & (times < edges[idx + 1])]
        selected = selected[np.isfinite(selected)]
        if selected.size:
            output[idx] = float(np.nanmean(selected) if reducer == "mean" else np.nanmedian(selected))
    return output


def classify_pupil_sleep(
    eye_times,
    left_radius,
    right_radius,
    state_10hz_t,
    state_10hz,
    state_epoch_t,
    state_epoch,
    calibration,
    *,
    min_sleep_state_sec=20.0,
    epoch_len_sec=10.0,
    nrem_sextiles=None,
):
    """Generate pupil evidence without changing the supplied canonical states."""
    combined = combine_pupil_radius(eye_times, left_radius, right_radius)
    eye_times = _as_1d(eye_times)
    radius = combined["radius"]
    velocity = combined["velocity"]
    quality = combined["quality"]
    valid = combined["valid_mask"]
    state_10hz_t = _as_1d(state_10hz_t)
    state_10hz = _as_1d(state_10hz, dtype=int)
    state_epoch_t = _as_1d(state_epoch_t)
    state_epoch = _as_1d(state_epoch, dtype=int)
    state_at_eye = _nearest_resample(state_10hz_t, state_10hz, eye_times, fill_value=-1).astype(int)

    small_threshold = float(calibration["small_radius_threshold"])
    rem_threshold = float(calibration.get("rem_radius_threshold", np.nan))
    velocity_threshold = float(calibration.get("velocity_threshold", np.nan))
    small = valid & np.isfinite(radius) & (radius <= small_threshold)
    rem_low = valid & np.isfinite(radius) & np.isfinite(rem_threshold) & (radius <= rem_threshold)
    phasic = valid & np.isfinite(velocity) & np.isfinite(velocity_threshold) & (np.abs(velocity) >= velocity_threshold)
    sleep_context = np.isin(state_at_eye, [2, 3])
    # Radius below the REM cut-off is the primary evidence. Velocity is
    # retained as supporting evidence/confidence rather than a hard gate.
    rem_candidate_eye = rem_low & sleep_context
    sample_rate = 10.0
    min_samples = max(1, int(np.ceil(float(min_sleep_state_sec) * sample_rate)))
    rem_supported_10hz = _keep_runs(
        _nearest_resample(eye_times, rem_candidate_eye.astype(np.int8), state_10hz_t, fill_value=0).astype(bool),
        min_samples,
    )
    pupil_state_10hz = np.full(state_10hz_t.size, PUPIL_UNKNOWN, dtype=np.int8)
    pupil_state_10hz[rem_supported_10hz] = PUPIL_REM
    not_visible_10hz = _nearest_resample(eye_times, (quality != QUALITY_VALID).astype(np.int8), state_10hz_t, fill_value=1).astype(bool)
    pupil_state_10hz[(pupil_state_10hz == PUPIL_UNKNOWN) & not_visible_10hz] = PUPIL_NOT_VISIBLE

    pupil_state_epoch = np.full(state_epoch_t.size, PUPIL_UNKNOWN, dtype=np.int8)
    for idx, center in enumerate(state_epoch_t):
        if state_10hz_t.size == 0:
            continue
        distance = np.abs(state_10hz_t - center)
        nearby = np.isfinite(distance) & (distance <= float(epoch_len_sec) / 2.0)
        if np.any(pupil_state_10hz[nearby] == PUPIL_REM):
            pupil_state_epoch[idx] = PUPIL_REM
        elif np.any(pupil_state_10hz[nearby] == PUPIL_NOT_VISIBLE):
            pupil_state_epoch[idx] = PUPIL_NOT_VISIBLE

    replacement_epoch = state_epoch.copy()
    replacement_epoch[pupil_state_epoch == PUPIL_REM] = 3
    radius_10hz = _nearest_resample(eye_times, radius, state_10hz_t)
    velocity_10hz = _nearest_resample(eye_times, velocity, state_10hz_t)
    quality_10hz = _nearest_resample(eye_times, quality, state_10hz_t, fill_value=QUALITY_MISSING).astype(np.int8)
    confidence_10hz = np.zeros(state_10hz_t.size, dtype=float)
    confidence_10hz[small_10hz := (radius_10hz <= small_threshold) & np.isfinite(radius_10hz)] += 0.5
    confidence_10hz[phasic_10hz := np.abs(velocity_10hz) >= velocity_threshold] += 0.5
    confidence_10hz[~np.isfinite(radius_10hz) | (quality_10hz != QUALITY_VALID)] = 0.0
    disagreement_10hz = rem_supported_10hz & (state_10hz != 3)
    disagreement_epoch = (pupil_state_epoch == PUPIL_REM) & (state_epoch != 3)
    nrem_category = np.full(eye_times.size, -1, dtype=np.int8)
    thresholds = np.asarray(nrem_sextiles, dtype=float).reshape(-1) if nrem_sextiles is not None else np.array([])
    nrem_eye = state_at_eye == 2
    if thresholds.size >= 5:
        nrem_category[nrem_eye & valid & (radius <= thresholds[0])] = 0
        nrem_category[nrem_eye & valid & (radius > thresholds[0]) & (radius <= thresholds[1])] = 1
        nrem_category[nrem_eye & valid & (radius > thresholds[1]) & (radius <= thresholds[3])] = 2
        nrem_category[nrem_eye & valid & (radius > thresholds[3]) & (radius <= thresholds[4])] = 3
        nrem_category[nrem_eye & valid & (radius > thresholds[4])] = 4
    return {
        "radius": radius,
        "radius_smoothed": combined["radius_smoothed"],
        "velocity": velocity,
        "quality": quality,
        "valid_mask": valid,
        "state_at_eye": state_at_eye,
        "nrem_category": nrem_category,
        "radius_10hz": radius_10hz,
        "velocity_10hz": velocity_10hz,
        "quality_10hz": quality_10hz,
        "pupil_state_10hz": pupil_state_10hz,
        "pupil_state_epoch": pupil_state_epoch,
        "confidence_10hz": confidence_10hz,
        "disagreement_10hz": disagreement_10hz,
        "disagreement_epoch": disagreement_epoch,
        "replacement_preview_10hz": np.where(
            rem_supported_10hz & np.isin(state_10hz, [2, 3]), 3, state_10hz
        ).astype(np.int8),
        "replacement_preview_epoch": replacement_epoch.astype(np.int8),
        "epoch_radius": _epoch_reduce(eye_times, radius, state_epoch_t),
        "epoch_velocity": _epoch_reduce(eye_times, velocity, state_epoch_t),
        "epoch_valid_fraction": _epoch_reduce(eye_times, valid.astype(float), state_epoch_t, reducer="mean"),
        "calibration": dict(calibration),
        "analysis_version": 1,
    }



def _epoch_mode(values, times, epoch_times, epoch_len_sec):
    values = _as_1d(values, dtype=int)
    times = _as_1d(times)
    epoch_times = _as_1d(epoch_times)
    output = np.full(epoch_times.size, PUPIL_UNKNOWN, dtype=np.int8)
    half = float(epoch_len_sec) / 2.0
    for idx, center in enumerate(epoch_times):
        selected = values[(times >= center - half) & (times < center + half)]
        selected = selected[selected >= 0]
        if selected.size:
            unique, counts = np.unique(selected, return_counts=True)
            output[idx] = np.int8(unique[int(np.argmax(counts))])
    return output


def combine_epoch_states(eeg_state, pupil_state):
    """Conservatively fuse aligned EEG/EMG and pupil epoch labels."""
    eeg = _as_1d(eeg_state, dtype=int)
    pupil = _as_1d(pupil_state, dtype=int)
    n = min(eeg.size, pupil.size)
    eeg, pupil = eeg[:n], pupil[:n]
    combined = np.full(n, PUPIL_UNKNOWN, dtype=np.int8)
    agreement = (eeg == pupil) & (eeg >= 0)
    combined[agreement] = eeg[agreement].astype(np.int8)
    disagreement = (eeg >= 0) & (pupil >= 0) & (eeg != pupil)
    return {"state": combined, "agreement": agreement,
            "disagreement": disagreement, "needs_review": combined == PUPIL_UNKNOWN}


def apply_epoch_review_decisions(state_epoch, review_decisions):
    """Overlay persisted epoch-level review decisions on a state array."""
    state = np.asarray(state_epoch, dtype=np.int8).copy()
    for decision in review_decisions or []:
        if not isinstance(decision, dict) or decision.get("epoch_index") is None:
            continue
        try:
            index = int(decision["epoch_index"])
            value = int(decision.get("state", PUPIL_UNKNOWN))
        except (TypeError, ValueError):
            continue
        if 0 <= index < state.size:
            state[index] = value
    return state


def classify_pupil_only(
    eye_times,
    left_radius,
    right_radius,
    epoch_t,
    *,
    output_10hz_t=None,
    calibration,
    wheel_t=None,
    wheel=None,
    face_motion_t=None,
    face_motion=None,
    locomotion_threshold=0.05,
    face_motion_threshold=None,
    min_sleep_state_sec=20.0,
    epoch_len_sec=10.0,
):
    """Classify pupil evidence without EEG/EMG state input.

    Wheel locomotion can assign pupil-only active wake. Face motion is exposed
    as movement/conflict evidence and blocks automatic REM, but does not by
    itself assign active wake.
    """
    combined = combine_pupil_radius(eye_times, left_radius, right_radius)
    eye_times = _as_1d(eye_times)
    epoch_t = _as_1d(epoch_t)
    radius = combined["radius"]
    velocity = combined["velocity"]
    quality = combined["quality"]
    valid = combined["valid_mask"]
    cutoffs = np.asarray(calibration.get("state_cutoffs", calibration.get("radius_cutoffs", [])), dtype=float)
    bands = assign_radius_bands(radius, cutoffs)
    velocity_threshold = float(calibration.get("velocity_threshold", np.nan))
    rem_threshold = float(calibration.get("rem_cutoff", calibration.get("rem_radius_threshold", np.nan)))
    nrem_threshold = float(calibration.get("nrem_cutoff", cutoffs[1] if cutoffs.size > 1 else np.nan))
    quiet_threshold = float(calibration.get("quiet_wake_cutoff", cutoffs[2] if cutoffs.size > 2 else np.nan))
    rem_enabled = bool(calibration.get("rem_enabled", False)) and np.isfinite(rem_threshold)

    wheel_t = _as_1d(wheel_t) if wheel_t is not None else np.array([])
    wheel = _as_1d(wheel) if wheel is not None else np.array([])
    face_motion_t = _as_1d(face_motion_t) if face_motion_t is not None else np.array([])
    face_motion = _as_1d(face_motion) if face_motion is not None else np.array([])
    if face_motion_threshold is None and face_motion.size:
        finite_face = face_motion[np.isfinite(face_motion)]
        if finite_face.size:
            med = float(np.nanmedian(finite_face))
            mad = float(np.nanmedian(np.abs(finite_face - med)))
            face_motion_threshold = med + 3.0 * max(mad, 1e-6)
    face_motion_threshold = float(face_motion_threshold) if face_motion_threshold is not None and np.isfinite(face_motion_threshold) else np.nan
    wheel_at_eye = _nearest_resample(wheel_t, wheel, eye_times, fill_value=np.nan) if wheel_t.size and wheel.size else np.full(eye_times.size, np.nan)
    face_at_eye = _nearest_resample(face_motion_t, face_motion, eye_times, fill_value=np.nan) if face_motion_t.size and face_motion.size else np.full(eye_times.size, np.nan)
    wheel_active = np.isfinite(wheel_at_eye) & (wheel_at_eye > float(locomotion_threshold))
    face_motion_detected = (
        np.isfinite(face_at_eye)
        & np.isfinite(face_motion_threshold)
        & (face_at_eye >= face_motion_threshold)
    )
    movement_flag = wheel_active | face_motion_detected
    # Wheel locomotion is the pupil-only active-wake evidence. Face motion is
    # retained as a movement/conflict flag and prevents automatic REM, but does
    # not by itself convert a pupil state to active wake.
    active_wake = wheel_active

    min_frames = max(1, int(np.ceil(float(min_sleep_state_sec) * 10.0)))
    phasic = valid & np.isfinite(velocity) & np.isfinite(velocity_threshold) & (np.abs(velocity) >= velocity_threshold)
    # A sustained low-radius plateau is the primary REM candidate signal;
    # velocity contributes confidence but is not required at every frame.
    rem_candidate = rem_enabled & valid & np.isfinite(rem_threshold) & (radius <= rem_threshold) & ~active_wake
    rem_candidate = _keep_runs(rem_candidate, min_frames)

    state_eye = np.full(radius.size, PUPIL_UNKNOWN, dtype=np.int8)
    state_eye[active_wake] = PUPIL_ACTIVE_WAKE
    evidence = valid & ~active_wake & ~rem_candidate
    state_eye[evidence & (radius > rem_threshold) & (radius <= nrem_threshold)] = PUPIL_NREM
    state_eye[evidence & (radius > nrem_threshold) & (radius <= quiet_threshold)] = PUPIL_QUIET_WAKE
    state_eye[rem_candidate] = PUPIL_REM

    target_t = _as_1d(output_10hz_t) if output_10hz_t is not None else eye_times
    state_10hz = _nearest_resample(eye_times, state_eye, target_t, fill_value=PUPIL_UNKNOWN).astype(np.int8)
    quality_10hz = _nearest_resample(eye_times, quality, target_t, fill_value=QUALITY_MISSING).astype(np.int8)
    active_10hz = _nearest_resample(eye_times, active_wake.astype(np.int8), target_t, fill_value=0).astype(bool)
    wheel_active_10hz = active_10hz.copy()
    face_motion_10hz = _nearest_resample(eye_times, face_motion_detected.astype(np.int8), target_t, fill_value=0).astype(bool)
    movement_flag_10hz = _nearest_resample(eye_times, movement_flag.astype(np.int8), target_t, fill_value=0).astype(bool)
    rem_10hz = _nearest_resample(eye_times, rem_candidate.astype(np.int8), target_t, fill_value=0).astype(bool)
    state_10hz[active_10hz] = PUPIL_ACTIVE_WAKE
    state_10hz[rem_10hz] = PUPIL_REM
    invalid_nonactive = (quality_10hz != QUALITY_VALID) & ~active_10hz
    state_10hz[invalid_nonactive] = PUPIL_UNKNOWN
    state_epoch = _epoch_mode(state_10hz, target_t, epoch_t, epoch_len_sec)
    reason_10hz = np.full(state_10hz.size, UNASSIGNED_AMBIGUOUS, dtype=object)
    reason_10hz[quality_10hz == QUALITY_MISSING] = UNASSIGNED_PUPIL_NOT_VISIBLE
    reason_10hz[quality_10hz == QUALITY_TRACKING_FAILURE] = UNASSIGNED_TRACKING_FAILURE
    reason_10hz[quality_10hz == QUALITY_OUT_OF_RANGE] = UNASSIGNED_OUT_OF_RANGE
    reason_10hz[(state_10hz == PUPIL_UNKNOWN) & ~rem_enabled & (quality_10hz == QUALITY_VALID)] = UNASSIGNED_REM_UNCALIBRATED
    reason_10hz[state_10hz >= 0] = "classified"
    confidence_10hz = np.zeros(state_10hz.size, dtype=float)
    confidence_10hz[state_10hz == PUPIL_ACTIVE_WAKE] = 1.0
    confidence_10hz[state_10hz == PUPIL_QUIET_WAKE] = 0.55
    confidence_10hz[state_10hz == PUPIL_NREM] = 0.6
    confidence_10hz[state_10hz == PUPIL_REM] = 0.9
    return {
        "state_10hz": state_10hz,
        "state_epoch": state_epoch,
        "confidence_10hz": confidence_10hz,
        "quality_10hz": quality_10hz,
        "unassigned_reason_10hz": reason_10hz,
        "radius": radius,
        "velocity": velocity,
        "quality": quality,
        "valid_mask": valid,
        "radius_band": bands,
        "active_wake_eye": active_wake,
        "wheel_active_eye": wheel_active,
        "face_motion_eye": face_motion_detected,
        "movement_flag_eye": movement_flag,
        "active_wake_10hz": active_10hz,
        "wheel_active_10hz": wheel_active_10hz,
        "face_motion_10hz": face_motion_10hz,
        "movement_flag_10hz": movement_flag_10hz,
        "rem_candidate_eye": rem_candidate,
        "calibration": dict(calibration),
        "analysis_version": 4,
    }

