import unittest

import numpy as np

from pupil_sleep_classifier import (
    QUALITY_MISSING,
    QUALITY_OUT_OF_RANGE,
    QUALITY_VALID,
    build_pupil_calibration,
    classify_pupil_sleep,
    classify_pupil_only,
    combine_pupil_radius,
    apply_radius_cutoffs,
    apply_rem_threshold,
    combine_epoch_states,
    apply_epoch_review_decisions,
)


class PupilSleepClassifierTests(unittest.TestCase):
    def test_combined_states_accept_agreement_and_flag_conflicts(self):
        result = combine_epoch_states([0, 2, 3, -1], [0, 3, 3, 2])
        np.testing.assert_array_equal(result["state"], [0, -1, 3, -1])
        np.testing.assert_array_equal(result["agreement"], [True, False, True, False])
        np.testing.assert_array_equal(result["disagreement"], [False, True, False, False])
        np.testing.assert_array_equal(result["needs_review"], [False, True, False, True])

    def test_epoch_review_decisions_override_recomputed_states(self):
        base = np.array([0, 2, 1, 3], dtype=np.int8)
        decisions = [
            {"epoch_index": 1, "state": 1},
            {"epoch_index": 3, "state": -1},
            {"epoch_index": 99, "state": 2},
        ]
        np.testing.assert_array_equal(
            apply_epoch_review_decisions(base, decisions),
            [0, 1, 1, -1],
        )
        np.testing.assert_array_equal(base, [0, 2, 1, 3])

    def test_combines_two_eyes_and_falls_back_to_one_eye(self):
        times = np.arange(4, dtype=float)
        result = combine_pupil_radius(times, [2, np.nan, 4, 5], [4, 3, np.nan, 7])
        np.testing.assert_allclose(result["radius"], [3, 3, 4, 6], equal_nan=False)
        self.assertTrue(np.all(result["quality"] == QUALITY_VALID))

    def test_invalid_gap_has_no_cross_gap_velocity(self):
        times = np.arange(5, dtype=float)
        result = combine_pupil_radius(times, [2, 2, np.nan, 4, 4], [2, 2, np.nan, 4, 4])
        self.assertEqual(int(result["quality"][2]), QUALITY_MISSING)
        self.assertTrue(np.isnan(result["velocity"][3]))

    def test_out_of_range_radius_is_invalid(self):
        result = combine_pupil_radius([0, 1], [2, 20], [2, 20], max_radius=10)
        self.assertEqual(int(result["quality"][1]), QUALITY_OUT_OF_RANGE)
        self.assertFalse(bool(result["valid_mask"][1]))


    def test_pupil_only_uses_shared_timeline_and_unassigned_without_rem_anchor(self):
        eye_times = np.arange(0.0, 40.0, 0.1)
        output_t = np.arange(0.0, 40.0, 0.1)
        epoch_t = np.arange(5.0, 40.0, 10.0)
        radius = np.full(eye_times.size, 5.0)
        wheel = np.zeros(output_t.size)
        face = np.zeros(output_t.size)
        result = classify_pupil_only(
            eye_times, radius, radius, epoch_t, output_10hz_t=output_t,
            calibration={"sleep_radius_threshold": 6.0, "rem_enabled": False, "velocity_threshold": 0.0},
            wheel_t=output_t, wheel=wheel, face_motion_t=output_t, face_motion=face,
            min_sleep_state_sec=20.0,
        )
        self.assertEqual(result["state_10hz"].size, output_t.size)
        self.assertTrue(np.all(result["state_10hz"] == -1))
        self.assertFalse(np.any(result["state_10hz"] == 3))
        self.assertIn("rem_uncalibrated", set(result["unassigned_reason_10hz"]))


    def test_pupil_only_uses_state_conditioned_band_evidence(self):
        times = np.arange(0.0, 40.0, 0.1)
        calibration = build_pupil_calibration(
            np.r_[np.full(100, 3.0), np.full(100, 8.0)],
            np.zeros(200),
            state_labels=np.r_[np.full(100, 2), np.full(100, 1)],
            min_valid_samples=20,
        )
        calibration["state_cutoffs"] = [1.0, 5.0, 10.0]
        calibration["rem_cutoff"] = 1.0
        calibration["nrem_cutoff"] = 5.0
        calibration["quiet_wake_cutoff"] = 10.0
        result = classify_pupil_only(
            times, np.full(times.size, 3.0), np.full(times.size, 3.0),
            np.arange(5.0, 40.0, 10.0), output_10hz_t=times,
            calibration=calibration,
            wheel_t=times, wheel=np.zeros(times.size),
            face_motion_t=times, face_motion=np.zeros(times.size),
        )
        self.assertTrue(np.all(result["state_10hz"] == 2))

    def test_calibration_exposes_editable_radius_cutoffs(self):
        radius = np.arange(1.0, 101.0)
        calibration = build_pupil_calibration(radius, np.zeros(radius.size), min_valid_samples=20)
        np.testing.assert_allclose(calibration["percentile_cutoffs"], [25.0, 50.0, 75.0])
        np.testing.assert_allclose(calibration["radius_cutoffs"], [25.75, 50.5, 75.25])
        self.assertEqual(calibration["state_sample_counts"], {"rem": 0, "nrem": 0, "quiet_wake": 0})
        self.assertEqual(calibration["valid_radius_samples"], 100)

    def test_face_motion_flags_movement_without_forcing_active_wake(self):
        times = np.arange(0.0, 30.0, 0.1)
        result = classify_pupil_only(
            times, np.full(times.size, 4.0), np.full(times.size, 4.0),
            np.array([5.0, 15.0, 25.0]), output_10hz_t=times,
            calibration={
                "state_cutoffs": [3.0, 5.0, 8.0],
                "rem_cutoff": 3.0, "nrem_cutoff": 5.0, "quiet_wake_cutoff": 8.0,
                "rem_enabled": False,
            },
            wheel_t=times, wheel=np.zeros(times.size),
            face_motion_t=times, face_motion=np.r_[np.zeros(100), np.ones(100), np.zeros(times.size - 200)],
        )
        self.assertTrue(np.all(result["state_10hz"] == 2))
        self.assertFalse(np.any(result["active_wake_10hz"]))
        self.assertTrue(np.any(result["face_motion_10hz"]))
        self.assertTrue(np.any(result["movement_flag_10hz"]))

    def test_pupil_only_wheel_marks_active_wake(self):
        times = np.arange(0.0, 30.0, 0.1)
        wheel = np.zeros(times.size)
        wheel[100:200] = 1.0
        result = classify_pupil_only(
            times, np.full(times.size, 5.0), np.full(times.size, 5.0),
            np.array([5.0, 15.0, 25.0]), output_10hz_t=times,
            calibration={"sleep_radius_threshold": 6.0, "rem_enabled": False, "velocity_threshold": 0.0},
            wheel_t=times, wheel=wheel, min_sleep_state_sec=20.0,
        )
        self.assertTrue(np.any(result["state_10hz"] == 0))

    def test_rem_threshold_is_independent_from_size_cutoffs(self):
        radius = np.arange(1.0, 101.0)
        calibration = build_pupil_calibration(
            radius, np.ones(radius.size), state_labels=np.full(radius.size, 3), min_valid_samples=20
        )
        original_rem = calibration["rem_radius_threshold"]
        updated = apply_radius_cutoffs(calibration, radius, np.full(radius.size, -1), [20.0, 50.0, 80.0])
        self.assertTrue(np.isclose(updated["rem_radius_threshold"], original_rem, equal_nan=True))
        updated = apply_rem_threshold(updated, 12.5)
        self.assertEqual(updated["rem_radius_threshold"], 12.5)
        self.assertTrue(updated["rem_enabled"])

    def test_state_cutoffs_classify_ordered_sleep_states(self):
        times = np.arange(0.0, 40.0, 0.1)
        result = classify_pupil_only(
            times, np.full(times.size, 4.0), np.full(times.size, 4.0),
            np.array([5.0, 15.0, 25.0, 35.0]), output_10hz_t=times,
            calibration={
                "state_cutoffs": [3.0, 5.0, 8.0],
                "rem_cutoff": 3.0, "nrem_cutoff": 5.0, "quiet_wake_cutoff": 8.0,
                "rem_enabled": False,
            },
            wheel_t=times, wheel=np.zeros(times.size),
        )
        self.assertTrue(np.all(result["state_10hz"] == 2))

    def test_locomotion_overrides_invalid_or_large_pupil(self):
        times = np.arange(0.0, 30.0, 0.1)
        wheel = np.zeros(times.size)
        wheel[100:200] = 1.0
        radius = np.full(times.size, np.nan)
        radius[100:200] = 100.0
        result = classify_pupil_only(
            times, radius, radius, np.array([5.0, 15.0, 25.0]),
            output_10hz_t=times,
            calibration={"state_cutoffs": [3.0, 5.0, 8.0], "rem_enabled": False},
            wheel_t=times, wheel=wheel, locomotion_threshold=0.05,
        )
        self.assertTrue(np.all(result["state_10hz"][100:200] == 0))
        self.assertTrue(np.all(result["state_10hz"][:80] == -1))

    def test_small_radius_requires_minimum_duration(self):
        times = np.arange(0, 50, 0.1)
        radius = np.full(times.size, 10.0)
        radius[(times >= 10) & (times < 30)] = 5.0
        state_10hz_t = np.arange(0, 50, 0.1)
        state_10hz = np.full(state_10hz_t.size, 2, dtype=int)
        epoch_t = np.arange(5, 50, 10.0)
        state_epoch = np.full(epoch_t.size, 2, dtype=int)
        combined = combine_pupil_radius(times, radius, radius)
        calibration = build_pupil_calibration(
            combined["radius"], combined["velocity"], min_valid_samples=20
        )
        calibration["small_radius_threshold"] = 6.0
        calibration["rem_radius_threshold"] = 6.0
        calibration["rem_enabled"] = True
        calibration["velocity_threshold"] = 0.0
        result = classify_pupil_sleep(
            times, radius, radius, state_10hz_t, state_10hz, epoch_t, state_epoch,
            calibration, min_sleep_state_sec=20.0, epoch_len_sec=10.0,
        )
        self.assertTrue(np.any(result["pupil_state_epoch"] == 3))
        self.assertTrue(np.all(result["replacement_preview_epoch"] >= 0))


if __name__ == "__main__":
    unittest.main()
