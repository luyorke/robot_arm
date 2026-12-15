"""Offline verification regressions. No serial port, cameras or model API required."""
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np

import calibrate
from arm import ARM_JOINTS, SO101Arm
from kinematics import DOWN, SO101Kinematics


class VerifyPointTest(unittest.TestCase):
    def setUp(self):
        # Map the reported center pixel to the XY target from the hardware log.
        matrix = np.array([[0.001, 0, -0.0788], [0, 0.001, -0.2553], [0, 0, 1]])
        self.table = {"H": matrix, "table_z": -0.0046, "center_test_px": [317.2, 205.3]}
        with patch("arm.load_config", return_value={"gripper_span_deg": 131.2}), \
             patch("arm.load_table_calibration", return_value=self.table):
            self.arm = SO101Arm()
        ranges = [(759, 3282), (805, 3187), (981, 3072), (864, 3206)]
        half_ranges = [(hi - lo) * 180 / 4095 - 3 for lo, hi in ranges]
        self.arm._limits = {j: (-h, h) for j, h in zip(ARM_JOINTS, half_ranges)}
        self.arm._limits["wrist_roll"] = (-95, 95)
        self.arm._limits["gripper"] = (0, 100)
        self.pose = dict(zip(ARM_JOINTS, [13.58, -61.19, 26.15, 63.21, 0.4]))
        self.pose["gripper"] = 36.26
        self.arm._read_pose = self.pose.copy
        self.arm._send = self.pose.update

    def test_straddle_from_tilted_observation_pose(self):
        def check_low_position(_prompt):
            q = self.arm._arm_vec(self.pose)
            off = self.arm._jaw_offset_vec(self.pose["gripper"])
            center = self.arm.kin.grasp_center(q, off)
            target = np.array([0.2384, -0.05, self.table["table_z"] + 0.015])
            self.assertLess(np.linalg.norm(center - target), 0.006)
            self.assertLess(self.arm.kin.tilt_from_down_deg(q), 3)
        with patch("calibrate.SO101Arm", return_value=nullcontext(self.arm)), \
             patch("calibrate.load_table_calibration", return_value=self.table), \
             patch("calibrate._capture_front", side_effect=OSError("offline")), \
             patch("builtins.input", side_effect=check_low_position) as confirm, \
             patch("arm.time.sleep"):
            calibrate.verify_point("", "", "", (317.2, 205.3), verify_grasp=True)
        confirm.assert_called_once()
        q = self.arm._arm_vec(self.pose)
        center = self.arm.kin.grasp_center(q, self.arm._jaw_offset_vec(self.pose["gripper"]))
        self.assertAlmostEqual(center[2], self.table["table_z"] + calibrate.HOVER_M, delta=0.006)

    def test_automatic_center_requires_live_markers_before_connecting(self):
        connect = Mock(side_effect=AssertionError("powered arm opened on a saved pixel"))
        with patch("calibrate.SO101Arm", connect), \
             patch("calibrate.load_table_calibration", return_value=self.table), \
             patch("calibrate._capture_front", side_effect=OSError("offline")):
            with self.assertRaisesRegex((RuntimeError, SystemExit), "live"):
                calibrate.verify_point("", "", "", None)
        connect.assert_not_called()

    def test_stalled_hover_prevents_descent(self):
        with patch("calibrate.SO101Arm", return_value=nullcontext(self.arm)), \
             patch("calibrate.load_table_calibration", return_value=self.table), \
             patch("calibrate._capture_front", side_effect=OSError("offline")), \
             patch.object(self.arm, "_send"), patch.object(self.arm, "move_to") as descend, \
             patch("arm.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "Hover did not settle"):
                calibrate.verify_point("", "", "", (317.2, 205.3), verify_grasp=True)
        descend.assert_not_called()

    def test_unsafe_hover_path_sends_no_waypoints(self):
        real_clearances = self.arm._floor_clearances
        def obstruct_intermediate_pose(q, lo, hi):
            clearances = real_clearances(q, lo, hi)
            if -50 < q[1] < -30:
                clearances["moving jaw"] = -0.001
            return clearances
        with patch.object(self.arm, "_floor_clearances", side_effect=obstruct_intermediate_pose), \
             patch.object(self.arm, "_send") as send, patch("arm.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "floor guard: moving jaw"):
                self.arm.calibration_hover(np.array([0.2384, -0.05]), 36.8, 0.0326)
        send.assert_not_called()


class IKJacobianTest(unittest.TestCase):
    def test_matches_forward_kinematics_finite_differences(self):
        kin = SO101Kinematics()
        target = np.array([0.24, -0.05, 0.06])
        for roll, weight, offset in [
            (-65, 0.05, [0.0326, 0.0, 0.0]),
            (35, 0.0, [0.0, 0.005, 0.002]),
            (0, 0.05, [0.0, 0.0, 0.0]),
        ]:
            q = np.array([13.58, -61.19, 26.15, 63.21, roll])
            def residual(angles):
                position = kin.grasp_center(angles, offset) - target
                if weight:
                    return np.r_[position, weight * (kin.approach_dir(angles) - DOWN)]
                return position
            value, jac = kin._ik_linearization(q, target, weight, np.array(offset))
            np.testing.assert_allclose(value, residual(q), atol=1e-12)
            for joint in range(4):
                dq = np.zeros(5)
                dq[joint] = 0.001
                numerical = (residual(q + dq) - residual(q - dq)) / (2 * np.radians(0.001))
                np.testing.assert_allclose(jac[:, joint], numerical, atol=1e-8)
