"""Run the paired sampler with virtual arms, three real JPEG files and no hardware."""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ace10_preview")]
import ace_calibration_sample as sample
import preview

BOARD = cv2.aruco.CharucoBoard(
    (7, 5), 0.04, 0.03, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
)
IMAGE = np.full((480, 640), 255, np.uint8)
IMAGE[40:440, 40:600] = BOARD.generateImage((560, 400))
JPEG = cv2.imencode(".jpg", cv2.cvtColor(IMAGE, cv2.COLOR_GRAY2BGR))[1].tobytes()


class FakeArm:
    def __init__(self, side):
        self.q = preview.Q0[side].copy()
        self.zero = np.full(6, 0.001)
        self.model = side
        self.sdk = SimpleNamespace(
            get_joint_angles=lambda: SimpleNamespace(
                timestamp=time.time(), msg=self.q - self.zero
            )
        )

    def joints(self):
        return self.q.copy()


class FakeBackend:
    def __init__(self, root):
        self.frames_root = root / "frames"
        self.frames_root.mkdir()
        self.arms = {a: FakeArm(a) for a in sample.ARMS}
        self.station = {
            "cameras": {r: {"serial": "virtual-" + r} for r in sample.ROLES}
        }
        self.cameras = SimpleNamespace(grab=self.grab)
        self.validated = None
        self.calls = []
        self.grabs = []

    def validate(self, name, goals):
        assert name == "piper_move_both" and set(goals) == {"left", "right", "speed"}
        self.validated = (name, goals)

    def call(self, name, goals):
        assert (name, goals) == self.validated
        self.validated = None
        self.calls.append(name)
        for arm in sample.ARMS:
            self.arms[arm].q = np.array(goals[arm]["joints"])

    def grab(self, folder, roles):
        self.grabs.append(tuple(roles))
        frames = {}
        for r in roles:
            time.sleep(0.002)
            (folder / (r + ".jpg")).write_bytes(JPEG)
            frames[r] = {
                "width": 640,
                "height": 480,
                "captured_at": time.time(),
                "K": [[490, 0, 320], [0, 490, 240], [0, 0, 1]],
                "distortion": {"model": "brown_conrady", "coeffs": [0] * 5},
            }
        return frames


def make_plan():
    goals, _ = sample.absolute_targets(
        ROOT / "ace10_preview" / "ACE10-board-poses.json", "ace10"
    )
    return {
        "capture_pose_ids": list(range(1, 41)),
        "minimum_accepted_per_arm": 40,
        "target_coordinates": "absolute",
        "paired_targets_deg": goals,
    }


class PairedSamplerTest(unittest.TestCase):
    def test_40_paired_captures_with_timestamped_joint_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = FakeBackend(root)
            progress = {}
            plan = make_plan()
            fk = lambda q, a: np.linalg.solve(preview.BASE[a], preview.flange(a, q))
            with patch.dict(
                sys.modules, {"services.piper.kinematics": SimpleNamespace(fk=fk)}
            ):
                sample.sample_both(
                    b, cv2.aruco.CharucoDetector(BOARD), root, plan, progress
                )
            rows = sorted((root / "samples" / "paired").glob("*/sample.json"))
            self.assertEqual(len(rows), 40)
            self.assertEqual(len(list(root.rglob("*.jpg"))), 120)
            self.assertEqual(b.calls, ["piper_move_both"] * 41)
            self.assertEqual(b.grabs, [sample.ROLES] * 40)
            self.assertEqual(list(b.frames_root.iterdir()), [])
            held = 0
            for i, f in enumerate(rows):
                row = json.loads(f.read_text())
                self.assertEqual((row["sample_id"], row["pose_id"]), (i + 1, i + 1))
                held += row["split"] == "holdout"
                self.assertLessEqual(row["camera_skew_s"], sample.MAX_SKEW_S)
                self.assertEqual(len(row["common_corner_ids"]), 24)
                for r, meta in row["camera"].items():
                    self.assertTrue((f.parent / meta["image"]).is_file())
                    for a, br in meta["joints"].items():
                        self.assertLessEqual(br["before"]["unix"], meta["captured_at"])
                        self.assertGreaterEqual(
                            br["after"]["unix"], meta["captured_at"]
                        )
                        np.testing.assert_allclose(
                            br["deg"], plan["paired_targets_deg"][i][a], atol=1e-6
                        )
            self.assertEqual(held, 10)

    def test_missing_right_frame_does_not_publish_partial_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = FakeBackend(root)
            original = b.grab

            def incomplete(folder, roles):
                frames = original(folder, roles)
                del frames["wrist_right"]
                return frames

            b.cameras.grab = incomplete
            progress = {}
            with self.assertRaisesRegex(RuntimeError, "three captures rejected"):
                sample.sample_both(b, None, root, make_plan(), progress)
            self.assertEqual(len(b.grabs), 3)
            self.assertEqual(b.calls, ["piper_move_both"])
            self.assertFalse(list(root.rglob("*.jpg")))
            self.assertFalse(list(root.rglob("sample.json")))
            self.assertEqual(progress["paired"]["accepted"], 0)

    def test_retry_capture_without_reissuing_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = FakeBackend(root)
            progress = {}
            with patch.object(
                sample, "observe_both", side_effect=sample.RejectSample("missing wrist")
            ) as obs:
                with self.assertRaisesRegex(RuntimeError, "three captures rejected"):
                    sample.sample_both(b, None, root, make_plan(), progress)
            self.assertEqual(obs.call_count, 3)
            self.assertEqual(b.calls, ["piper_move_both"])
            self.assertEqual(progress["paired"]["accepted"], 0)
            self.assertFalse(list(root.rglob("sample.json")))

    def test_motion_fault_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = FakeBackend(root)
            with patch.object(
                b, "call", side_effect=RuntimeError("native motion fault")
            ) as call:
                with self.assertRaisesRegex(RuntimeError, "native motion fault"):
                    sample.sample_both(b, None, root, make_plan(), {})
            self.assertEqual(call.call_count, 1)
            self.assertFalse(b.grabs)

    def test_skew_is_max_minus_min_including_third_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = FakeBackend(root)

            def bad_grab(folder, names):
                start = time.time()
                time.sleep(0.093)
                return {
                    r: {"captured_at": start if r != "wrist_right" else time.time()}
                    for r in names
                }

            b.cameras.grab = bad_grab
            with self.assertRaisesRegex(sample.RejectSample, "80 ms"):
                sample.paired_capture(b, root, sample.ROLES)
