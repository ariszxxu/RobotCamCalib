"""Checks on the portable ACE10 fixture; no hardware imports."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "ace10_preview"
sys.path.insert(0, str(SCENE))
import board_geometry as geometry
import preview


class PreviewTest(unittest.TestCase):
    def test_all_four_frames_and_common_view(self):
        snapshot = json.loads((SCENE / "ACE10-board-poses.json").read_text())
        with (SCENE / "ACE10-targets.csv").open() as stream:
            csv_rows = {(int(row["paired_pose_id"]), row["arm"]): row for row in csv.DictReader(stream)}
        self.assertEqual(len(csv_rows), 48)
        self.assertEqual([pose["id"] for pose in snapshot["poses"]], list(range(1, 25)))
        for pose in snapshot["poses"]:
            states = {}
            for arm, item in pose["arms"].items():
                states[arm] = np.deg2rad(item["joints_deg"])
                flange = preview.flange(arm, states[arm])
                np.testing.assert_allclose(preview.BASE[arm] @ item["T_base_link6"], flange, atol=1e-8)
                np.testing.assert_allclose(flange @ preview.CAM["wrist_" + arm], item["T_left_base_wrist_optical"], atol=1e-8)
                row = csv_rows[(pose["id"], arm)]
                np.testing.assert_allclose([float(row["own_base_link6_q"+c]) for c in "wxyz"], item["q_base_link6_wxyz"], atol=1e-8)
            views = geometry.observe(preview, states)
            self.assertEqual(set(views), set(geometry.ROLES))
            common = np.logical_and.reduce([view["visible"][:24] for view in views.values()])
            self.assertGreaterEqual(common.sum(), 20)

    def test_sampler_default_only_reads_station_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            stations = Path(tmp) / "stations"
            stations.mkdir()
            for model in ("DaBai DC1", "RealSense D435"):
                station = {"station": "demo", "cameras": {
                    role: {"model": model, "serial": role, "sdk": "orbbec" if model == "DaBai DC1" else "realsense"}
                    for role in geometry.ROLES}}
                (stations / "demo.json").write_text(json.dumps(station))
                proc = subprocess.run([sys.executable, str(ROOT/"ace_calibration_sample.py"),
                                       "--repo", tmp, "--station", "demo"], check=True, capture_output=True, text=True)
                plan = json.loads(proc.stdout)
                self.assertEqual(plan["cameras"]["wrist_left"]["model"], model)
                self.assertEqual(plan["minimum_accepted_per_arm"], 24)
                self.assertEqual(list(Path(tmp).iterdir()), [stations])
