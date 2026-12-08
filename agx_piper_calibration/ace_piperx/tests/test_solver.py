import json, sys, tempfile, subprocess
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solve_ace_four_extrinsics import calibrate


def tf(r, t):
    T = np.eye(4)
    T[:3, :3] = R.from_euler("xyz", r).as_matrix()
    T[:3, 3] = t
    return T


def project(T):
    r = cv2.Rodrigues(T[:3, :3])[0]
    px = cv2.projectPoints(P, r, T[:3, 3], K, D)[0].reshape(-1, 2)
    assert (px.min(0) > [0, 0]).all() and (px.max(0) < [640, 480]).all()
    return px


P = np.array([[x * 0.04, y * 0.04, 0] for y in range(1, 5) for x in range(1, 7)])
K = np.array([[485.0, 0, 320], [0, 490.0, 240], [0, 0, 1]])
D = np.array([0.07, -0.10, 0.0002, -0.0003, 0.05])

import unittest


class FourTransformTest(unittest.TestCase):
    def test_directions_and_holdout(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            cams = {
                s: {"serial": str(i)}
                for i, s in enumerate(("front", "wrist_left", "wrist_right"))
            }
            (root / "plan.json").write_text(
                json.dumps(
                    {
                        "station": "offline_synthetic",
                        "board": {
                            "squares": [7, 5],
                            "square_m": 0.04,
                            "marker_m": 0.03,
                            "dictionary": "DICT_5X5_50",
                        },
                        "cameras": cams,
                    }
                )
            )
            expected = {}
            for side_idx, side in enumerate(("left", "right")):
                sign = 1 - 2 * side_idx
                X = tf([0.13, -0.17, sign * 0.16], [0.012, -0.071, 0.046])
                Y = tf([1.1, -0.09, 0.31 * sign], [0.10, 0.23 * sign, 0.65])
                F = tf([0.37, -0.25, 0.08], [-0.143, -0.11, 0.75])
                expected[f"T_{side}_link6_{side}_wrist_optical"] = X
                expected[f"T_front_optical_{side}_base"] = Y
                for i in range(40):
                    a = i * np.pi / 20
                    W = tf(
                        [
                            0.29 * np.cos(a) + 0.11,
                            -0.27 * np.sin(a) - 0.13,
                            0.14 * np.cos(2 * a),
                        ],
                        [
                            -0.13 + 0.032 * np.sin(2 * a),
                            -0.097 + 0.042 * np.cos(a),
                            0.55 + 0.045 * np.sin(a),
                        ],
                    )
                    A = np.linalg.inv(Y) @ F @ np.linalg.inv(W) @ np.linalg.inv(X)
                    views = {}
                    for role, T in [("front", F), ("wrist_" + side, W)]:
                        views[role] = {
                            "serial": cams[role]["serial"],
                            "K": K.tolist(),
                            "width": 640,
                            "height": 480,
                            "distortion": {
                                "model": "brown_conrady",
                                "coeffs": D.tolist(),
                            },
                            "T_base_link6_m": {side: A.tolist()},
                            "corners_px": project(T).tolist(),
                            "corner_ids": list(range(24)),
                        }
                    folder = root / "samples" / side / f"{i:04d}"
                    folder.mkdir(parents=True)
                    (folder / "sample.json").write_text(
                        json.dumps(
                            {
                                "active_arm": side,
                                "split": "holdout" if i % 4 == 3 else "train",
                                "camera": views,
                            }
                        )
                    )
            dest = root / "result.json"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(
                        Path(__file__).resolve().parents[1]
                        / "solve_ace_four_extrinsics.py"
                    ),
                    str(root),
                    "--output",
                    str(dest),
                ],
                check=True,
            )
            d = json.loads(dest.read_text())
            assert set(d["transforms"]) == set(expected)
            for n, E in expected.items():
                delta = np.linalg.solve(E, d["transforms"][n])
                mm = np.linalg.norm(delta[:3, 3]) * 1000
                deg = R.from_matrix(delta[:3, :3]).magnitude() * 180 / np.pi
                print(n, "translation error mm", mm, "rot deg", deg)
                assert mm < 0.001 and deg < 0.001
            print(d["diagnostics"])
            # Convert the same observations to native triplets. A physical front camera
            # and board are shared; its observation is stored only once.
            plan=json.loads((root/'plan.json').read_text())
            plan.update(sample_schema="ace_paired_capture_v1",minimum_accepted_per_arm=40,
                        capture_pose_ids=list(range(1,41)))
            (root/'plan.json').write_text(json.dumps(plan))
            for i in range(40):
                old={a:json.loads((root/'samples'/a/f"{i:04d}"/'sample.json').read_text()) for a in ('left','right')}
                cams=dict(old['left']['camera'],wrist_right=old['right']['camera']['wrist_right'])
                folder=root/'samples'/'paired'/f"{i+1:04d}";folder.mkdir(parents=True)
                (folder/'sample.json').write_text(json.dumps(dict(schema="ace_paired_capture_v1",
                    sample_id=i+1,pose_id=i+1,active_arms=['left','right'],split=old['left']['split'],camera=cams)))
            paired_result=calibrate(root)
            for key in expected:np.testing.assert_allclose(d['transforms'][key],paired_result['transforms'][key],atol=1e-10)
            for arm in ('left','right'):
                self.assertEqual(paired_result['diagnostics'][arm]['train_views'],30)
                self.assertEqual(paired_result['diagnostics'][arm]['holdout_views'],10)
            # The fitter should be independent of holdouts. Perturb one held-out FK by 9 mm.
            path = root / "samples/paired/0004/sample.json"
            row = json.loads(path.read_text())
            row["camera"]["wrist_left"]["T_base_link6_m"]["left"][0][3] += 0.009
            path.write_text(json.dumps(row))
            e = calibrate(root)
            for n in expected:
                np.testing.assert_allclose(
                    d["transforms"][n], e["transforms"][n], atol=1e-10
                )
            assert (
                max(e["diagnostics"]["left"]["holdout_closure_translation_mm"]) > 8.99
            )
            print("held-out perturbation detected; estimates unchanged")


if __name__ == "__main__":
    unittest.main()
