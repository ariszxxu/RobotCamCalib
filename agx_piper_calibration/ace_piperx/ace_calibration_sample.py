#!/usr/bin/env python3
"""Headless fixed-board sampling for the ACE_Cap Piper backend.

Run with the station's ACE_Cap Python environment. Default mode only lists candidate
offsets in degrees. --execute runs on the station connected to the arms. Start with
a fixed 7x5 ChArUco board visible to the front and the selected wrist, and a clear
workspace. With --arm both, each arm returns to its initial pose before the next.
Samples use camera host receive times and SDK feedback times on the same host.
"""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

ARMS = ("left", "right")
BOARD = {"squares": [7, 5], "square_m": 0.04, "marker_m": 0.03, "dictionary": "DICT_5X5_50"}
MAX_SKEW_S = 0.080
MAX_FEEDBACK_GAP_S = 0.080
HOLD_S = 0.30
STILL_RAD = math.radians(0.15)


class RejectSample(ValueError):
    """The robot has stopped, but these observations cannot be paired."""


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def offsets(profile="compact"):
    if profile == "wide":
        # One smooth loop across shoulder, elbow and wrist. The second loop
        # samples the intervening phases if images from the first loop fail.
        for phase in (0.0, 0.5):
            for i in range(24):
                t = 2 * math.pi * (i + phase) / 24
                yield tuple(round(v, 6) for v in (
                    23 * math.sin(t), 17 * math.sin(2*t),
                    -13 * (1-math.cos(t)) - 10 * math.sin(2*t),
                    -12 * (1-math.cos(2*t)), 12 * math.sin(3*t), 18 * math.sin(2*t)))
        return
    if profile != "compact":
        raise ValueError(f"Unknown pose range: {profile}")
    # Vary all three wrist axes, then add small shoulder/elbow changes. Ordered
    # to excite independent axes early, with spare poses when the board goes out of view.
    yield (0, 0, 0, 0, 0, 0)
    twists = sorted((v for v in itertools.product((0, 1, -1), repeat=3) if any(v)),
                    key=lambda v: sum(abs(x) for x in v))
    shoulders = ((0, 0, 0), (3, -3, 2), (-3, 3, -2))
    for phase in range(len(shoulders)):
        for index, (a, b, c) in enumerate(twists):
            shoulder = shoulders[(index + phase) % len(shoulders)]
            yield (*shoulder, 10*a, 10*b, 12*c)


def poll(backend, history):
    import numpy as np
    for arm in ARMS:
        device = backend.arms[arm]
        msg = device.sdk.get_joint_angles()
        if msg is None:
            continue
        t = float(msg.timestamp)
        rows = history[arm]
        q = np.asarray(list(msg.msg), dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not math.isfinite(t):
            raise RuntimeError(f"{arm}: invalid joint feedback")
        if abs(time.time() - t) > 0.25 or (rows and t < rows[-1][0]):
            raise RuntimeError(f"{arm}: stale or non-monotonic SDK timestamps")
        if not rows or t > rows[-1][0]:
            rows.append((t, q + device.zero))


def bracket(rows, stamp):
    import numpy as np
    i = bisect_left([t for t, _ in rows], stamp)
    if not 0 < i < len(rows):
        raise RejectSample("no SDK measurements bracketing the image timestamp")
    t0, q0 = rows[i - 1]
    t1, q1 = rows[i]
    if t1 - t0 > MAX_FEEDBACK_GAP_S:
        raise RejectSample("SDK measurements too far apart")
    q = q0 + (q1-q0) * ((stamp-t0)/(t1-t0))
    return {"rad": q.tolist(), "deg": np.rad2deg(q).tolist(),
            "before": {"unix": t0, "rad": q0.tolist()}, "after": {"unix": t1, "rad": q1.tolist()}}


def stationary(rows, start, end):
    import numpy as np
    ts = [t for t, _ in rows]
    lo = bisect_left(ts, start) - 1
    hi = bisect_left(ts, end)
    if lo < 0 or hi >= len(ts):
        return False
    window = rows[lo:hi+1]
    return (max(np.diff([t for t, _ in window])) <= MAX_FEEDBACK_GAP_S and
            np.ptp([q for _, q in window], axis=0).max() <= STILL_RAD)


def paired_capture(backend, folder, names):
    history = {arm: [] for arm in ARMS}
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        poll(backend, history)
        if all(history.values()):
            end = min(rows[-1][0] for rows in history.values())
            if all(stationary(rows, end-HOLD_S, end) for rows in history.values()):
                break
        time.sleep(.008)
    else:
        raise RejectSample("timed out waiting for stationary joint feedback")

    with ThreadPoolExecutor(max_workers=1) as pool:
        started_at = time.time()
        future = pool.submit(backend.cameras.grab, folder, names)
        while not future.done():
            poll(backend, history)
            time.sleep(.008)
        frames = future.result()
    stamps = [float(frames[name]["captured_at"]) for name in names]
    if not all(math.isfinite(t) and started_at <= t <= time.time() for t in stamps):
        raise RejectSample("missing fresh image on the host clock")
    if max(stamps) - min(stamps) > MAX_SKEW_S:
        raise RejectSample("front/wrist receive-time difference exceeds 80 ms")
    deadline = time.monotonic() + 0.30
    while min(rows[-1][0] for rows in history.values()) <= max(stamps) and time.monotonic() < deadline:
        poll(backend, history)
        time.sleep(.008)
    if not all(stationary(rows, min(stamps)-HOLD_S, max(stamps)) for rows in history.values()):
        raise RejectSample("missing feedback or arm motion during image capture")
    return frames, history


def pose_spread(transforms):
    import numpy as np
    from scipy.spatial.transform import Rotation
    if len(transforms) < 3:
        return 0.
    rotations = [t[:3, :3] for t in transforms]
    vectors = Rotation.from_matrix([rotations[0].T @ r for r in rotations]).as_rotvec()
    singular = np.linalg.svd(vectors - vectors.mean(axis=0), compute_uv=False)
    return float(np.rad2deg(singular[1] / math.sqrt(len(rotations))))


def observe(backend, detector, arm, goal, poses, target, index):
    import cv2
    import numpy as np
    from scipy.spatial.transform import Rotation
    from services.piper.kinematics import fk

    names = ("front", "wrist_" + arm)
    with tempfile.TemporaryDirectory(dir=backend.frames_root) as temp:
        folder = Path(temp)
        frames, history = paired_capture(backend, folder, names)
        for name in names:
            meta = frames[name]
            image = cv2.imread(str(folder/(name+".jpg")), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (meta["height"], meta["width"]):
                raise RuntimeError(f"{name}: saved RGB size disagrees with intrinsics")
            corners, ids, _, _ = detector.detectBoard(image)
            if ids is None or len(ids) < 8:
                raise RejectSample(f"{name}: fewer than 8 ChArUco corners")
            joints = {side: bracket(history[side], meta["captured_at"]) for side in ARMS}
            transforms = {side: fk(joints[side]["rad"], backend.arms[side].model) for side in ARMS}
            meta.update(serial=backend.station["cameras"][name]["serial"], image=name+".jpg",
                        corners_px=corners.reshape(-1, 2).tolist(), corner_ids=ids.flatten().tolist(),
                        joint_zero_offset_rad={side: backend.arms[side].zero.tolist() for side in ARMS},
                        joints=joints, T_base_link6_m={k: v.tolist() for k, v in transforms.items()})
        wrist = frames[names[1]]
        if np.max(np.abs(np.asarray(wrist["joints"][arm]["rad"])-goal)) > np.deg2rad(1.5):
            raise RejectSample("measured pose differs from requested pose by over 1.5 degrees")
        transform = np.array(wrist["T_base_link6_m"][arm])
        for old in poses:
            shift = np.linalg.norm(transform[:3, 3] - old[:3, 3])
            angle = Rotation.from_matrix(old[:3, :3].T @ transform[:3, :3]).magnitude()
            if shift < .008 and angle < np.deg2rad(3):
                raise RejectSample("duplicate measured flange pose")
        write_json(folder/"sample.json", {"active_arm": arm, "candidate": index,
                   "goal_rad": goal.tolist(), "split": "holdout" if len(poses) % 4 == 3 else "train",
                   "camera_skew_s": abs(frames[names[0]]["captured_at"]-wrist["captured_at"]),
                   "camera_time_basis": "station host receive time (Unix seconds)",
                   "camera": frames})
        # Publish a complete sample directory in one rename, on the session filesystem.
        folder.rename(target)
        return transform


def move(backend, arm, goal):
    args = {"arm": arm, "joints": goal.tolist(), "speed": 0.5}
    backend.validate("piper_move_joints", args)
    backend.call("piper_move_joints", args)


def sample_arm(backend, detector, arm, root, count, progress, candidates=None):
    import numpy as np
    from services.piper.arms import Refused
    center = backend.arms[arm].joints()
    target_dir = root/"samples"/arm
    target_dir.mkdir(parents=True)
    poses = []
    state = progress[arm] = {"accepted": 0, "center_rad": center.tolist(), "rejected": []}
    for i, delta in enumerate(candidates if candidates is not None else offsets()):
        goal = center + np.deg2rad(delta)
        if i:
            args = {"arm": arm, "joints": goal.tolist(), "speed": 0.5}
            try:
                backend.validate("piper_move_joints", args)
            except Refused as exc:
                state["rejected"].append({"candidate": i, "reason": str(exc)})
                write_json(root/"progress.json", progress)
                continue
            # Once commanded, any backend fault aborts this run; never replay an uncertain move.
            backend.call("piper_move_joints", args)
        for attempt in range(2):
            try:
                pose = observe(backend, detector, arm, goal, poses, target_dir/f"{len(poses):04d}", i)
            except RejectSample as exc:
                state["rejected"].append({"candidate": i, "capture_attempt": attempt + 1, "reason": str(exc)})
                if i == 0 and attempt == 1:
                    raise RuntimeError(f"{arm}: initial board/feedback check failed: {exc}") from exc
                continue
            positions = [t[:3, 3] for t in [*poses, pose]]
            span = max(np.linalg.norm(p-q) for p in positions for q in positions)
            poses.append(pose)
            state.update(accepted=len(poses), secondary_rotation_spread_deg=pose_spread(poses),
                         flange_position_span_m=float(span))
            break
        write_json(root/"progress.json", progress)
        if (len(poses) >= count and state["secondary_rotation_spread_deg"] >= 3.
                and state["flange_position_span_m"] >= .02):
            move(backend, arm, center)
            return
    move(backend, arm, center)
    raise RuntimeError(f"{arm}: exhausted candidate poses with {len(poses)} accepted; see progress.json")


@contextmanager
def exclusive_station():
    with open(f"/tmp/ace-calibration-sampler-{os.getuid()}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = subprocess.run(["pgrep", "-f", "[s]ervices.controller.frontend|[r]obot_service_supervisor"],
                              stdout=subprocess.DEVNULL)
        if busy.returncode != 1:
            raise RuntimeError("station controller is active or its status could not be determined")
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=Path.cwd(), help="ACE_Cap checkout on the station")
    p.add_argument("--station", required=True, help="station name, for example ace10")
    p.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    p.add_argument("--pose-range", choices=("compact", "wide"), default="compact")
    p.add_argument("--count", type=int, default=24, help="minimum accepted poses per arm")
    p.add_argument("--execute", action="store_true", help="connect to the real station and execute")
    args = p.parse_args()
    candidates = list(offsets(args.pose_range))
    if not 3 <= args.count <= len(candidates):
        p.error(f"--count must be in [3, {len(candidates)}]")
    repo = args.repo.resolve()
    path = repo/"stations"/(args.station+".json")
    station = json.loads(path.read_text())
    if station["station"] != args.station or Path(args.station).name != args.station:
        p.error("station identity mismatch")
    arms = ARMS if args.arm == "both" else (args.arm,)
    roles = ["front", *("wrist_"+a for a in arms)]
    cameras = {k: {key: station["cameras"][k].get(key) for key in ("model", "serial", "sdk")} for k in roles}
    if not all(c["serial"] for c in cameras.values()) or len({c["serial"] for c in cameras.values()}) != len(roles):
        p.error("missing or duplicate camera serial in station configuration")
    plan = {"station": args.station, "arms": arms, "minimum_accepted_per_arm": args.count,
            "board": BOARD, "cameras": cameras, "pose_range": args.pose_range, "joint_offsets_deg": candidates}
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    import cv2
    from scipy.spatial.transform import Rotation  # verify solver dependencies before opening devices
    sys.path.insert(0, str(repo))
    from services.controller.config import Configuration
    from services.franka import arming
    from services.piper.backend import PiperBackend
    from services.storage_root import artifact_root
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
    board = cv2.aruco.CharucoBoard((7, 5), .04, .03, dictionary)
    board.setLegacyPattern(False)
    detector = cv2.aruco.CharucoDetector(board)
    with exclusive_station():
        session = datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8]
        root = artifact_root()/"camera-calibration"/args.station/session
        root.mkdir(parents=True, exist_ok=False)
        progress = {"status": "running"}
        write_json(root/"plan.json", plan)
        write_json(root/"progress.json", progress)
        print(f"Session: {root}", flush=True)
        config = Configuration(root=root, task="camera_calibration", task_description="Fixed-board sampling",
                               robot="piper", backend_options={"station": str(path), "stream_enabled": False,
                                                              "stream_archive": False})
        backend = None
        try:
            backend = PiperBackend(config)
            arming.write(root, True, by="ace_calibration_sample --execute")
            for arm in arms:
                sample_arm(backend, detector, arm, root, args.count, progress, candidates)
            progress["status"] = "complete"
        except BaseException as exc:
            progress.update(status="incomplete", reason=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            try:
                arming.write(root, False)
                if backend is not None:
                    backend.close()
            finally:
                write_json(root/"progress.json", progress)


if __name__ == "__main__":
    main()
