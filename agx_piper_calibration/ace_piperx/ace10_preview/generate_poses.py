"""Regenerate the ACE10 paired poses offline, from the packaged reference geometry.

The output directory must be new. This program has no hardware interface.
"""

import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import preview as p
import board_geometry as b

B, inner, outer, _ = b.pattern_world(p.DATA)


def ik(arm, C, seed):
    goal = C @ np.linalg.inv(p.CAM["wrist_" + arm])
    g = p.DATA["arms"][arm]
    lo = np.r_[np.deg2rad([-150, 0, -170, -89, -89]), g["j6_range_rad"][0]] + 0.015
    hi = np.r_[np.deg2rad([150, 180, 0, 89, 89]), g["j6_range_rad"][1]] - 0.015

    def resid(q):
        F = p.flange(arm, q)
        return np.r_[
            (F[:3, 3] - goal[:3, 3]) * 5,
            R.from_matrix(F[:3, :3].T @ goal[:3, :3]).as_rotvec(),
        ]

    sol = least_squares(
        resid,
        np.clip(seed, lo + 0.0001, hi - 0.0001),
        bounds=(lo, hi),
        max_nfev=50,
        gtol=1e-9,
        xtol=1e-9,
    )
    return np.linalg.norm(sol.fun), sol.x


def design(a, t, wide):
    side = 1 if a == "left" else -1
    if wide:
        return B + np.array(
            [
                -0.105 + 0.121 * np.sin(t),
                side * (0.303 + 0.102 * np.cos(t)),
                0.348 + 0.080 * np.sin(2 * t + 0.35),
            ]
        )
    pos = B + np.array(
        [
            -0.116 + 0.098 * np.sin(t),
            side * (0.292 + 0.052 * np.cos(t)),
            0.350 + 0.064 * np.sin(2 * t + 0.35),
        ]
    )
    return pos


def pick(a, t, last, wide):
    pos = design(a, t, wide)
    role = "wrist_" + a
    base = b.facing(pos, B, (13 if a == "left" else -13) * np.sin(t + 0.4))
    best = None
    for pitch in [6, 9, 3, 12] if a == "left" else [9, 12, 6, 14]:
        for dr in [0, 12, -12, 25, -25]:
            T = base.copy()
            T[:3, :3] = (
                base[:3, :3]
                @ R.from_euler("z", dr, degrees=True).as_matrix()
                @ R.from_euler("x", -pitch, degrees=True).as_matrix()
            )
            margin = b.project(role, T, outer)[1].min()
            if margin < (4 if wide else 13):
                continue
            cost, q = ik(a, T, last)
            if cost > (0.31 if wide else 0.22):
                continue
            F = p.flange(a, q)
            cam = F @ p.CAM[role]
            margin = b.project(role, cam, outer)[1].min()
            if margin < 14:
                continue
            boxes = b.oriented_boxes(p, a, q)
            vis = b.clear_rays(role, cam, inner, boxes).sum()
            # Keep adequate movement in the roll also, but prefer smooth adjacent configurations.
            jump = np.linalg.norm(q - last)
            score = (
                min(23, vis) * 2
                + min(margin, 38) * 0.03
                - jump * 2.5
                - abs(dr) * 0.021
                - pitch * 0.07
            )
            if best is None or score > best[0]:
                best = (score, q, vis, margin, pitch, dr)
    if best is None:
        raise ValueError((a, t))
    return best


def candidate_loops(wide):
    result = {}
    for a in p.ARMS:
        q = p.Q0[a]
        result[a] = []
        for i in range(24):
            _, q, *_ = pick(a, i * np.pi / 12, q, wide)
            result[a].append(q)
    return result


def blend(s1, s2):
    chosen = {}
    for a in p.ARMS:
        role = "wrist_" + a

        def smooth(q, w):
            q = np.array(q)
            return q * (1 - 2 * w) + w * (
                np.roll(q, 1, axis=0) + np.roll(q, -1, axis=0)
            )

        qs1 = smooth(s1[a], 0.15)
        opts = []
        for i in range(24):
            candidates = []
            for gamma in [0.1, 0.25, 0]:
                q2 = smooth(s2[a], gamma)[i]
                for alpha in np.linspace(0, 1, 11):
                    q = qs1[i] * (1 - alpha) + q2 * alpha
                    F = p.flange(a, q)
                    C = F @ p.CAM[role]
                    margin = b.project(role, C, outer)[1].min()
                    ang = np.rad2deg(
                        np.arccos(np.clip(b.unit(B - C[:3, 3]) @ C[:3, 2], -1, 1))
                    )
                    if margin < 20 or ang > 10.0:
                        continue
                    vis = b.clear_rays(role, C, inner, b.oriented_boxes(p, a, q)).sum()
                    if vis < 20:
                        continue
                    pen = (
                        -alpha * 1.0
                        - (min(50, margin) - 20) * 0.015
                        - (min(23, vis) - 20) * 0.30
                        + max(0, ang - 8) * 0.13
                    )
                    candidates.append((q, pen))
            assert candidates, (a, i)
            opts.append(candidates)
        # Cyclic path through valid states, minimizing changes in individual joint angle.
        best = None
        for start in range(len(opts[0])):
            init = np.full(len(opts[0]), np.inf)
            init[start] = opts[0][start][1]
            hist = []
            for prev, nxt in zip(opts, opts[1:]):
                qa = np.array([k[0] for k in prev])
                qb = np.array([k[0] for k in nxt])
                dd = np.rad2deg(qa[:, None] - qb)
                worst = np.abs(dd).max(-1)
                val = (
                    init[:, None]
                    + 0.0007 * (dd * dd).sum(-1)
                    + 0.02 * np.maximum(worst - 15, 0) ** 2
                    + np.array([k[1] for k in nxt])
                )
                hist.append(val.argmin(0))
                init = val.min(0)
            dd = np.rad2deg(np.array([k[0] for k in opts[-1]]) - opts[0][start][0])
            init += (
                0.0007 * (dd * dd).sum(-1)
                + 0.02 * np.maximum(np.abs(dd).max(-1) - 15, 0) ** 2
            )
            ix = init.argmin()
            cost = init[ix]
            ixs = [ix]
            for v in reversed(hist):
                ix = v[ix]
                ixs.append(ix)
            if best is None or cost < best[0]:
                best = cost, ixs[::-1]
        chosen[a] = [o[ix][0].tolist() for o, ix in zip(opts, best[1])]

    return chosen


def refine(src):
    rng = np.random.default_rng(73)
    out = {}
    for a in p.ARMS:
        role = "wrist_" + a
        m = b.CAM_MODELS[role]
        K = np.array(m["K"])
        assert not any(m["D"])
        res = []
        for i, q0 in enumerate(np.array(src[a])):
            off = rng.normal(size=(5200, 6)) * np.deg2rad(
                [1.8, 2.0, 2.0, 2.6, 2.6, 3.8]
            )
            off[0] = 0
            q = q0 + off
            lo = (
                np.r_[
                    np.deg2rad([-150, 0, -170, -89, -89]),
                    p.DATA["arms"][a]["j6_range_rad"][0],
                ]
                + 0.018
            )
            hi = (
                np.r_[
                    np.deg2rad([150, 180, 0, 89, 89]),
                    p.DATA["arms"][a]["j6_range_rad"][1],
                ]
                - 0.018
            )
            F = p.flange(a, q)
            C = F @ p.CAM[role]
            delta = B - C[:, :3, 3]
            ang = np.rad2deg(
                np.arccos(
                    np.clip(
                        np.sum(delta * C[:, :3, 2], axis=1)
                        / np.linalg.norm(delta, axis=1),
                        -1,
                        1,
                    )
                )
            )
            coords = (outer - C[:, None, :3, 3]) @ C[:, :3, :3]
            uv = coords[:, :, :2] / coords[:, :, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
            margins = np.min(
                np.concatenate((uv, np.array([639, 479]) - uv), axis=-1), axis=(1, 2)
            )
            shift = np.linalg.norm(C[:, :3, 3] - C[0, :3, 3], axis=1)
            dev = np.linalg.norm(np.rad2deg(off), axis=1)
            acceptable = (
                ((q >= lo) & (q <= hi)).all(1)
                & (ang < 9.7)
                & (shift < 0.035)
                & (margins >= 42)
            )
            scores = (
                dev * 0.18
                + shift * 45
                - 0.015 * np.minimum(margins, 62)
                + 0.09 * np.maximum(ang - 8, 0)
            )
            best = None
            for s in np.argsort(np.where(acceptable, scores, np.inf))[:250]:
                if not acceptable[s]:
                    break
                vis = b.clear_rays(
                    role, C[s], inner, b.oriented_boxes(p, a, q[s])
                ).sum()
                if vis < 20:
                    continue
                rank = scores[s] + max(0, 24 - vis) * 1.8
                if best is None or rank < best[0]:
                    best = (rank, s, vis)
                if vis == 24 and scores[s] >= best[0]:
                    break
            if best is None:
                res.append(q0.tolist())
                print("unchanged", a, i, flush=True)
                continue
            _, s, vis = best
            res.append(q[s].tolist())
            print(
                a,
                i + 1,
                vis,
                round(margins[s]),
                round(ang[s], 1),
                round(dev[s], 1),
                flush=True,
            )
        out[a] = res

    return out


def expand_to_40(seeds):
    """Insert distinct board-facing pairs along the widest gaps of the 24-pair seed path."""
    Q = {arm: np.asarray(q) for arm, q in seeds.items()}

    def at(t, arm):
        i = min(int(t), len(Q[arm]) - 2)
        return (1 - (t - i)) * Q[arm][i] + (t - i) * Q[arm][i + 1]

    def frames(t):
        return {arm: p.flange(arm, at(t, arm)) for arm in p.ARMS}

    def distance(a, b):
        # Worst of the two arms. Both flange poses must be distinguishable.
        def sep(F, G):
            angle = R.from_matrix(F[:3, :3].T @ G[:3, :3]).magnitude()
            return max(
                np.linalg.norm(F[:3, 3] - G[:3, 3]) / 0.008, angle / np.deg2rad(3)
            )

        return min(sep(a[k], b[k]) for k in p.ARMS)

    chosen = {float(i): frames(i) for i in range(24)}
    pool = {}
    for i in range(23):
        for frac in (0.25, 0.375, 0.5, 0.625, 0.75):
            t = i + frac
            qs = {a: at(t, a) for a in p.ARMS}
            obs = b.observe(p, qs)
            common = np.logical_and.reduce(
                [v["visible"][:24] for v in obs.values()]
            ).sum()
            if common >= 20 and min(v["border_px"] for v in obs.values()) >= 30:
                pool[t] = frames(t)
    while len(chosen) < 40:
        scores = {
            t: min(distance(F, G) for G in chosen.values()) for t, F in pool.items()
        }
        t = max(scores, key=scores.get)
        if scores[t] < 1:
            raise ValueError("Insufficient distinct, visible paired targets")
        chosen[t] = pool.pop(t)
    return {a: [at(t, a) for t in sorted(chosen)] for a in p.ARMS}


def export(j, output):
    Q = {a: np.array(v) for a, v in j.items()}
    count = len(Q["left"])
    if count != 40 or len(Q["right"]) != count:
        raise ValueError("Expected 40 paired targets")
    d = {
        "schema": "ace10_paired_board_targets_v2",
        "mode": "Reference targets for offline preview and checked paired station sampling",
        "station": "ace10",
        "convention": "T_A_B maps homogeneous column vectors B to A; metres and wxyz quaternions. Per-arm T_base_link6 uses its OWN base. All left_base quantities use one common frame. Joint angles are absolute model angles in degrees, not increments.",
        "paired_capture": "Same index specifies the two arms at the same instant. IDs 1 to 40. Snapshot approach and return are not capture poses.",
        "reference_model_sha256": hashlib.sha256(
            (p.HERE / "board-camera-model.json").read_bytes()
        ).hexdigest(),
        "scene_sha256": hashlib.sha256(
            (p.HERE / "ace10-scene.json").read_bytes()
        ).hexdigest(),
        "board": dict(b.BOARD, center_left_base_m=B.tolist(), inner_count=24),
        "poses": [],
        "validation": {},
    }

    def mini(v):
        return dict(
            visible_inner_corners=int(v["visible"][:24].sum()),
            min_outer_border_px=round(v["border_px"], 2),
            center_off_axis_deg=round(v["angle_deg"], 3),
            camera_to_center_m=round(v["distance_m"], 5),
        )

    def matrix(x):
        return x.round(10).tolist()

    rows = []
    for i in range(count):
        qs = {a: Q[a][i] for a in p.ARMS}
        seen = b.observe(p, qs)
        data = {
            "id": i + 1,
            "arms": {},
            "predicted_views": {k: mini(v) for k, v in seen.items()},
        }
        for a, q in qs.items():
            f = p.flange(a, q)
            local = np.linalg.solve(p.BASE[a], f)
            c = seen["wrist_" + a]["T"]
            tt = p.tcp_xyz(a, f)
            data["arms"][a] = {
                "joints_deg": np.rad2deg(q).round(8).tolist(),
                "T_base_link6": matrix(local),
                "q_base_link6_wxyz": matrix(p.wxyz(local)),
                "T_left_base_link6": matrix(f),
                "T_left_base_wrist_optical": matrix(c),
                "tcp_left_base_m": matrix(tt),
            }
            rows.append(
                [
                    a,
                    i + 1,
                    *np.rad2deg(q).round(6),
                    *(local[:3, 3] * 1000).round(3),
                    *p.wxyz(local).round(9),
                    *(tt * 1000).round(3),
                    *(c[:3, 3] * 1000).round(3),
                    *p.wxyz(c).round(9),
                ]
            )
        d["poses"].append(data)
    # Every endpoint is held to a stronger criterion than the real image detector's minimum of 8.
    d["validation"]["nominal_targets"] = {
        r: {
            "min_visible_inner": min(
                x["predicted_views"][r]["visible_inner_corners"] for x in d["poses"]
            ),
            "min_outer_border_px": min(
                x["predicted_views"][r]["min_outer_border_px"] for x in d["poses"]
            ),
            "max_center_off_axis_deg": max(
                x["predicted_views"][r]["center_off_axis_deg"] for x in d["poses"]
            ),
        }
        for r in b.ROLES
    }
    d["validation"]["rotation_excitation_deg"] = {}
    for a, q in Q.items():
        fr = p.flange(a, q)
        v = R.from_matrix(fr[0, :3, :3].T @ fr[:, :3, :3]).as_rotvec()
        d["validation"]["rotation_excitation_deg"][a] = (
            np.rad2deg(np.linalg.svd(v - v.mean(0), compute_uv=False) / np.sqrt(len(v)))
            .round(2)
            .tolist()
        )
        assert d["validation"]["rotation_excitation_deg"][a][1] > 4
        print(a, "excitation", d["validation"]["rotation_excitation_deg"][a])
    for r, m in d["validation"]["nominal_targets"].items():
        assert m["min_visible_inner"] >= 20 and m["min_outer_border_px"] >= 19.99
    d["validation"]["tcp_axis_span_left_base_mm"] = {
        a: np.round(np.ptp(p.tcp_xyz(a, p.flange(a, q)), axis=0) * 1000, 1).tolist()
        for a, q in Q.items()
    }
    # Small independent camera extrinsic and placement perturbations are examples, not certified bounds.
    gen = np.random.default_rng(10643)
    stress = {r: {"min_visible_inner": 24, "min_outer_border_px": 999} for r in b.ROLES}
    for i in range(count):
        qs = {a: Q[a][i] for a in p.ARMS}
        boxes0 = sum((b.oriented_boxes(p, a, qs[a]) for a in p.ARMS), [])
        nom = b.observe(p, qs)
        for h in range(32):
            shift = gen.uniform(-0.015, 0.015, 2)
            B1, inn, ext, n = b.pattern_world(p.DATA, (shift[0], shift[1], 0.0))
            centers = {}
            boxes = list(boxes0)
            for r in b.ROLES:
                delta = b.pose_matrix(
                    R.from_rotvec(
                        b.unit(gen.normal(size=3)) * np.deg2rad(gen.uniform(0, 2))
                    ).as_matrix(),
                    b.unit(gen.normal(size=3)) * gen.uniform(0, 0.005),
                )
                centers[r] = nom[r]["T"] @ delta
                if r != "front":
                    a = r.split("_")[-1]
                    idx = next(j for j, o in enumerate(boxes) if o[0] == a + "/camera")
                    boxes[idx] = (boxes[idx][0], centers[r], boxes[idx][2])
            for r, C in centers.items():
                pts = np.vstack([inn, ext])
                _, m = b.project(r, C, pts)
                num = int(((m[:24] >= 0) & b.clear_rays(r, C, inn, boxes)).sum())
                stress[r]["min_visible_inner"] = min(
                    stress[r]["min_visible_inner"], num
                )
                stress[r]["min_outer_border_px"] = min(
                    stress[r]["min_outer_border_px"], round(float(m[-4:].min()), 2)
                )
    d["validation"]["perturbation_test"] = {
        "scenarios_per_pair": 32,
        "seed": 10643,
        "assumptions": "Board X and Y each uniform +/-15 mm. Each camera translated by up to 5 mm and rotated by up to 2 degrees, independently in its optical frame. Samples are not a worst-case guarantee. Arm link geometry unchanged.",
        "result": stress,
    }
    # Check joint and tool workspaces and inter-arm link AABBs at 25 interpolation times, including the snapshot approach and return.
    paths = {
        a: np.array(
            [
                p.segment(s, t)
                for s, t in zip(np.vstack([p.Q0[a], q]), np.vstack([q, p.Q0[a]]))
            ]
        )
        for a, q in Q.items()
    }
    bounds = {}
    heights = {}
    for a, path in paths.items():
        arr = path.reshape(-1, 6)
        assert all(p.legal(a, q) for q in arr)
        bounds[a] = p.motion_boxes(a, arr)
        g = p.DATA["arms"][a]
        tcp = p.tcp_xyz(a, np.linalg.inv(p.BASE[a]) @ p.flange(a, arr))
        box = g["workspace_box_base"]
        assert ((tcp >= box["min"]) & (tcp <= box["max"])).all()
        heights[a] = round(
            float(
                np.min((tcp - g["table_point_base"]) @ g["table_normal_base"]) * 1000
            ),
            1,
        )
    A = bounds["left"][:, :, None]
    Z = bounds["right"][:, None, :]
    gaps = np.maximum(A[..., 0, :] - Z[..., 1, :], Z[..., 0, :] - A[..., 1, :])
    gap = float(np.linalg.norm(gaps.clip(min=0), axis=-1).min() * 1000)
    d["validation"]["discrete_motion"] = {
        "samples_per_segment": 25,
        "segments": count + 1,
        "interpolation_laws": [
            "joint-linear",
            "each-axis common angular speed, separately per arm; both normalized to segment fraction",
        ],
        "joint_and_configured_tcp_workspace_ok": True,
        "min_tcp_table_mm": heights,
        "min_inter_arm_aabb_separation_mm": round(gap, 1),
    }
    print("VALIDATION", json.dumps(d["validation"]))

    with (output / "ACE10-targets.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["arm", "paired_pose_id"]
            + [f"joint{i}_deg" for i in range(1, 7)]
            + [f"own_base_link6_{x}_mm" for x in "xyz"]
            + [f"own_base_link6_q{x}" for x in "wxyz"]
            + [f"left_base_tcp_{x}_mm" for x in "xyz"]
            + [f"left_base_wrist_optical_{x}_mm" for x in "xyz"]
            + [f"left_base_wrist_optical_q{x}" for x in "wxyz"]
        )
        w.writerows(rows)

    seq = {
        a: np.deg2rad([r["arms"][a]["joints_deg"] for r in d["poses"]]) for a in p.ARMS
    }
    counts = {r: 24 for r in b.ROLES}
    borders = {r: 999.0 for r in b.ROLES}
    common = 24
    for i in range(count - 1):
        path = {
            a: p.segment(seq[a][i], seq[a][i + 1], n=97).reshape(-1, 6) for a in p.ARMS
        }
        for qs in zip(*path.values()):
            seen = b.observe(p, dict(zip(p.ARMS, qs)))
            visible = []
            for r, v in seen.items():
                mask = v["visible"][:24]
                visible.append(mask)
                counts[r] = min(counts[r], int(mask.sum()))
                borders[r] = min(borders[r], round(v["border_px"], 2))
            common = min(common, int(np.logical_and.reduce(visible).sum()))
    d["joint_interpolation"] = {
        "subsegments_per_leg": p.TRANSIT_DIVISIONS,
        "coordinates": "Each arm in its own absolute joint coordinates. Both arms share segment progress. One native paired joint move per leg. No interior stop or exposure.",
        "legs": [],
    }
    for a0, a1 in zip([0] + list(range(1, count + 1)), list(range(1, count + 1)) + [0]):
        qs = lambda a, k: seq[a][k - 1] if k else p.Q0[a]
        d["joint_interpolation"]["legs"].append(
            {
                "from": a0,
                "to": a1,
                "zero_means_snapshot": True,
                "interior_joint_degrees": {
                    a: np.rad2deg(
                        np.linspace(qs(a, a0), qs(a, a1), p.TRANSIT_DIVISIONS + 1)[1:-1]
                    )
                    .round(7)
                    .tolist()
                    for a in p.ARMS
                },
            }
        )
    d["validation"]["between_capture_poses"] = {
        "segments": count - 1,
        "steps_per_segment": 97,
        "interpolation_laws": 2,
        "includes_approach_and_return": False,
        "min_visible_inner": counts,
        "min_common_inner": common,
        "min_outer_border_px": borders,
    }
    print(d["validation"]["between_capture_poses"])
    assert common >= 14
    (output / "ACE10-board-poses.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", required=True, type=Path)
    args = cli.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    export(
        expand_to_40(refine(blend(candidate_loops(False), candidate_loops(True)))),
        args.output_dir,
    )
