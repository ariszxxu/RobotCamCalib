#!/usr/bin/env python3
"""Offline four-transform calibration from ace_calibration_sample.py sessions.

Usage: python solve_ace_four_extrinsics.py SESSION --output result.json
Requires numpy, scipy and opencv-contrib-python. Nonzero native RealSense inverse
or modified Brown distortion additionally needs pyrealsense2. Keep the board
and front camera fixed during each arm's samples. The two arm sessions may
use different fixed board locations. Matrix translations are in metres.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def matrix(rot, pos):
    T = np.eye(4)
    T[:3,:3], T[:3,3] = rot, np.asarray(pos).reshape(3)
    return T


def pack(T):
    return np.r_[Rotation.from_matrix(T[:3,:3]).as_rotvec(), T[:3,3]]


def unpack(x):
    return matrix(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:])


def mean_pose(poses):
    mats = np.asarray(poses)
    return matrix(Rotation.from_matrix(mats[:,:3,:3]).mean().as_matrix(),
                  np.median(mats[:,:3,3], axis=0))


def camera_rays(meta, pixels):
    K = np.asarray(meta['K'], dtype=float).reshape(3,3)
    info = meta['distortion']
    D = np.asarray(info['coeffs'], dtype=float)
    model = str(info.get('model','')).lower().split('.')[-1]
    if not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0 or not np.isfinite(D).all():
        raise ValueError('Invalid camera intrinsics')
    f = K[[0,1],[0,1]]
    raw = (pixels-K[:2,2])/f
    if not np.any(D):
        return raw, f
    if model in ('brown_conrady','plumb_bob','rational_polynomial'):
        return cv2.undistortPoints(pixels[:,None], K, D).reshape(-1,2), f
    if model not in ('inverse_brown_conrady','modified_brown_conrady'):
        raise ValueError(f'Unsupported nonzero distortion model {model!r}')
    import pyrealsense2 as rs
    intr = rs.intrinsics()
    intr.width, intr.height = int(meta['width']), int(meta['height'])
    intr.fx, intr.fy = map(float, f)
    intr.ppx, intr.ppy = map(float, K[:2,2])
    intr.model, intr.coeffs = getattr(rs.distortion, model), D.tolist()
    if model == 'inverse_brown_conrady':
        return np.array([rs.rs2_deproject_pixel_to_point(intr, p.tolist(), 1.)[:2] for p in pixels]), f
    # The SDK defines projection for modified Brown. Invert that projection.
    result = []
    for pixel, guess in zip(pixels, raw):
        def error(x):
            return np.asarray(rs.rs2_project_point_to_pixel(intr, [float(x[0]),float(x[1]),1.]))-pixel
        fit = least_squares(error, guess, diff_step=.001)
        if np.linalg.norm(error(fit.x)) > .02:
            raise ValueError('Modified Brown ray inversion failed')
        result.append(fit.x)
    return np.asarray(result), f


def board_view(meta, corners):
    ids = np.asarray(meta['corner_ids'], dtype=int)
    pixels = np.asarray(meta['corners_px'], dtype=float)
    if (ids.ndim != 1 or len(ids)<8 or pixels.shape!=(len(ids),2) or len(set(ids))!=len(ids)
            or np.any(ids<0) or np.any(ids>=len(corners)) or not np.isfinite(pixels).all()):
        raise ValueError('Invalid ChArUco corner observations')
    P = corners[ids]
    uv, f = camera_rays(meta, pixels)
    _, rv, tv, _ = cv2.solvePnPGeneric(P,uv,np.eye(3),None,flags=cv2.SOLVEPNP_IPPE)
    choices = []
    for r,t in zip(rv,tv):
        R = cv2.Rodrigues(r)[0]
        xyz = P@R.T + t.ravel()
        if not np.isfinite(xyz).all() or xyz[:,2].min()<=0:
            continue
        error=np.sqrt(np.mean(np.sum(((xyz[:,:2]/xyz[:,2,None]-uv)*f)**2,axis=1)))
        choices.append((error,r,t))
    choices.sort(key=lambda c:c[0])
    if not choices or choices[0][0]>2.0:
        return None
    if len(choices)>1 and choices[1][0]-choices[0][0]<.10:
        angle=Rotation.from_matrix(cv2.Rodrigues(choices[0][1])[0].T@cv2.Rodrigues(choices[1][1])[0]).magnitude()
        if angle>np.deg2rad(5):
            return None
    _,r,t=choices[0]
    r,t=cv2.solvePnPRefineLM(P,uv,np.eye(3),None,r.copy(),t.copy())
    T=matrix(cv2.Rodrigues(r)[0],t)
    return {'P':P,'uv':uv,'f':f,'T':T}


def reprojection(T, view):
    xyz=view['P']@T[:3,:3].T+T[:3,3]
    # Penalize a trial step that crosses the camera plane without singular residuals.
    proj=xyz[:,:2]/np.maximum(xyz[:,2,None],1e-5)
    return ((proj-view['uv'])*view['f']).ravel()


def read_arm(session, arm, plan, corners):
    rows=[]; rejected=[]
    wrist='wrist_'+arm
    paired=plan.get('sample_schema')=='ace_paired_capture_v1'
    directory=session/'samples'/('paired' if paired else arm)
    paths=sorted(directory.glob('*/sample.json'))
    if paired and len(paths)!=plan['minimum_accepted_per_arm']:
        raise ValueError('Incomplete paired session: number of committed triplets does not match plan')
    for index,path in enumerate(paths):
        d=json.loads(path.read_text())
        if paired and (d.get('schema')!=plan['sample_schema'] or d.get('active_arms')!=['left','right']
                       or set(d['camera'])!={'front','wrist_left','wrist_right'}
                       or d.get('sample_id')!=index+1 or d.get('pose_id')!=plan['capture_pose_ids'][index]):
            raise ValueError(f'{path}: invalid paired sample identity or missing camera')
        if (not paired and d['active_arm']!=arm) or d['split'] not in ('train','holdout'):
            raise ValueError(f'{path}: arm/split mismatch')
        views={}
        for role in ('front',wrist):
            meta=d['camera'][role]
            if meta['serial']!=plan['cameras'][role]['serial']:
                raise ValueError(f'{path}: {role} serial mismatch')
            views[role]=board_view(meta,corners)
        if any(v is None for v in views.values()):
            rejected.append(path.parent.name)
            continue
        A=np.asarray(d['camera'][wrist]['T_base_link6_m'][arm],dtype=float)
        if (A.shape!=(4,4) or not np.isfinite(A).all() or not np.allclose(A[3],[0,0,0,1])
                or not np.allclose(A[:3,:3].T@A[:3,:3],np.eye(3),atol=1e-4)
                or np.linalg.det(A[:3,:3])<.999):
            raise ValueError(f'{path}: invalid FK')
        rows.append((d['split'], A, views[wrist], views['front']))
    return rows,rejected


def solve_arm(rows):
    train=[r for r in rows if r[0]=='train']
    held=[r for r in rows if r[0]=='holdout']
    if len(train)<6 or len(held)<2:
        raise ValueError(f'Insufficient usable views: {len(train)} train, {len(held)} holdout')
    A=np.stack([r[1] for r in train])
    axes=Rotation.from_matrix(A[0,:3,:3].T@A[:,:3,:3]).as_rotvec()
    second=np.linalg.svd(axes-axes.mean(0),compute_uv=False)[1]/np.sqrt(len(axes))
    if second<np.deg2rad(2):
        raise ValueError('Training rotations need more excitation about a second independent axis')
    W=np.stack([r[2]['T'] for r in train])
    F=mean_pose([r[3]['T'] for r in train])
    # A = base_from_link6; W = wrist_from_board. A X W is constant within this arm's session.
    rot,pos=cv2.calibrateHandEye(A[:,:3,:3],A[:,:3,3],W[:,:3,:3],W[:,:3,3],method=cv2.CALIB_HAND_EYE_PARK)
    X=matrix(rot,pos)
    if not np.isfinite(X).all() or np.linalg.det(rot)<.99:
        raise ValueError('Hand-eye initialization is singular')
    Y=mean_pose([fv['T']@np.linalg.inv(a@X@wv['T']) for _,a,wv,fv in train])
    def residuals(x, samples):
        X,Y,F=(unpack(v) for v in np.split(x,3))
        blocks=[]
        for _,a,wrist,front in samples:
            blocks.extend((reprojection(np.linalg.solve(Y@a@X,F),wrist),reprojection(F,front)))
        return np.concatenate(blocks)
    fit=least_squares(residuals,np.r_[pack(X),pack(Y),pack(F)],args=(train,),
                      loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=180)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('Reprojection refinement did not converge')
    X,Y,F=(unpack(v) for v in np.split(fit.x,3))
    distances=[];angles=[]
    for _,a,wv,fv in held:
        delta=np.linalg.solve(fv['T'],Y@a@X@wv['T'])
        distances.append(float(np.linalg.norm(delta[:3,3])*1000))
        angles.append(float(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude())))
    # Coordinates from unit rays, scaled by fx/fy: pixel-equivalent Euclidean errors.
    def rms(samples):
        xy=residuals(fit.x,samples).reshape(-1,2)
        return float(np.sqrt(np.mean(np.sum(xy*xy,axis=1))))
    return X,Y,{'train_views':len(train),'holdout_views':len(held),'secondary_rotation_deg':float(np.rad2deg(second)),
                'train_ray_rmse_px_equiv':rms(train),'holdout_ray_rmse_px_equiv':rms(held),
                'holdout_closure_translation_mm':distances,'holdout_closure_rotation_deg':angles}


def calibrate(session):
    plan=json.loads((session/'plan.json').read_text())
    g=plan['board']
    board=cv2.aruco.CharucoBoard(tuple(g['squares']),float(g['square_m']),float(g['marker_m']),
                                 cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,g['dictionary'])))
    board.setLegacyPattern(False)
    corners=board.getChessboardCorners().astype(float)
    matrices={}; diagnostics={}
    for arm in ('left','right'):
        rows,bad=read_arm(session,arm,plan,corners)
        X,Y,report=solve_arm(rows)
        matrices[f'T_{arm}_link6_{arm}_wrist_optical']=X.tolist()
        matrices[f'T_front_optical_{arm}_base']=Y.tolist()
        diagnostics[arm]={**report,'rejected_pnp_sample_folders':bad}
    return {'station':plan['station'],'source_session':str(session.resolve()),'status':'offline_candidate',
            'convention':'T_A_B maps p_B into p_A; homogeneous column vectors; translation metres',
            'cameras':plan['cameras'],'transforms':matrices,'diagnostics':diagnostics}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('session',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=calibrate(args.session)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
