"""Local, offline ACE10 Viser preview. Python packages: viser==1.1.1 numpy scipy opencv-contrib-python."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'ace10-scene.json').read_text())
CAD = np.load(HERE / 'piper-x-cad.npz')
ARMS = ('left', 'right')
PALETTE = {'left': (19, 172, 177), 'right': (226, 126, 54)}
LINKS = ['base_link'] + [j['child'] for j in DATA['joints']]
Q0 = {k: np.array(DATA['center'][k]['center_rad']) for k in ARMS}
BASE = {k: np.array(v) for k, v in DATA['to_left'].items()}
CAM = {k: np.array(v['transform']) for k, v in DATA['cameras'].items()}


def wxyz(T):
    return np.roll(Rotation.from_matrix(T[:3, :3].copy()).as_quat(), 1)


def flange(arm, q):
    """ACE_Cap's modified DH, preserving any leading batch axes."""
    q = np.asarray(q)
    out = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
    for i, (d, a, alpha, offset) in enumerate(DATA['mdh']):
        c, s = np.cos(q[..., i]+offset), np.sin(q[..., i]+offset)
        ca, sa = np.cos(alpha), np.sin(alpha)
        T = np.zeros_like(out)
        T[..., 0, 0], T[..., 0, 1], T[..., 0, 3] = c, -s, a
        T[..., 1, 0], T[..., 1, 1], T[..., 1, 2], T[..., 1, 3] = ca*s, ca*c, -sa, -sa*d
        T[..., 2, 0], T[..., 2, 1], T[..., 2, 2], T[..., 2, 3] = sa*s, sa*c, ca, ca*d
        T[..., 3, 3] = 1
        out = out @ T
    return BASE[arm] @ out


def tcp_xyz(arm, F):
    return F[..., :3, 3] + DATA['arms'][arm]['tip_z_m'] * F[..., :3, 2]


def shown_points(mode, arm, F):
    if mode == '夹爪尖端 TCP':
        return tcp_xyz(arm, F)
    if mode == '腕相机光心':
        return (F @ CAM['wrist_'+arm])[..., :3, 3]
    return F[..., :3, 3]


def bodies(arm, q):
    """Vendor URDF link frames, with the observed finger opening fixed throughout."""
    q = np.atleast_2d(q)
    frames = {'base_link': np.broadcast_to(BASE[arm], (len(q), 4, 4))}
    opening = max(0, DATA['center'][arm]['gripper_mm'])/1000
    for i, joint in enumerate(DATA['joints']):
        T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        if joint['kind'] == 'revolute':
            T[:, :3, :3] = Rotation.from_rotvec(q[:, i, None] * joint['axis']).as_matrix()
        if joint['kind'] == 'prismatic':
            # URDF reports opposite signed displacement on joint8.
            sign = -1 if joint['child'] == 'link8' else 1
            T[:, :3, 3] = sign * opening/2 * np.array(joint['axis'])
        frames[joint['child']] = frames[joint['parent']] @ np.array(joint['origin']) @ T
    return frames


def legal(arm, q):
    low = np.array([-2.617994, 0, -2.967060, -1.553344, -1.553344, DATA['arms'][arm]['j6_range_rad'][0]])
    high = np.array([2.617994, 3.141593, 0, 1.553344, 1.553344, DATA['arms'][arm]['j6_range_rad'][1]])
    return np.all((q >= low+.005) & (q <= high-.005))


TRANSIT_DIVISIONS = 6


def interpolate(q, next_q, fraction, law=0):
    """Offline path through six equal joint-space subsegments between capture poses."""
    fraction = np.clip(np.asarray(fraction, dtype=float), 0, 1)[..., None]
    d = next_q-q
    if law == 0:
        return q+fraction*d
    u = fraction*TRANSIT_DIVISIONS
    i = np.minimum(np.floor(u), TRANSIT_DIVISIONS-1)
    step = d/TRANSIT_DIVISIONS
    return q+i*step+np.sign(step)*np.minimum((u-i)*np.max(abs(step)),abs(step))


def segment(q, next_q, n=25):
    return np.stack([interpolate(q,next_q,np.linspace(0,1,n),k) for k in (0,1)])


def box_bounds(T, bounds):
    mid = (bounds[0]+bounds[1])/2
    half = (bounds[1]-bounds[0])/2
    c = T[:,:3,:3]@mid + T[:,:3,3]
    e = np.abs(T[:,:3,:3])@half
    return np.stack([c-e,c+e],axis=1)


def motion_boxes(arm, qs):
    frames = bodies(arm, qs)
    boxes = [box_bounds(frames[k], CAD[k+'_bounds']) for k in LINKS]
    C = flange(arm, qs) @ CAM['wrist_'+arm]
    # Housing approximation from ACE_Cap wrist envelope (90 mm wide,
    # 20 mm radius, centre 12 mm behind optical origin).
    boxes.append(box_bounds(C, np.array([[-.045,-.020,-.032],[.045,.020,.008]])))
    return np.stack(boxes,axis=1)


def signed_box_gaps(boxes, c, dims):
    # Distance between world-axis-aligned boxes. Negative denotes modeled overlap.
    delta = np.maximum(boxes[...,0,:]-(c+dims/2), (c-dims/2)-boxes[...,1,:])
    return np.linalg.norm(np.maximum(delta,0),axis=-1)+np.minimum(delta.max(axis=-1),0)


if __name__=='__main__':
    import sys
    from board_viewer import main
    main(sys.modules[__name__])
