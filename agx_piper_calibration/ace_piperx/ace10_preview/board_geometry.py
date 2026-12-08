"""Board geometry and RGB projection, in left_base metres and OpenCV optical axes."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
MODEL=json.loads((HERE/'board-camera-model.json').read_text())
CAM_MODELS=MODEL['cameras']
BOARD=MODEL['board']
ROLES=('front','wrist_left','wrist_right')

def unit(a):
    return a/np.linalg.norm(a)

def pattern_world(config, shift=(0,0,0)):
    arm=config['arms']['left']
    n=unit(np.array(arm['table_normal_base']))
    ref=np.array(arm['table_point_base'])
    x,y=BOARD['center_xy_left_base_m']
    z=ref[2]-(n[0]*(x-ref[0])+n[1]*(y-ref[1]))/n[2]
    center=np.array([x,y,z])+n*BOARD['top_offset_normal_m']+np.asarray(shift)
    u=unit(np.cross(n,[1.,0,0]))*-1.
    v=unit(np.cross(u,n))  # +X/-X image row depends on board perspective, normal toward viewer = u x (-v)
    def world(x,y):return center+np.asarray(x)[...,None]*u+np.asarray(y)[...,None]*v
    s=BOARD['square_m']
    w,h=BOARD['squares_xy']
    inner=np.array([world((i-w/2)*s,(j-h/2)*s) for j in range(1,h) for i in range(1,w)])
    outer=np.array([world((i-w/2)*s,(j-h/2)*s) for i,j in [(0,0),(w,0),(w,h),(0,h)]])
    return center,inner,outer,n

def project(role,T,points):
    model=CAM_MODELS[role]
    K=np.array(model['K'])
    camera=(np.asarray(points)-T[:3,3])@T[:3,:3]
    z=camera[:,2]
    x,y=(camera[:,:2]/np.maximum(z[:,None],1e-8)).T
    k1,k2,p1,p2,k3=model['D'];r=x*x+y*y;f=1+r*(k1+r*(k2+r*k3))
    pix=np.column_stack((K[0,0]*(x*f+2*p1*x*y+p2*(r+2*x*x))+K[0,2],K[1,1]*(y*f+p1*(r+2*y*y)+2*p2*x*y)+K[1,2]))
    margin=np.min(np.c_[pix[:,0],pix[:,1],model['width_px']-1-pix[:,0],model['height_px']-1-pix[:,1]],axis=1)
    return pix,np.where(z>0,margin,-np.inf)

def pose_matrix(axis,position):
    M=np.eye(4);M[:3,:3]=axis;M[:3,3]=position;return M

def facing(pos, aim, roll):
    z=unit(aim-pos)
    x=unit(np.array([0.,-1.,0.])-z*np.dot([0.,-1.,0.],z))
    R=np.column_stack((x,np.cross(z,x),z))@Rotation.from_euler('z',roll,degrees=True).as_matrix()
    return pose_matrix(R,pos)

def oriented_boxes(p,arm,q):
    frames=p.bodies(arm,q)
    boxes=[(arm+'/'+k,fr[0],p.CAD[k+'_bounds']) for k,fr in frames.items()]
    cam=p.flange(arm,q)@p.CAM['wrist_'+arm]
    boxes.append((arm+'/camera',cam,np.array([[-.045,-.020,-.032],[.045,.020,.008]])))
    return boxes

def clear_rays(role,T,points,boxes):
    # Segment/slab test against conservative oriented link and camera boxes.
    # Exclude the emitting camera's own housing. Keep both grippers and wrists.
    origin=T[:3,3];free=np.ones(len(points),bool)
    for name,frame,bnd in boxes:
        if role=='wrist_'+name.split('/')[0] and name.endswith('/camera'):continue
        o=(origin-frame[:3,3])@frame[:3,:3];d=(points-origin)@frame[:3,:3]
        parallel=np.abs(d)<1e-10
        inv=np.divide(1.,d,out=np.ones_like(d),where=~parallel)
        a,b=(bnd[0]-o)*inv,(bnd[1]-o)*inv
        near=np.where(parallel,-np.inf,np.minimum(a,b)).max(axis=1)
        far=np.where(parallel,np.inf,np.maximum(a,b)).min(axis=1)
        missed=(parallel&((o<bnd[0])|(o>bnd[1]))).any(axis=1)
        hit=(np.maximum(near,1e-6)<=np.minimum(far,1-1e-6))&~missed
        free &= ~hit
    return free

def observe(p, qs, shift=(0,0,0)):
    center,inner,outer,normal=pattern_world(p.DATA,shift)
    pts=np.vstack([inner,outer]); boxes=sum((oriented_boxes(p,a,qs[a]) for a in p.ARMS),[])
    cams={'front':p.CAM['front'],**{'wrist_'+a:p.flange(a,qs[a])@p.CAM['wrist_'+a] for a in p.ARMS}}
    result={}
    for role,T in cams.items():
        px,margins=project(role,T,pts)
        free=clear_rays(role,T,pts,boxes)
        vec=unit(center-T[:3,3]);angle=np.rad2deg(np.arccos(np.clip(np.dot(vec,T[:3,2]),-1,1)))
        facing_front=(T[:3,3]-center)@normal>0
        result[role]=dict(T=T,uv=px,clear=free,visible=(margins>=0)&free&facing_front,
                          angle_deg=float(angle),border_px=float(margins[-4:].min()),distance_m=float(np.linalg.norm(center-T[:3,3])))
    return result
