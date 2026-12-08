"""Mac-local paired pose inspection. No robot, camera, CAN, or network client API."""
from pathlib import Path
import json, time, argparse, hashlib
import cv2
import numpy as np
import viser
from scipy.spatial.transform import Rotation
import board_geometry as bg

ROLES=bg.ROLES
NAMES={'front':'固定前视','wrist_left':'左腕','wrist_right':'右腕'}
COLORS={'front':(75,108,166),'wrist_left':(11,158,153),'wrist_right':(221,122,45)}

def pattern_mesh(p,outer):
    w,h=bg.BOARD['squares_xy']
    ar=cv2.aruco.CharucoBoard((w,h),bg.BOARD['square_m'],bg.BOARD['marker_m'],cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50))
    ar.setLegacyPattern(False)
    # Segment dark runs in the actual OpenCV-generated board into rectangles.
    img=ar.generateImage((w*112,h*112))
    def rect(a,b,c,d):
        return outer[0]+np.array([[a,b],[c,b],[c,d],[a,d]])@np.stack([(outer[1]-outer[0])/img.shape[1],(outer[3]-outer[0])/img.shape[0]])
    ys=np.r_[0,np.flatnonzero(np.any(np.diff(img,axis=0)!=0,axis=1))+1,img.shape[0]]
    quads=[]
    for y0,y1 in zip(ys,ys[1:]):
        mask=img[y0]<100;starts=np.flatnonzero(mask&~np.r_[False,mask[:-1]])
        ends=np.flatnonzero(mask&~np.r_[mask[1:],False])+1
        for a,c in zip(starts,ends):quads.append(rect(a,y0,c,y1))
    return np.array(quads)

def camera_outline(role,T,depth=.088):
    m=bg.CAM_MODELS[role];K=np.array(m['K'])
    uv=np.array([[[0.,0]],[[639.,0]],[[639.,479]],[[0.,479]]])
    xy=cv2.undistortPoints(uv,K,np.array(m['D'])).reshape(-1,2)
    end=np.c_[xy,np.ones(4)]*depth@T[:3,:3].T+T[:3,3]
    return np.concatenate((np.stack([np.broadcast_to(T[:3,3],end.shape),end],axis=1),np.stack([end,np.roll(end,-1,axis=0)],axis=1)))

def image(role,outer,black,obs,shift):
    im=np.empty((480,640,3),dtype=np.uint8);im[:]=[222,230,232]
    def poly(x):
        a,_=bg.project(role,obs['T'],x.reshape(-1,3)+shift)
        return np.clip(a.reshape(x.shape[:-1]+(2,)),-8000,8000).astype(np.int32)
    cv2.fillConvexPoly(im,poly(outer),(250,249,241))
    cv2.fillPoly(im,list(poly(black)),(46,58,62))
    for pixel,free in zip(obs['uv'][:24],obs['visible'][:24]):
        if np.max(np.abs(pixel))>2000:continue
        pt=tuple(np.rint(pixel).astype(int))
        if free:cv2.circle(im,pt,3,(19,163,124),-1,cv2.LINE_AA)
        else:cv2.drawMarker(im,pt,(217,64,74),cv2.MARKER_TILTED_CROSS,10,2)
    cv2.line(im,(312,240),(328,240),(84,118,138));cv2.line(im,(320,232),(320,248),(84,118,138))
    return cv2.resize(im,(360,270),interpolation=cv2.INTER_AREA)

def main(p):
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--port',type=int,default=8794)
    cli.add_argument('--export-only',action='store_true',help='verify frozen data and exit');args=cli.parse_args()
    config=json.loads((p.HERE/'ACE10-board-poses.json').read_text())
    for filename,key in [('board-camera-model.json','reference_model_sha256'),('ace10-scene.json','scene_sha256')]:
        if hashlib.sha256((p.HERE/filename).read_bytes()).hexdigest()!=config[key]:
            raise ValueError(f'{filename} differs from the model used to verify the hardcoded poses')
    if any(bg.CAM_MODELS[r]['serial']!=p.DATA['cameras'][r]['serial'] for r in ROLES):
        raise ValueError('Camera serial mismatch between station and RGB projection models')
    Q={a:np.deg2rad([row['arms'][a]['joints_deg'] for row in config['poses']]) for a in p.ARMS}
    count=len(config["poses"])
    assert count>=2 and all(q.shape==(count,6) for q in Q.values())
    for a,values in Q.items():
        for i,q in enumerate(values):
            f=p.flange(a,q)
            assert p.legal(a,q) and np.allclose(np.linalg.solve(p.BASE[a],f),config['poses'][i]['arms'][a]['T_base_link6'],atol=1e-7)
    if args.export_only:return
    server=viser.ViserServer(host='127.0.0.1',port=args.port,label='ACE10 · 三相机共同视野')
    s,g=server.scene,server.gui
    g.configure_theme(control_width='medium',show_logo=False,show_share_button=False,brand_color=(19,138,140))
    s.set_up_direction('+z')
    B,inner,outer,normal=bg.pattern_world(p.DATA)
    cfg=p.DATA['arms']['left']
    table_R=Rotation.align_vectors([normal],[[0,0,1]])[0]
    s.add_grid('/table',1.28,1.32,plane='xy',cell_size=.05,section_size=.25,cell_color=(186,201,204),section_color=(138,163,170),
               plane_color=(225,235,235),plane_opacity=.67,position=cfg['table_point_base'],wxyz=np.roll(table_R.as_quat(),1))
    s.add_frame('/base_axes',axes_length=.085,axes_radius=.002)
    for a in p.ARMS:s.add_label('/label_'+a,'左基座' if a=='left' else '右基座',position=p.BASE[a][:3,3]+[-.02,0,.065],font_screen_scale=.68)
    board=s.add_frame('/board',show_axes=False)
    tris=np.array([[0,1,2],[0,2,3]])
    # Mesh quads are double-sided. Raise ink 0.15 mm for depth stability.
    s.add_mesh_simple('/board/paper',outer,tris,color=(250,249,242),side='double')
    black=pattern_mesh(p,outer);faces=(tris[None]+np.arange(len(black))[:,None,None]*4).reshape(-1,3)
    s.add_mesh_simple('/board/ink',(black+normal*.00015).reshape(-1,3),faces,color=(35,47,52),side='double')
    s.add_label('/board/name','共用 ChArUco 标定板',position=outer[0]+[0,0,.013],font_screen_scale=.68,anchor='bottom-left')
    robots={}; frames={};frusta={};rays={}
    for a in p.ARMS:
        robots[a]={}
        for k in p.LINKS:
            color=p.PALETTE[a] if k in ('link1','link4','link6') else (196,207,206) if k not in ('base_link','link7','link8') else (67,84,90)
            robots[a][k]=s.add_mesh_simple('/'+a+'/'+k,p.CAD[k+'_v'],p.CAD[k+'_f'],color=color)
    for role in ROLES:
        frames[role]=s.add_frame('/cameras/'+role,axes_length=.039,axes_radius=.0014)
        if role!='front':s.add_box('/cameras/'+role+'/housing',dimensions=(.09,.04,.04),position=(0,0,-.012),color=COLORS[role],opacity=.5)
        else:s.add_label('/cameras/front/name','固定前视 · DC1',position=(0,0,-.036),font_screen_scale=.66)
        frusta[role]=s.add_line_segments('/frusta/'+role,np.zeros((8,2,3)),COLORS[role],thickness=1.7,thickness_units="screen")
        rays[role]=s.add_line_segments('/axes/'+role,np.zeros((1,2,3)),COLORS[role],thickness=1.6,thickness_units="screen")
    sampled={a:p.flange(a,Q[a]) for a in p.ARMS}
    names=('夹爪尖端 TCP','腕相机光心','link6 法兰')
    # Segment zero is the approach from the station snapshot. The last segment is the return.
    paths={a:np.array([p.segment(x,y) for x,y in zip(np.vstack([p.Q0[a],Q[a]]),np.vstack([Q[a],p.Q0[a]]))]) for a in p.ARMS}
    path_bounds={a:p.motion_boxes(a,paths[a].reshape(-1,6)).reshape(count+1,2,25,-1,2,3) for a in p.ARMS}
    dots={};lines={};num_anchor={};nums={}
    for a in p.ARMS:
        dots[a]=s.add_point_cloud('/route/'+a+'/points',p.tcp_xyz(a,sampled[a]),p.PALETTE[a],point_size=.0065,point_shape='circle')
        lines[a]=s.add_line_segments('/route/'+a+'/path',np.zeros((1,2,3)),p.PALETTE[a],thickness=1.5,thickness_units="screen")
        num_anchor[a]=s.add_frame('/route/'+a+'/numbers',show_axes=False,visible=False)
        nums[a]=[s.add_label('/route/'+a+'/numbers/'+str(i),f'{i:02d}',position=pt,font_screen_scale=.55) for i,pt in enumerate(p.tcp_xyz(a,sampled[a]),1)]
    g.add_markdown('## ACE10 · 三相机共同视野\n青色为左腕，橙色为右腕，蓝色为固定前视。细线是相机实际光轴。')
    target=g.add_slider('双臂配对姿态',min=1,max=count+1,step=1,initial_value=1,hint=f'1–{count} 为拍摄姿态。末项为返回起点。')
    along=g.add_slider('至目标的行程 (%)',0,100,1,100)
    tracked=g.add_dropdown('轨迹参考点',names)
    summary=g.add_markdown('')
    with g.add_folder('三路图像投影',expand_by_default=True):
        g.add_markdown('几何预测 · 绿点为可见角点，红叉为可能被机械臂或腕相机挡住的角点。')
        projection_mode=g.add_dropdown('投影布局',('三路同看','固定前视','左腕','右腕'))
        screen=g.add_image(np.zeros((300,360,3),np.uint8),format='jpeg')
        g.add_markdown('上方为固定前视，下方依次为左腕和右腕。选择相机可放大。')
    with g.add_folder('板位与显示',expand_by_default=False):
        shift_in=g.add_vector3('板中心偏移 XYZ (mm)',(0,0,0),step=5,min=(-150,-150,-40),max=(150,150,150))
        g.add_markdown('默认板中心在左基座 (370, −300, 12) mm，板面平行台面。偏移只移动预览板，已固化的双臂朝向保持不变。')
        showaxis=g.add_checkbox('显示相机光轴',True); numbers=g.add_checkbox('显示全部点号',False)
        transfers=g.add_checkbox('显示接近和返程轨迹',False)
        interp=g.add_dropdown('模拟关节插值',('同步到达','各轴等速'))
        g.add_markdown('每段对应一次双臂联合运动命令。仅在双臂均已停稳的目标姿态拍摄。')
    with g.add_folder('当前双臂目标与外参',expand_by_default=False):
        detail=g.add_markdown('')
        g.add_markdown('硬编码 JSON 保存各臂自己的 base ← link6、关节角以及公共坐标下的腕相机位姿。前视和腕相机的四组参考外参见 ACE10-reference-extrinsics.json。')
    with g.add_folder('障碍盒检查',expand_by_default=False):
        active=g.add_checkbox('启用虚拟障碍盒',False)
        ctr=g.add_vector3('盒中心 XYZ (m)',(.22,-.16,.16),step=.005)
        size=g.add_vector3('尺寸 XYZ (m)',(.08,.08,.14),min=(.005,.005,.005),max=(2,2,2),step=.005)
        clearance=g.add_markdown('')
    g.add_markdown('本地仿真。内参按三台 DC1 序列号匹配，外参来自 ACE10 配置。不能据此确认实机避障、曝光、角点检测或同步。')
    box=s.add_box('/obstacle',dimensions=size.value,position=ctr.value,color=(212,60,80),wireframe=True,visible=False)
    last=None
    def draw(_=None):
        nonlocal last
        i=target.value-1;t=along.value/100.;law=int(interp.value=='各轴等速')
        shift=np.array(shift_in.value)/1000;qs={};texts=[]
        for a in p.ARMS:
            src,end=paths[a][i,law,[0,-1]];delta=end-src
            qs[a]=p.interpolate(src,end,t,law)
            F=p.flange(a,end);r=p.wxyz(np.linalg.solve(p.BASE[a],F))
            fmt=lambda x,d: ' / '.join(f'{v:.{d}f}' for v in x)
            texts.append(f"**{'左臂' if a=='left' else '右臂'}**　J1–J6 (°)　{fmt(np.rad2deg(end),1)}\n\n本臂 base ← link6 四元数 (wxyz)　{fmt(r,4)}")
        obs=bg.observe(p,qs,shift)
        with server.atomic():
            board.position=shift
            for a in p.ARMS:
                for k,fr in p.bodies(a,qs[a]).items():
                    robots[a][k].position=fr[0,:3,3];robots[a][k].wxyz=p.wxyz(fr[0])
                num_anchor[a].visible=numbers.value
                if last!=(law,tracked.value,transfers.value):
                    xyz=p.shown_points(tracked.value,a,sampled[a]);dots[a].points=xyz
                    for label,pt in zip(nums[a],xyz):label.position=pt
                    path=paths[a][:,law] if transfers.value else paths[a][1:count,law]
                    xyz=p.shown_points(tracked.value,a,p.flange(a,path))
                    lines[a].points=np.stack((xyz[:,:-1],xyz[:,1:]),axis=2).reshape(-1,2,3)
            last=(law,tracked.value,transfers.value)
            out=[];tiles={}
            for role,v in obs.items():
                C=v['T'];frames[role].position=C[:3,3];frames[role].wxyz=p.wxyz(C);frusta[role].points=camera_outline(role,C)
                den=C[:3,2]@normal
                z=(B+shift-C[:3,3])@normal/den if abs(den)>.001 else -1
                tip=C[:3,3]+C[:3,2]*(z if .01<z<1.5 else .24)
                rays[role].points=np.array([[C[:3,3],tip]]);rays[role].visible=showaxis.value
                tiles[role]=image(role,outer,black,v,shift)
                out.append(f"{NAMES[role]}　**{v['visible'][:24].sum()}/24**　·　板边余量 {v['border_px']:.0f} px　·　偏角 {v['angle_deg']:.1f}°")
            if projection_mode.value=='三路同看':
                panel=np.full((310,364,3),244,np.uint8)
                for role,(x,y),tag in zip(ROLES,[(92,0),(1,155),(183,155)],['FRONT','LEFT WRIST','RIGHT WRIST']):
                    tile=cv2.resize(tiles[role],(180,135),interpolation=cv2.INTER_AREA)
                    panel[y+19:y+154,x:x+180]=tile
                    cv2.putText(panel,tag,(x+3,y+14),cv2.FONT_HERSHEY_SIMPLEX,.42,COLORS[role],1,cv2.LINE_AA)
                screen.image=panel
            else:
                screen.image=tiles[next(r for r in ROLES if NAMES[r]==projection_mode.value)]
            phase='返程 · 非拍摄点' if i==count else (f'拍摄姿态 {i+1:02d} / {count}' if t==1 else '接近途中 · 非拍摄点' if i==0 else '姿态过渡 · 非拍摄点')
            summary.content='**'+phase+'**\n\n'+'\n\n'.join(out)
            detail.content='\n\n'.join(texts)
    def check(_=None):
        box.visible=active.value;box.position=ctr.value;box.dimensions=size.value
        if not active.value:clearance.content='输入现场物体尺寸，可检查两臂从起点到 40 个姿态及返程的离散路径。';return
        parts=[]
        for a in p.ARMS:
            gap=p.signed_box_gaps(path_bounds[a],np.array(ctr.value),np.array(size.value))
            j,law,t,k=np.unravel_index(gap.argmin(),gap.shape)
            phase='返程' if j==count else f'至 {j+1:02d}'
            parts.append(f"{'左臂' if a=='left' else '右臂'}　{phase}　{(p.LINKS+['相机'])[k]}　**{gap.min()*1000:.1f} mm**")
        clearance.content='\n\n'.join(parts)+'\n\n负值表示包围盒重叠。'
    for widget in (target,along,tracked,shift_in,showaxis,numbers,transfers,interp,projection_mode):widget.on_update(draw)
    for widget in (active,ctr,size):widget.on_update(check)
    @server.on_client_connect
    def connected(c):
        c.camera.up_direction=(0,0,1);c.camera.position=(-.92,-.05,1.03);c.camera.look_at=(.21,-.29,.20);c.camera.fov=np.deg2rad(43)
    draw();check()
    print('SCENE_READY',flush=True)
    while True:time.sleep(30)
