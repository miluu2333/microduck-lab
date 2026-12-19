"""Read-only PC ToF mapping, no robot output or motor interface.

See mapping_lab/README.md for examples. The only optional network operation is
receiving the existing duckvis frame protocol from one explicit local IPv4.
"""
from __future__ import annotations
import argparse
import csv
import ipaddress
import json
import math
from pathlib import Path

import duck_env
import cv2
import numpy as np
from duckvis.pipeline import Pipeline, PipelineConfig
from duckvis.map3d import VoxelMap
from duckvis.sources import LiveSource, ReplaySource
from duckvis.types import Pose
from mapping import Mapper, FORMS, bfs_path, _bfs, _inflate

LAB = Path(__file__).resolve().parent / "mapping_lab"
BOUNDS = (-5., -5., 5., 5.)


def local_address(raw):
    try:
        addr = ipaddress.IPv4Address(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要明确的局域网 IPv4 地址") from exc
    if not any(addr in ipaddress.IPv4Network(n) for n in
               ("192.0.2.10/8","192.0.2.10/12","192.0.2.10/16","127.0.0.1/32")):
        raise argparse.ArgumentTypeError("仅允许回环或局域网 IPv4 地址")
    return str(addr)


class ReadOnce(LiveSource):
    def reconnect(self, *args, **kwargs):
        # An independent new session needs a fresh origin and a new map.
        return False


def source(args):
    if args.recording:
        src = ReplaySource(str(args.recording))
        src.gt = None  # Recorder may even write identity placeholders. Never read poses.
        return src
    return ReadOnce(args.host, args.port, depth_fov=tuple(args.depth_fov),
                    latest_only=False, timeout=5.)


def level_image(frame, pose):
    """Remove camera roll without filling holes, preserve optical Z."""
    forward = pose.R[:,2]
    if not np.isfinite(pose.to_matrix()).all() or math.hypot(*forward[:2]) < .25:
        raise ValueError("位姿无效或相机接近竖直")
    yaw = math.atan2(forward[1],forward[0])
    pitch = math.atan2(forward[2],math.hypot(*forward[:2]))
    right = (math.sin(yaw), -math.cos(yaw), 0.)
    level = np.column_stack([right,np.cross(forward,right),forward])
    k = frame.intr_depth.matrix()
    h = k @ level.T @ pose.R @ np.linalg.inv(k)
    return cv2.warpPerspective(frame.depth_mm,h,(100,100),flags=cv2.INTER_NEAREST),yaw,pitch


def suggestion(mapper, goal, xyz, valid):
    """Compute a geometric suggestion only. Never call a motion controller."""
    m = mapper
    state = m.snapshot()
    state.update(goal=None,requested_goal=goal,path=[],pose=None if not xyz else xyz[-1])
    if not valid:
        state["reason"] = "定位不连续或观测不足，未提供路径"
        return state
    start = m.cell(*xyz[-1][:2])
    free = m._grid == 1
    if not m._inside(start) or not free[start]:
        state["reason"] = "当前位置周围净空或观测不足"
        return state
    if goal is None:
        dist = _bfs(free,start)
        # The current camera cell sits on the unobserved rear boundary.
        # Selecting it as a destination would give a one-cell "route".
        m._visited |= dist*m.res < .35
        dest = m._choose(dist,None)
        state["frontiers"] = [list(p) for p in m._frontiers]
        if dest is None:
            state["reason"] = "没有可达前沿"
            return state
    else:
        dest = m.cell(*goal)
    path = bfs_path(free,start,dest)
    if not path:
        state["reason"] = "目标未知、受保护、界外或不可达"
        return state
    state["path"] = [[round(v,4) for v in m.world(*rc)] for rc in path]
    state["goal"] = state["path"][-1]
    # An observation in a narrow field of view typically leaves the area
    # behind and beside the camera unknown. Explicitly flag that the centre
    # line is all the scan can certify. This is never a steering trajectory.
    unverified = _inflate(m.odds==0,FORMS[m._form][0]/m.res+math.sqrt(2))
    state["unknown_footprint_cells"]=sum(bool(unverified[rc]) for rc in path)
    state["reason"] = ("静态 BFS 中心线，机身侧方仍有未知区域" if state["unknown_footprint_cells"]
                       else "已知自由区 BFS 静态建议")
    return state


def preview(state, trajectory, output):
    colors = np.array([[46,38,32],[230,237,235],[84,89,225],[103,120,133]],np.uint8)
    grid = np.array([[int(code) for code in row] for row in state['grid']])
    ox,oy=state['origin']
    scale=4
    image=cv2.resize(colors[grid[::-1]],None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    mul=scale/state['resolution']
    def points(coords):
        return np.array([[round((x-ox)*mul),round(image.shape[0]-(y-oy)*mul)] for x,y,*_ in coords],np.int32)
    for line,color in ((trajectory,(214,119,46)),(state["path"],(32,178,54))):
        if line:
            xy=points(line)
            cv2.polylines(image,[xy],False,color,3,cv2.LINE_AA)
            cv2.circle(image,tuple(xy[-1]),6,color,-1,cv2.LINE_AA)
    if trajectory:
        cv2.circle(image,tuple(points(trajectory)[-1]),5,(206,43,153),-1,cv2.LINE_AA)
    output.write_bytes(cv2.imencode('.png',image)[1].tobytes())


def run(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    frames,track=[],[]
    src=None
    mapper=Mapper(bounds=BOUNDS)
    cloud=VoxelMap(voxel=.03)
    info=dict(input="npz" if args.recording else "stream",form=args.form,
              pose_source="IMU + point-to-plane ICP",uses_ground_truth=False,
              mode="read_only",icp_lost=0,accepted=0,matched_pairs=0,
              requested_frames=args.frames,error=None,started=False,
              sparse_frames=0,weak_forward_geometry=0,warning=[])
    try:
        src=source(args)
        intr=src.intr_depth
        if (intr.w,intr.h)!=(100,100) or not np.isfinite(intr.matrix()).all() or min(intr.fx,intr.fy)<=0:
            raise ValueError("需要 100×100 深度图和有效内参")
        info["intrinsics"]=[float(v) for v in (intr.fx,intr.fy,intr.cx,intr.cy)]
        mapper=Mapper(bounds=BOUNDS,camera_height=args.height,intrinsics=info["intrinsics"])
        mapper._form=args.form
        cfg=PipelineConfig(bounds=BOUNDS,max_depth=2.5,min_map_range=.20,
                           map2d_max_range=2.5,stabilize=False,rotation_source="imu",
                           camera_height=args.height,init_height=args.height,use_body_vel=False,
                           init_pose=Pose.look_at((0.,0.,args.height),0.,0.))
        pipe=Pipeline(cfg,src.intr_rgb,src.intr_depth)
        prev=None
        for f in src.iter_frames(args.frames):
            if f.discontinuity or not math.isfinite(f.ts) or (prev is not None and not 0 < f.ts-prev <= .5):
                raise ValueError("帧时间不连续")
            if (not np.isfinite([*f.gyro,*f.accel]).all() or np.linalg.norm(f.accel)<.1
                    or f.depth_mm.shape!=(100,100) or f.depth_mm.dtype!=np.uint16):
                raise ValueError("缺少有效 IMU 或毫米深度")
            f.gt_pose = f.body_vel = None
            d=f.depth_mm
            f.depth_mm=np.where((d>=200)&(d<=2500),d,0).astype(np.uint16)
            if np.count_nonzero(f.depth_mm)<100:
                raise ValueError("量程内深度不足")
            result=pipe.step(f)
            normals=pipe.prev_cloud[1]
            info["sparse_frames"]+=int(len(normals)<cfg.sparse_cloud_points)
            info["weak_forward_geometry"]+=int(np.count_nonzero(abs(normals[:,2])>.4)<50)
            if prev is not None and not result.icp.ok:
                info["icp_lost"]+=1
                raise ValueError("ICP 失跟，停止累积，需从新原点重新采集")
            pose=result.pose
            depth,yaw,pitch=level_image(f,pose)
            x,y,z=map(float,pose.t)
            if not .05<z<1.5 or not mapper._inside(mapper.cell(x,y)):
                raise ValueError("位姿高度异常或已超出地图")
            mapper.camera_height=z
            if not mapper.update(depth,x,y,yaw,tilt=pitch):
                raise ValueError("没有可用于栅格的有效观测")
            # Pipeline's internal map already includes rejected frames.
            # Use a separate point cloud containing accepted frames only.
            pts,bgr=pipe._world_points_colored(f,pose)
            cloud.add(pts,bgr[:,::-1])
            status="anchor" if prev is None else "tracked"
            frames.append([f.seq,f.ts,x,y,z,yaw,pitch,status,
                           result.icp.inliers if prev is not None else "",
                           result.icp.rmse if prev is not None else ""])
            track.append([x,y,yaw])
            info["matched_pairs"]+=int(prev is not None)
            info["accepted"]+=1
            info["started"]=True
            prev=f.ts
        if not info["matched_pairs"]:
            raise ValueError("至少需要两个连续帧，单帧不能验证相对位姿")
    except Exception as exc:
        info["error"]=type(exc).__name__+" "+str(exc)
    finally:
        if src is not None and hasattr(src,"close"):
            src.close()
    valid=info["error"] is None
    if info["weak_forward_geometry"] or info["sparse_frames"]:
        info["warning"].append("点云稀疏或缺少前向法线，纵向里程可能严重低估。内点残差小不代表定位可靠。")
    state=suggestion(mapper,args.goal,track,valid)
    if state.get("unknown_footprint_cells",0):
        info["warning"].append("部分路径旁边缺少观测，机身扫掠范围未验证。")
    info["vertices"]=cloud.export_ply(str(out/"surface.ply"))
    info["path_cells"]=len(state["path"])
    info["path_length_m"]=round(max(0,len(state["path"])-1)*mapper.res,4)
    info["status"]=state["reason"]
    info["quality"]="relative_estimate" if valid else "incomplete"
    with (out/"trajectory.csv").open("w",encoding="utf-8",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["seq","time_s","x_m","y_m","z_m","yaw_rad","pitch_rad","state","inliers","rmse_m"])
        writer.writerows(frames)
    preview(state,track,out/"overview.png")
    (out/"map.json").write_text(json.dumps({"quality":info,"map":state},ensure_ascii=False,
                                             allow_nan=False,indent=2)+"\n",encoding="utf-8")
    from mapping_lab.viewer.build import capture
    surface=out/"surface.ply"
    ply=surface.read_bytes() if 0<info["vertices"]<=3000000 and surface.is_file() else None
    offline=capture({"quality":info,"map":state},ply,track)
    (out/"review.html").write_text(offline,encoding="utf8",newline="\n")
    print(json.dumps(info,ensure_ascii=False,allow_nan=False))
    return 0 if valid else 2


def main(argv=None):
    parser=argparse.ArgumentParser(description="从本地记录或指定板端读取 ToF 帧，仅保存地图和路径建议")
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--recording",type=Path,help="duckvis 录制的本地 NPZ")
    inputs.add_argument("--host",type=local_address,help="显式指定的本地板端 IPv4")
    parser.add_argument("--port",type=int,default=8770)
    parser.add_argument("--frames",type=int,default=200)
    parser.add_argument("--goal",type=float,nargs=2,metavar=("X","Y"),help="米，省略则搜索前沿")
    parser.add_argument("--form",choices=tuple(FORMS),default="walk")
    parser.add_argument("--height",type=float,default=.32)
    parser.add_argument("--depth-fov",type=float,nargs=2,default=(62.,48.3),metavar=("H","V"))
    parser.add_argument("--out",type=Path,default=LAB/"read_only")
    args=parser.parse_args(argv)
    if (not 1<=args.frames<=4000 or not 1<=args.port<=65535 or not .05<args.height<1.5
            or not all(0<f<180 for f in args.depth_fov) or
            (args.goal and not all(map(math.isfinite,args.goal)))):
        parser.error("检查帧数、端口、视场、目标与相机高度")
    return run(args)


if __name__=="__main__":
    raise SystemExit(main())

