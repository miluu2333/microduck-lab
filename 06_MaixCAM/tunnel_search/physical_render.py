"""Render saved joint positions; does not drive physics or rerun a planner."""
import argparse,json,math
import cv2,mujoco as mj,numpy as np
from physical_body import ROOT
from pathlib import Path

def render(folder):
    m=mj.MjModel.from_xml_path(str(ROOT/'scene_maixcam.xml'));d=mj.MjData(m);poses=np.load(folder/'qpos.npy',allow_pickle=False);samples=[json.loads(s) for s in (folder/'physics.jsonl').read_text().splitlines()];assert len(poses)==len(samples)
    cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.distance=.57;cam.azimuth=125;cam.elevation=-17
    path=folder/'simulation.mp4';v=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),12.5,(640,360));assert v.isOpened()
    try:
        with mj.Renderer(m,height=360,width=640) as renderer:
            for i in range(0,len(poses),4):
                d.qpos[:]=poses[i];mj.mj_forward(m,d);cam.lookat[:]=d.body('trunk_base').xpos;renderer.update_scene(d,camera=cam);im=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR);s=samples[i]
                cv2.rectangle(im,(0,0),(640,31),(30,28,21),-1);cv2.putText(im,f"SIMULATION   {s['t']:5.2f}s   {s['kind']}   feet L/R: {int(s['feet'][0])}/{int(s['feet'][1])}",(12,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(244,248,230),1,cv2.LINE_AA);v.write(im)
                if i==len(poses)//8*4:cv2.imencode('.jpg',im)[1].tofile(str(folder/'preview.jpg'))
    finally:v.release()
    cap=cv2.VideoCapture(str(path));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,_=cap.read();cap.release();assert ok and n==math.ceil(len(poses)/4);print(n,'frames:',path)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);render(p.parse_args().folder)
