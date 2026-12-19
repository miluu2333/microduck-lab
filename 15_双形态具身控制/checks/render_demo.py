"""Render the actual paired physics runs with live camera and occupancy feedback."""
from pathlib import Path
import sys
from functools import lru_cache
import math
import json
from tour_replay import run, OUT, Brain, arena
from duck_env import speech_path, HERE
speech_path()
import av
import numpy as np
import cv2
from PIL import Image, ImageFont, ImageDraw

palette = np.array([[33,50,54],[215,233,219],[255,146,84],[142,116,99]],np.uint8)
yellow=(255,205,67)
white=(249,252,248)
grey=(170,194,185)
stages={"lap":"巡线一圈", "pivot":"收速回正", "approach":"识别与靠近",
        "inspect":"云台确认","return":"规划返航","settle":"停稳确认"}
names=["步行","轮滑"]


@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyh"+("bd" if bold else "")+".ttc",size)


def record(form):
    items=[]
    def capture(p):
        s=p.robot.state()
        position=s["x"],s["y"]
        phase=p.tour.phase if p.tour else "end"
        label=stages.get(phase,"任务完成" if p.reason.startswith("综合任务完成") else "任务中止")
        grid=p.map_data()
        indices=np.frombuffer("".join(grid["grid"]).encode("ascii"),np.uint8).reshape(120,120)-48
        map_rgb=palette[indices[::-1]].copy()
        def point(xy):
            return (round((xy[0]+3)*20),round((3-xy[1])*20))
        if len(p.trace)>1:
            cv2.polylines(map_rgb,[np.array([point(a) for a in p.trace],np.int32)],False,(233,153,37),1)
        if phase=="return" and grid["path"]:
            cv2.polylines(map_rgb,[np.array([point(a) for a in grid["path"]],np.int32)],False,(24,162,111),2)
        cv2.circle(map_rgb, point(position), 3,(254,192,35),-1)
        cv2.circle(map_rgb, point(position), 3,(28,33,29),1)
        eye=p.rgb.copy()
        if p.overlay.get("marker"):
            u,v=p.overlay["marker"]
            cv2.circle(eye,(round(u),round(v)),9,(255,216,0),2)
        image=arena.jpg(p.robot.render(720,450),93)
        items.append((s["t"],label,phase,position, s["yaw"],image,arena.jpg(eye,92),map_rgb,
                      p.distance,p.laps,grid["coverage"],p.mode))
    result=run("physics",form,Brain(),observer=capture)
    return result,items


def draw_frame(items,second):
    im=Image.new("RGB",(1536,864),(19,32,33));d=ImageDraw.Draw(im)
    def label(x,y,text,size=22,col=white,strong=False,anchor="lm"):
        d.text((x,y),text,font=font(size,strong),fill=col,anchor=anchor)
    d.rounded_rectangle((32,22,75,65),radius=12,fill=yellow)
    d.ellipse((39,30,65,56),fill=(25,40,37));d.ellipse((50,35,60,45),fill=white)
    d.polygon([(62,42),(71,45),(61,49)], fill=(25,40,37))
    label(90,43,"MicroDuck",32,white,True)
    label(289,44,"双形态自主巡检",27,white,True)
    label(1504,44,"MuJoCo    /    6.0 V    /    仿真传感器    /    4 倍速",21,grey,False,"rm")
    d.line((32,86,1504,86),fill=(62,80,80),width=2)
    for i,packet in enumerate(items):
        t,title,phase,pos,yaw,body,eye,color,dist,laps,cov,mode=packet
        x=32+i*752
        label(x,123,names[i],28,white,True)
        label(x+86,123,title,25,yellow,True)
        label(x+718,123,"%05.1f s"%t,22,white,False,"rm")
        def decode(b):
            return Image.fromarray(cv2.cvtColor(cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB))
        im.paste(decode(body),(x,157))
        im.paste(decode(eye).resize((200,150),Image.Resampling.BILINEAR),(x,629))
        im.paste(Image.fromarray(color).resize((150,150),Image.Resampling.NEAREST),(x+214,629))
        label(x+380,646,"前方深度",19,grey)
        label(x+712,646,("%.2f m"%dist) if dist else "—",22,white,True,"rm")
        label(x+380,685,"航向",19,grey)
        label(x+712,685,"%+.0f°"%math.degrees(yaw),22,white,True,"rm")
        label(x+380,723,"完成圈数",19,grey)
        label(x+712,723,str(laps),22,white,True,"rm")
        label(x+380,763,"距起点",19,grey)
        label(x+712,763,"%.1f cm"%(100*math.hypot(*pos)),22,yellow if phase=="end" else white,True,"rm")
        label(x+100,804,"头部 RGB",17,grey,False,"mm")
        label(x+289,804,"ToF 地图",17,grey,False,"mm")
        d.rounded_rectangle((x,834,x+720,839),radius=2,fill=(63,88,83))
        d.rounded_rectangle((x,834,x+max(1,round(720*second)),839),radius=2,fill=yellow)
    return np.array(im)


def main():
    records=[record(f) for f in ("walk","roll")]
    good=all(r["success"] for r,_ in records)
    n=max(len(a) for _,a in records)
    path=HERE/("双形态巡检.mp4" if good else "checks/tour/诊断记录.mp4")
    with av.open(str(path),"w") as out:
        video=out.add_stream("libx264",rate=20)
        video.width,video.height,video.pix_fmt=1536,864,"yuv420p"
        video.options={"crf":"18","preset":"veryfast","threads":"4"}
        for i in range(n+35):
            imgs=[a[min(i,len(a)-1)] for _,a in records]
            rgb=draw_frame(imgs,min(1,(i+1)/n))
            frame=av.VideoFrame.from_ndarray(rgb,format="rgb24")
            for packet in video.encode(frame):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
    with av.open(str(path)) as stream:
        count=0
        for frame in stream.decode(video=0):
            if count in (0,n//2,n+30):
                frame.to_image().save(OUT/f"video-{count}.png")
            count+=1
        assert count==n+35
    print("VIDEO",str(path),count,count/20,flush=True)
    if not good:raise SystemExit(1)


if __name__=="__main__":
    main()

