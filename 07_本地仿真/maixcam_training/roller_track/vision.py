"""Ideal stabilized camera, flat white road, positive yaw left. Simulation only."""
import math
import numpy as np
from wide_track_vision import detect_wide_road

W,H=160,120
FOCAL=W/(2*math.tan(math.radians(68)/2))
PITCH=math.radians(14)
C,S=math.cos(PITCH),math.sin(PITCH)
u,v=np.meshgrid(np.arange(W)-(W-1)/2,np.arange(H)-(H-1)/2)
vertical=S+C*v/FOCAL
valid=vertical>.01
z=.18/np.maximum(vertical,.01)
forward=z*(C-S*v/FOCAL)
left=-u/FOCAL*z


def road_image(x,y,yaw,curvature):
    # Circle tangent to +x at origin; positive curvature bends left.
    X=x+math.cos(yaw)*forward-math.sin(yaw)*left
    Y=y+math.sin(yaw)*forward+math.cos(yaw)*left
    lateral=offset(X,Y,curvature)
    return np.where(valid & (forward<2.) & (np.abs(lateral)<.20),235,25).astype(np.uint8)


def offset(x,y,curvature):
    if curvature==0:
        return y
    r=1/curvature
    return (abs(r)-np.hypot(x,y-r))*np.sign(r)


def bearing(gray):
    # Convert the detected preview point to a horizontal bearing, not a yaw rate.
    found=detect_wide_road(gray.tobytes(),W,H)
    if found is None:
        return None
    a=math.atan2(-found.error_px,FOCAL*C-(found.row-(H-1)/2)*S)
    return max(-.5,min(.5,a))
