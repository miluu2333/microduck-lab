"""Stopped two-frame RGB check after independently confirming a station."""
import json

import numpy as np

from scan_strategy import scan_live
from search import red_center
from station_check import MODE


def frame_result(img):
    h,w=img.shape[:2]
    green=img[:,:,1]
    if h<4 or w<4 or np.mean((12<=green)&(green<=245))<.1:
        return 'unusable'
    return 'red' if red_center(img.tobytes(),w,h) is not None else 'no_red'


def verdict(samples):
    if samples==['red','red']:return 'target_found'
    if samples==['no_red','no_red']:return 'target_not_seen_here'
    return 'target_unknown'


def inspect(folder,cam,body,heading):
    folder.mkdir()
    start=body.sample()
    samples=[]
    def observe(row,img):
        samples.append(dict(view=row['view'],tick=len(body.log),
                            result=frame_result(img) if row['reason']=='ready' else 'unusable'))
    scan_live(folder,cam,body,MODE,start['x'],start['y'],heading,
              [('target1',20,20,0,10),('target2',20,20,0,10)],on_view=observe,world_yaw=True)
    result=verdict([e['result'] for e in samples])
    (folder/'target.json').write_text(json.dumps(dict(result=result,samples=samples),indent=2))
    return result
