"""One observation per run. Start receiver first. Dedicated camera use only; no actuators."""
import argparse,json,socket,uuid,time
from rescue import red_center,fixture,observe

def run():
 p=argparse.ArgumentParser();p.add_argument('role',choices=['receiver','sender']);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=18766);p.add_argument('--camera',action='store_true');a=p.parse_args()
 with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
    s.settimeout(15 if a.role=='receiver' else 2)
    if a.role=='receiver':
        s.bind((a.host,a.port));raw,peer=s.recvfrom(2048);msg=json.loads(raw);assert msg['kind']=='rgb_report' and isinstance(msg['id'],str);print(msg);s.sendto(json.dumps({'ack':msg['id']}).encode(),peer);return
    if a.camera:
        from maix import camera,image
        c=camera.Camera(160,120,image.Format.FMT_RGB888)
        try:
            time.sleep(.4);frame=c.read();rgb=bytes(frame.to_bytes());frame=None;obs=red_center(rgb,160,120)
        finally:c.close()
    else:obs=observe('rgb',fixture('rgb'))['target_xy_normalized']
    token=uuid.uuid4().hex;msg=dict(id=token,kind='rgb_report',source='camera' if a.camera else 'fixture',xy=obs);s.connect((a.host,a.port));s.send(json.dumps(msg).encode());assert json.loads(s.recv(2048))['ack']==token;print('ACK',token)
if __name__=='__main__':run()
