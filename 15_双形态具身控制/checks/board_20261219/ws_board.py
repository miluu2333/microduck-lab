import json,time,sys,math,websocket
from protocol import encode_device_frame,decode_server_frame,STAND_POSE
from maix import camera,image
from maix.ext_dev import qmi8658,imu
token=sys.stdin.readline().strip()
ws=websocket.create_connection(sys.argv[1],timeout=5)
ws.send(json.dumps(dict(type='hello',token=token,client="maixcam-pro-dry")))
ready=json.loads(ws.recv())
assert ready['type']=='ready' and ready['action_dim']==14
ws.send('{"type":"ping","t":1234}')
assert json.loads(ws.recv())==dict(type="pong",t=1234)
print(json.dumps(dict(ready=ready,pong=True)),flush=True)
sensor=qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250,gyro_odr=imu.GyroOdr.GYRO_ODR_250,gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS,block=True)
cam=camera.Camera(320,240,image.Format.FMT_RGB888)
try:
    for n in range(10):cam.read()
    for n in range(1,41):
        t=time.monotonic()
        jpeg=bytes(cam.read().to_jpeg(75).to_bytes())
        imuval=sensor.read()
        assert jpeg[:2]==b'\xff\xd8' and len(imuval)>=6
        gyro=[math.radians(v) for v in imuval[3:6]]
        raw=encode_device_frame(n,int(t*1000),STAND_POSE,[0.]*14,gyro,[1.,0.,0.,0.],jpeg)
        t1=time.monotonic()
        ws.send_binary(raw)
        result=decode_server_frame(ws.recv())
        elapsed=time.monotonic()-t1
        assert (n,8,14,20,False)==tuple(result[k] for k in ('seq','n_chunk','n_j','dt_ms','estop'))
        assert all(math.isfinite(v) for row in result['chunk'] for v in row)
        delta=max(abs(x-y) for x,y in zip(result['chunk'][0],STAND_POSE))
        print(json.dumps(dict(seq=n,jpeg=len(jpeg),ms=elapsed*1000,age_ms=(time.monotonic()-t)*1000,delta=delta,gyro=gyro)),flush=True)
        time.sleep(max(.0,.12-(time.monotonic()-t)))
    ws.send('{"type":"estop"}')
    assert decode_server_frame(ws.recv())['estop']
    print('{"stop_ack":true}',flush=True)
finally:
    cam.close()
    ws.close()
