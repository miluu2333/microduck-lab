import sys,time,math,struct,json
from maix import ext_dev,camera,image,sys as msys
from maix.ext_dev import qmi8658,imu
assert msys.device_id()=="maixcam_pro"
sensor=qmi8658.QMI8658(acc_odr=imu.AccOdr.ACC_ODR_250,gyro_odr=imu.GyroOdr.GYRO_ODR_250,gyro_scale=imu.GyroScale.GYRO_SCALE_250DPS,block=True)
time.sleep(.35)
print("IMU",sensor.read())
cam=camera.Camera(320,240,image.Format.FMT_RGB888)
try:
    for _ in range(10): cam.read()
    dev=ext_dev.tof100.Tof100(4,ext_dev.tof100.Resolution.RES_100x100,ext_dev.cmap.Cmap.JET,40,1000)
    time.sleep(.45)
    t0=time.monotonic()
    n=0
    with open('frames.bin','wb') as f:
        for attempt in range(int(sys.argv[1])+12):
            start=time.monotonic()
            m=dev.matrix()
            end=time.monotonic()
            if len(m)!=100 or any(len(row)!=100 for row in m):
                print('missing',attempt)
                time.sleep(.08)
                continue
            a=sensor.read()
            stamp=time.monotonic()
            assert len(a)>=6 and all(math.isfinite(x) for x in a[:6])
            frame=cam.read()
            tr=time.monotonic()
            jpg=bytes(frame.to_jpeg(75).to_bytes())
            frame=None
            flat=[int(v) for r in m for v in r]
            valid=[v for v in flat if 200<=v<=2500]
            f.write(struct.pack('<4d6fI',start-t0,end-t0,stamp-t0,tr-t0,*a[:6],len(jpg)))
            f.write(struct.pack('<10000H',*flat))
            f.write(jpg)
            if n%10==0: print(n,round(end-t0,3),len(valid),flat[5050],min(flat),max(flat),len(jpg),a)
            n+=1
            if n==int(sys.argv[1]):break
            time.sleep(max(0,.175-(time.monotonic()-start)))
    print('complete',n,time.monotonic()-t0)
finally:
    cam.close()
