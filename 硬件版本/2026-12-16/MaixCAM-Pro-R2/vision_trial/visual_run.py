"""Physical experiment driver. Only this harness can see true robot pose."""
from common import *
from odometry import Vision
from pixels import FrameError
from precision_lap import PrecisionLap as Audit

def camera(b):
    # Match Pilot._sense: 320 x 240 arena.camera RGB at a 10 Hz cadence.
    # A physical pose is used by the simulator to generate pixels only.
    s=b.state()
    return arena.camera(*[s[k] for k in ('x','y','yaw','pan','tilt')])

class VisionLap(Audit):
    def __init__(self,b,*,profile='standard',image_period=20,vision_options=None,save_angles=False):
        super().__init__(b,record_actions=save_angles)
        self.control=MeasuredPolicy(b.form,b.zero,profile)
        self.vision=Vision(b.zero[5:9],b.m.site('imu').pos,**(vision_options or {}))
        self.image_period=image_period
        assert image_period>=4 and image_period%4==0
        self.line_pass=self.stop_pass=False
        self.stop_peak_mm=self.last4_speed_mm_s=self.stop_mm=None
        self.inputs=[]
        self.frames=[]
        self.processed=0
        self.rgb=None
        self._stats=[]

    def _command(self,k):
        d=self.bot.d
        gyro=d.sensor('imu_ang_vel').data.copy() if k%4==0 else None
        if k%self.image_period==0:
            self.rgb=camera(self.bot)
            if self.processed%90==0:self.frames.append((k,self.rgb.copy()))
            self.processed+=1
            # Joint positions of the four driven head axes stand in for encoders.
            head=d.qpos[self.bot.q[5:9]].copy()
            f=self.vision.read(d.time,fresh_gyro=gyro,head=head,rgb=self.rgb)
        else:
            f=self.vision.read(d.time,fresh_gyro=gyro)
        target=self.control.act(f)
        self.inputs.append(f)
        return target

    def step(self):
        b=self.bot
        if self.done:return b.state()
        prev=b.state()
        for _ in range(4):
            try:target=self._command(len(self.inputs))
            except FrameError as exc:
                self.reason=str(exc)
                self.done=True
                return b.state()
            if not np.isfinite(target).all() or np.any(target<self.lo) or np.any(target>self.hi):
                raise FloatingPointError('Invalid reference')
            b.bam.q_target[:]=target
            if self.actions is not None:self.actions.append(target)
            b.bam.update()
            mj.mj_step(b.m,b.d)
            self.vision.inertial_step(b.d.sensor('imu_ang_vel').data,b.d.sensor('imu_accel').data)
            if not np.isfinite(b.d.qpos).all() or np.any(b.d.warning.number):
                raise FloatingPointError('Invalid dynamics')
            self._record()
        mj.mj_forward(b.m,b.d)
        s=b.state()
        u,_=projection(s['x'],s['y'])
        self.progress_m+=(u-self._arc+L/2)%L-L/2
        self._arc=u
        self.winding+=wrap(s['yaw']-prev['yaw'])
        if b.d.qpos[2]<.075 or b.d.xmat[b.base,8]<.5 or s['contact']:
            self.done=True
            self.reason='fall_or_contact'
            return s
        if not self.complete and (self.winding>math.tau-.48 and prev['x']<0<=s['x'] and
                abs(s['y'])<.25 and self.progress_m>=L-1e-10):
            self.complete=True
            self.lap_samples=len(self.trace)
            self.lap_seconds=self.seconds
            self.lap_peak_mm,self.lap_rms_mm=self.max_mm,self.rms_mm
        braking=self.control.brake_time
        if braking is not None:
            self.reason='stopping'
            if self.seconds-braking>=4.50-1e-8:
                self.done=True
                self.line_pass=self.complete and self.max_mm<=5.
                self.stop_mm=self.trace[-1][-1]
                if self.complete:self.stop_peak_mm=max(row[-1] for row in self.trace[self.lap_samples-1:])
                self.last4_speed_mm_s=max(1000*math.hypot(r[8],r[9]) for r in self.trace[-801:])
                self.stop_pass=self.complete and self.stop_peak_mm<=5. and self.last4_speed_mm_s<5.
                self.success=self.line_pass and self.stop_pass
                self.reason=('verified' if self.success else 'no_crossing' if not self.complete else
                             'tracking_limit' if not self.line_pass else 'parking_limit')
        elif self.seconds>=650.:
            self.done=True
            self.reason='timeout'
        return s

def simulate(form,tag,*,profile='standard',period=20,vision_options=None,limit=660.,factory=VisionLap):
    started=time.perf_counter()
    b=plant.make_plant('ft',form)
    c=factory(b,profile=profile,image_period=period,vision_options=vision_options,save_angles=True)
    key=tag+'_'+form
    with (HERE/(key+'.log')).open('w',encoding='utf8') as out:
        for i in range(int(limit/.02)):
            c.step()
            if i%500==49 or c.done:
                print('%.3fs x%.3f y%.3f s%.3f peak%.4f rms%.4f loc_err%.3f t_wall%.1f %s'%(c.seconds,c.trace[-1][1],c.trace[-1][2],c.progress_m,c.max_mm,c.rms_mm,
                    np.linalg.norm(c.vision.point-np.asarray(c.trace[max(0,len(c.trace)-2)][1:3]))*1e3,time.perf_counter()-started,c.reason),file=out,flush=True)
            if c.done:break
    tr=np.array(c.trace)
    est=np.array(c.inputs)
    vis=np.array(c.vision.measurements)
    e=arena.track_error(*tr[:,1:3].T)*1000
    assert np.allclose(np.diff(tr[:,0]),.005,atol=1e-10,rtol=0)
    assert np.array_equal(e,tr[:,4]) and np.max(abs(e))==c.max_mm
    assert len(est)==len(tr)-1
    if c.complete:
        n=c.lap_samples
        assert tr[n-5,1]<0<=tr[n-1,1] and abs(tr[n-1,2])<.25 and np.unwrap(tr[:n,7])[-1]>math.tau-.48
        arc=np.unwrap([projection(x,y)[0] for x,y in tr[:n,1:3]],period=L)
        assert arc[-1]-arc[0]>=L-1e-10
    keys=('complete','lap_samples','lap_seconds','lap_peak_mm','lap_rms_mm','max_mm','rms_mm','exceed_samples',
            'seconds','line_pass','stop_peak_mm','stop_mm','last4_speed_mm_s','stop_pass','success','reason')
    metrics={k:getattr(c,k) for k in keys}
    metrics.update(form=form,tag=tag,profile=profile,period=period,options=vision_options,
        lap_length_m=L,progress_m=c.progress_m,percent=100*c.progress_m/L,winding=c.winding,
        processed=c.processed,located=c.vision.nimage,dropped=c.vision.dropped,
        first_exceed_s=float(tr[np.argmax(abs(e)>5),0]) if c.exceed_samples else None,
        peak_time_s=float(tr[np.argmax(abs(e)),0]),peak_roll_deg=float(np.max(abs(tr[:,5]))*180/math.pi),
        peak_pitch_deg=float(np.max(abs(tr[:,6]))*180/math.pi),samples=len(tr),wall_s=time.perf_counter()-started,
        elapsed_events=c.control.events,columns=c.columns)
    if len(est):
        def percentiles(a):return np.percentile(np.abs(a),[50,95,99,100]).tolist()
        metrics.update(quantiles=[50,95,99,100],
            xy_error_mm=percentiles(np.linalg.norm(est[:,1:3]-tr[:-1,1:3],axis=1)*1000),
            track_est_error_mm=percentiles(arena.track_error(*est[:,1:3].T)*1e3-e[:-1]),
            yaw_est_error_deg=percentiles(np.degrees(np.unwrap(est[:,3]-tr[:-1,7]))),
            speed_error_mm_s=percentiles((est[:,4:6]-tr[:-1,8:10])*1e3))
    (HERE/(key+'.json')).write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(json.dumps(metrics),flush=True)
    np.savez_compressed(HERE/(key+'.npz'),trace=tr,input_frame=est,vision=vis,columns=c.columns,
        input_columns=Frame._fields,vision_columns=['t','x','y','yaw','lane','seam','fit_rms','prior_x','prior_y','prior_yaw','pan','tilt'],
        target_rad=c.actions,joint_names=b.names,frame_step=[i for i,img in c.frames],rgb=[img for i,img in c.frames])
    b.close()
    return metrics

if __name__=='__main__':
    simulate(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'image')

