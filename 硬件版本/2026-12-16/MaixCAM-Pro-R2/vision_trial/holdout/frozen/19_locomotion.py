"""Offline 50 Hz MuJoCo + ONNX adapter. No device transport or training.

Coordinate convention: +x forward, +y left, +yaw left, +tilt up (radians).
The public velocity command is an intent, never an odometry measurement.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
import math
from pathlib import Path
import threading

import mujoco as mj
import numpy as np
import onnxruntime as ort
from bam.model import load_model
from bam.mujoco import MujocoController

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / '07_本地仿真/maixcam_training'
ROLLER_XML = ROOT / '01_官方仓库/microduck_rl/src/mjlab_microduck/robot/microduck/scene_rollers.xml'
HD = ROOT / '12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/robot/hd1910/1910_m6.json'
POLICIES = {
    'walk': TRAIN / 'unity_track/track0_34_corrected_candidate_sim.onnx',
    'roll': ROOT / '04_预训练策略/roller.onnx',
    'pose': TRAIN / 'guided_239_sim.onnx',
}
DT = 0.02
OBS_NAMES = 'base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,body_command'


# Reflect vectors through the x-z plane. In STAND all five paired leg
# coordinate axes have opposite signs after reflection of the rotation axes.
# Neck and head pitch remain unchanged. Head yaw/roll reverse sign.
_MIRROR = np.r_[9:14,5:9,0:5]
_AXIS = np.array([-1]*5+[1,1,-1,-1]+[-1]*5,dtype=np.float32)


def _reflect_pose(obs):
    mirrored = obs.copy()
    # IMU angular velocity (axial vector), gravity (polar), vy, yaw rate,
    # head yaw and roll. The last six body commands are always zero.
    mirrored[:,[0,2,4,49,50,53,54]] *= -1
    for k in (6,20,34):
        mirrored[:,k:k+14] = obs[:,k+_MIRROR]*_AXIS
    return mirrored


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _clip(x, limit):
    return max(-limit, min(limit, float(x)))


def _scene(form):
    if form == 'walk':
        return mj.MjSpec.from_file(str(TRAIN / 'scene_maixcam.xml'))
    # Create an isolated module instance. The upstream walking builder is never mutated.
    spec = importlib.util.spec_from_file_location('_duck_rear_for_rollers', TRAIN/'assembly_model.py')
    assembly = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(assembly)
    assembly.MICRODUCK_WALK_XML = ROLLER_XML
    return assembly.build_robot_spec()


def _plant(form, vin):
    # Same actuator setup as 07_本地仿真/run_policy.py and roller_track/probe.py.
    motor = load_model(str(HD))
    motor.actuator.kp = 5.0
    motor.actuator.vin = vin
    motor.actuator.max_current = None
    bound = vin * motor.kt.value / motor.R.value
    spec = _scene(form)
    for act in spec.actuators:
        name = getattr(act.target, 'name', act.target)
        joint = spec.joint(name)
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-bound, bound)
        act.ctrllimited = False
        act.gear = [1, 0, 0, 0, 0, 0]
        joint.damping = np.zeros((3, 1))
        joint.frictionloss = 0.
        joint.solref_friction = (-5.0e4, -2.0e2)
        joint.solimp_friction = (0.99, 0.9999, 0.001, 0.5, 2.0)
    m = spec.compile()
    m.opt.timestep = .005
    d = mj.MjData(m)
    names = [m.actuator(i).name for i in range(m.nu)]
    if len(names) != 14 or names != [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]:
        raise ValueError('MJCF actuator bindings differ from the 14-axis contract')
    wheels = [j for j in range(m.njnt) if m.joint(j).name.startswith('passive_')]
    if len(wheels) != (4 if form == 'roll' else 0):
        raise ValueError('wrong contact geometry for requested form')
    if wheels:
        m.dof_frictionloss[m.jnt_dofadr[wheels]] = .003
    else:
        # Locally trained PLA track uses 0.22..0.45; the static MJCF defaults to 1.
        for label in ('floor', 'left_foot_collision', 'right_foot_collision'):
            m.geom(label).friction[0] = .30
    bam = MujocoController(motor, names, m, d, vin_drop_resistance=.1, vin_min=5.4)
    return m, d, bam, names


def _session(path, names):
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    net = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])
    md = net.get_modelmeta().custom_metadata_map
    if ([i.shape for i in net.get_inputs() + net.get_outputs()] != [[1, 61], [1, 14]]
            or md['joint_names'].split(',') != names or md['observation_names'] != OBS_NAMES
            or float(md.get('microduck_control_hz', '50')) != 50
            or float(md['action_scale']) != 1):
        raise ValueError(f'Incompatible policy metadata: {path.name}')
    return net, md


@lru_cache(maxsize=1)
def _arena_geoms():
    """Metric room decorations in mjvScene only, with no contact or added mass."""
    import arena
    shapes = []
    box = mj.mjtGeom.mjGEOM_BOX
    disk = mj.mjtGeom.mjGEOM_CYLINDER

    def add(kind, dim, position, colour, axes=np.eye(3)):
        shapes.append((kind, np.asarray(dim, float), np.asarray(position, float),
                       np.asarray(axes, float).flatten(), np.array((*colour, 1), np.float32)))

    half, r, w = arena.HALF, arena.RADIUS, arena.TRACK_WIDTH/2
    paint = (.96, .925, .79)
    for y in (0., 2*r):
        add(box, (half, w, .00018), (0., y, .0002), paint)
    n = 56
    dy = (r+w) * math.tan(math.pi/(2*n)) + .0002
    for i in range(2*n):
        angle = math.pi*((i+.5)/n - .5)
        ca, sa = math.cos(angle), math.sin(angle)
        x = (half if i < n else -half) + r*ca
        add(box, (w, dy, .00018), (x, r+r*sa, .0002), paint,
            ((ca,-sa,0), (sa,ca,0), (0,0,1)))

    a,b,c,d = arena.BOUNDS
    add(box, ((c-a)/2,(d-b)/2,.001), ((a+c)/2,(b+d)/2,-.0012), (.19,.23,.26))
    outside = ((a-.01,b,a,d), (a,b-.01,c,b), (c,b,c+.01,d), (a,d,c,d+.01))
    for x0,y0,x1,y1 in (*arena.BOXES, *outside):
        x,y,dx,dy = (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2
        add(box, (dx,dy,.8), (x,y,.8), (.29,.37,.4))
        add(box, (dx+.0005,dy+.0005,.007), (x,y,.103), (.13,.17,.18))

    for axis, plane, center, z, radius, rgb in arena.SIGNS:
        if axis == 0:
            p = (plane,center,z)
            rot = ((0,0,1), (1,0,0), (0,1,0))
        else:
            p = (center,plane,z)
            rot = ((1,0,0), (0,0,1), (0,-1,0))
        add(disk, (radius*1.18,.001,0), p, (.11,.13,.15), rot)
        add(disk, (radius,.002,0), p, np.array(rgb)/255., rot)
    return shapes


class Locomotion:
    """One independent robot. reset() restores STAND, no implicit recovery after a fall."""
    dt = DT

    def __init__(self, form='walk', *, vin=6.0):
        if form not in ('walk', 'roll'):
            raise ValueError('form must be walk or roll')
        if not 5.7 <= vin <= 7.65:
            raise ValueError('voltage outside the simulation comparison range')
        from arena import clearance
        self._clearance = clearance
        self.form = form
        self.vin = float(vin)
        self.m, self.d, self.bam, self.names = _plant(form, self.vin)
        self.net, md = _session(POLICIES[form], self.names)
        self.pose = _session(POLICIES['pose'], self.names)[0] if form == 'walk' else None
        self.scale = 0.8 if form == 'roll' else 1.0
        if form == 'roll' and md['task_id'] != 'Mjlab-Velocity-Swizzle-MicroDuck':
            raise ValueError('roll requires the swizzle policy with heading-error observation')
        self.q = self.m.jnt_qposadr[self.m.actuator_trnid[:, 0]]
        self.v = self.m.jnt_dofadr[self.m.actuator_trnid[:, 0]]
        self.zero = self.m.key('STAND').qpos[self.q].astype('float32')
        if not np.allclose(self.zero, np.fromstring(md['default_joint_pos'], sep=','), atol=.00051):
            raise ValueError('reference pose mismatch')
        self.base = self.m.body('trunk_base').id
        self.camera = self.m.camera('head_camera').id
        self._renderer = None
        self._render_size = None
        self._owner = None
        self._vis = mj.MjvOption()
        self._vis.geomgroup[3:] = 0
        self.reset()
        self._calibrate_camera()

    def _calibrate_camera(self):
        # The stock camera's -Z points inside the head. Configure optical +x
        # forward, -y image right and +z image up in STAND, only for this model.
        i = self.camera
        body = self.m.cam_bodyid[i]
        rb = self.d.xmat[body].reshape(3, 3)
        axes = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
        mj.mju_mat2Quat(self.m.cam_quat[i], (rb.T @ axes).flatten())
        self.m.cam_pos[i] += rb.T @ np.array([.008, 0., 0.])
        self.m.cam_fovy[i] = 54.
        mj.mj_forward(self.m, self.d)

    def reset(self):
        m, d = self.m, self.d
        m.dof_frictionloss[self.v] = 0.
        m.dof_damping[self.v] = 0.
        mj.mj_resetData(m, d)
        d.qpos[:7] = (0, 0, .1385 if self.form == 'roll' else .12, 1, 0, 0, 0)
        d.qpos[self.q] = self.zero
        self.bam.reset()
        self.bam.q_target[:] = self.zero
        self.last = np.zeros(14, np.float32)
        self.obs = np.zeros((1, 61), np.float32)
        self.pan = self.tilt = self.drive = self.yaw_ref = 0.
        self.speed_est = self.pivot_level = 0.
        self.rejected = ''
        self.gait = 'pose' if self.form=='walk' else 'roll'
        self.fallen = False
        mj.mj_forward(m, d)
        return self.state()

    def _yaw(self):
        r = self.d.xmat[self.base]
        return math.atan2(r[3], r[0])

    def _roll_pivot(self, err, wz):
        # Heading alone saturates near 25 deg in the 6 V plant. Mild leg
        # motion below the reversing threshold unlocks the passive wheels.
        # A turn still displaces the base, especially after releasing drive.
        level = -.28 * min(1., abs(wz)/.2)
        self.pivot_level += _clip(level-self.pivot_level, .03)
        return self.pivot_level, _clip(1.2*err + .45*wz, .65)

    def _intent(self, vx, wz):
        self.yaw_ref = _wrap(self.yaw_ref + DT*wz)
        err = _clip(_wrap(self.yaw_ref-self._yaw()), .5)
        self.yaw_ref = _wrap(self._yaw()+err)
        if self.form == 'roll':
            # Swizzle expects a drive level and a signed RELATIVE heading.
            # The 0.003 N m wheel model has a dead zone below about 0.4.
            request = min(.6, .40 + .75*vx) if vx > .005 else 0.
            if vx < -.005:
                request = -.37 + .9 * max(-.15, vx)
            self.drive += _clip(request-self.drive, .02)
            if vx == 0. and wz != 0. and self.drive == 0.:
                return self._roll_pivot(err, wz)
            self.pivot_level = 0.
            return self.drive, err
        request = max(.045, min(.22, vx*.72 + .18*(vx-self.speed_est))) if vx>.005 else 0.
        self.drive += _clip(request - self.drive, .015)
        self.gait = 'pose' if self.drive <= .001 else 'walk'
        if self.gait == 'pose' and not wz:
            self.yaw_ref = self._yaw()
            return 0., 0.
        return self.drive, _clip(.5*wz + 2.1*err, .60)

    def step(self, vx, vy, wz, pan=0.0, tilt=0.0):
        vals = tuple(map(float, (vx, vy, wz, pan, tilt)))
        if not all(math.isfinite(a) for a in vals):
            raise ValueError('non-finite input')
        vx, vy, wz, pan, tilt = vals
        self.rejected = ''
        if abs(vy) > 1e-8:
            self.rejected = 'sideways'
        elif self.form == 'walk' and vx < 0.:
            self.rejected = 'walk_reverse'
        if self.rejected:
            vx = wz = 0.
        if self.fallen:
            return self.state()
        self.pan += _clip(_clip(pan, .42)-self.pan, .018)
        self.tilt += _clip(_clip(tilt, .28)-self.tilt, .014)
        forward, turn = self._intent(min(.25,vx), _clip(wz,.6))
        obs = self.obs[0]
        obs[:3] = self.d.sensor('imu_ang_vel').data
        obs[3:6] = -self.d.xmat[self.base, 6:9]
        obs[6:20] = self.d.qpos[self.q]-self.zero
        obs[20:34] = self.d.qvel[self.v]
        obs[34:48] = self.last
        obs[48:55] = (forward,0.,turn,0.,-self.tilt,self.pan,0.)
        net = self.pose if self.gait=='pose' else self.net
        # The posture policy slips backwards and falls after sustained right
        # turns. Reuse its more stable left turn through anatomical reflection.
        mirror = self.gait == 'pose' and wz < 0.
        inputs = _reflect_pose(self.obs) if mirror else self.obs
        action = net.run(None, {net.get_inputs()[0].name:inputs})[0][0]
        self.last = action[_MIRROR]*_AXIS if mirror else action
        if not np.isfinite(self.last).all():
            self.fallen = True
            raise FloatingPointError('non-finite action')
        for _ in range(4):
            self.bam.update()
            mj.mj_step(self.m, self.d)
        # One control-cycle delay, including head commands.
        self.bam.q_target[:] = self.zero + self.scale*self.last
        # Splice a bounded gimbal reference into the BAM position loop.
        # Leave the recurrent policy action in the observation as originally predicted.
        self.bam.q_target[5:9] = self.zero[5:9] + np.array((0.,-self.tilt,self.pan,0.))
        mj.mj_forward(self.m, self.d)
        yaw = self._yaw()
        speed = self.d.qvel[0]*math.cos(yaw) + self.d.qvel[1]*math.sin(yaw)
        self.speed_est += .05*(speed-self.speed_est)
        if not np.isfinite(self.d.qpos).all() or np.any(self.d.warning.number):
            self.fallen = True
            raise FloatingPointError('invalid dynamics step')
        self.fallen = bool(self.d.qpos[2] < .075 or self.d.xmat[self.base,8] < .5)
        return self.state()

    def hold(self):
        # For a paused simulation, clear stale intents. Do not teleport, forcibly
        # zero measured velocities or pretend passive wheels have a brake.
        self.drive = self.pivot_level = 0.
        self.yaw_ref = self._yaw()
        self.obs[0,48:51] = 0.
        self.rejected = ''

    def state(self):
        d = self.d
        v = d.cam_xmat[self.camera].reshape(3,3)[:,2]
        yaw = self._yaw()
        contact = bool(self._clearance(*d.qpos[:2]) < (.20 if self.form=='roll' else .16))
        return dict(contact=contact, t=float(d.time), x=float(d.qpos[0]), y=float(d.qpos[1]), yaw=yaw,
                    height=float(d.qpos[2]), fallen=self.fallen, form=self.form, gait=self.gait,
                    pan=_wrap(math.atan2(-v[1],-v[0])-yaw), tilt=math.asin(_clip(-v[2],1)),
                    vx=float(d.qvel[0]*math.cos(yaw)+d.qvel[1]*math.sin(yaw)),
                    rejected=self.rejected, drive=float(self.drive+self.pivot_level), turn=float(self.obs[0,50]))

    def render(self, width=640, height=400, view='follow'):
        """RGB uint8. Draw and close on the same thread as the first frame."""
        if view not in ('follow','head'):
            raise ValueError('view must be follow or head')
        if not (16 <= width <= 1280 and 16 <= height <= 960):
            raise ValueError('unsupported render size')
        if self._renderer is not None and self._owner != threading.get_ident():
            raise RuntimeError('call render/close from the render thread')
        if self._render_size != (width,height):
            self.close()
            # OpenGL compiles the visual floor when the context is built.
            # Its rectangular draw extent must already span the whole room.
            self.m.geom("floor").size[:2] = (2.42, 2.42)
            self.m.vis.global_.offwidth = max(width,640)
            self.m.vis.global_.offheight = max(height,480)
            self._renderer = mj.Renderer(self.m, height=height, width=width)
            self._render_size = (width,height)
            self._owner = threading.get_ident()
        if view == 'head':
            cam = self.camera
        else:
            cam = mj.MjvCamera()
            cam.lookat[:] = (*self.d.qpos[:2], .145)
            cam.distance = .48
            cam.azimuth = 137. + math.degrees(self._yaw())
            cam.elevation = -14.
        self._renderer.update_scene(self.d,camera=cam,scene_option=self._vis)
        scene = self._renderer.scene
        # The walk XML draws a 2 m square while the physical plane is infinite.
        # Resize just the visual plane to cover the same room in both variants.
        for g in scene.geoms[:scene.ngeom]:
            if g.type == mj.mjtGeom.mjGEOM_PLANE:
                g.size[:2] = (2.41, 2.41)
                g.reflectance = 0.
        for shape in _arena_geoms():
            if scene.ngeom >= scene.maxgeom:
                raise RuntimeError('MuJoCo visual geometry budget exhausted')
            mj.mjv_initGeom(scene.geoms[scene.ngeom], *shape)
            scene.ngeom += 1
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            if self._owner != threading.get_ident():
                raise RuntimeError('call close from the render thread')
            self._renderer.close()
            self._renderer = self._owner = self._render_size = None
