"""Standalone command-line integration. Original Pilot and motion models remain read-only."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
import precision_env  # noqa: F401
from pilot import Pilot
import arena
from fine_return import FineReturn, distance
from streaming import RollingReturn
from realign import RecoveryReturn


class DockPilot(Pilot):
    """Extend only the last, already settled part of an existing tour."""
    fine = None
    streaming = False
    fine_started = None

    def stop(self,reason='手动停止，仿真暂停'):
        if (self.fine is None and self.tour and self.tour.phase=='settle'
                and reason.startswith('综合任务完成') and self.laps==1 and self.owner):
            s=self.robot.state()
            origin=self.tour.origin
            if abs(s['vx'])>=.045 or s['fallen'] or s['contact'] or distance(s,origin)>.16:
                return super().stop('精调前状态不安全')
            self.robot.hold()
            self.mode='precision'
            self.tour=None
            self.v=self.w=0.
            self.fine_started=time.monotonic()
            cls=RollingReturn if self.streaming else RecoveryReturn
            self.fine=cls(self.robot,origin,background=True)
            self.reason='末段精调中'
            self.note(self.reason)
            return
        if self.fine is not None:
            self.fine.close()
        return super().stop(reason)

    def tick(self,now=None):
        if self.mode!='precision':
            return super().tick(now)
        now=time.monotonic() if now is None else now
        if not self.owner or now>=self.lease:
            return self.stop('设备心跳超时，已暂停')
        if now-self.fine_started>180 or now-self.started>300:
            return self.stop('精调超时，已暂停')
        self.ticks+=1
        if self.ticks%5==0 or now-self.captured>.095:
            self._sense(now)
        if now-self.captured>.4:
            return self.stop('感知已过期，已暂停')
        before=self.robot.state()
        if arena.clearance(before['x'],before['y'])<.43 or (self.distance is not None and self.distance<.28):
            return self.stop('精调空间不足，已暂停')
        after=self.fine.step()
        if after['t']>before['t']:
            self.steps+=1
            self.meters+=math.hypot(after['x']-before['x'],after['y']-before['y'])
        if after['fallen'] or after['contact']:
            self.fault=after['fallen']
            return self.stop('失稳或空间不足，已暂停')
        if self.fine.done:
            if self.fine.success:
                return self.stop(f'返航检验通过，停车 {self.fine.stop_mm:.3f} mm，2 秒后 {self.fine.after_mm:.3f} mm')
            return self.stop(f'返航检验未通过，{self.fine.reason}')
        self.reason=('末段预测中' if self.fine.planning else
                     '校验停车前后两秒' if self.fine.phase=='validate' else '末段精调中')

    def close(self):
        if self.fine is not None:
            self.fine.close()
        super().close()


def key_stop():
    if not sys.stdin.isatty():
        return False
    try:
        import msvcrt
    except ImportError:
        return False
    return msvcrt.kbhit() and msvcrt.getwch().lower() in ('q',' ','\x1b')


def run(args):
    p=DockPilot(args.engine,args.form)
    p.streaming=args.streaming
    prev=None
    stages=[]
    rows=[]
    seq=0
    keeps=0
    start=time.monotonic()
    def send(op,**params):
        nonlocal seq,keeps
        seq+=1
        if op=="keep":keeps+=1
        p.command(dict(op=op,stamp=time.monotonic(),epoch=p.epoch,client='precision_cli',seq=seq,**params))

    try:
        print('本地仿真。按 Ctrl+C 或 Q 停止。',flush=True)
        send('voice',text='执行综合任务')
        next_keep=start+.24
        while not p.paused:
            now=time.monotonic()
            if key_stop() or (args.stop_after is not None and now-start>=args.stop_after):
                send('stop')
                break
            if p.owner and now>=p.lease:
                p.stop('设备心跳超时，已暂停')
                break
            if now>=next_keep and (args.drop_after is None or now-start<args.drop_after):
                send('keep')
                next_keep=now+.24
            if p.pending and not args.realtime:
                try:
                    p.pending[2].result(.020)
                except TimeoutError:
                    pass
            p.tick()
            s=p.robot.state()
            stage=p.tour.phase if p.tour else p.mode
            if p.fine is not None and stage!='idle':
                stage='planning' if p.fine.planning else p.fine.phase
            if prev!=stage:
                stages.append([stage,s['t'],s['x'],s['y'],s['yaw']])
                print(f"{s['t']:7.2f} s   {stage:10}   {1000*math.hypot(s['x'],s['y']):8.3f} mm",flush=True)
                prev=stage
            if not rows or s['t']!=rows[-1][0]:
                rows.append([s['t'],s['x'],s['y'],s['yaw'],s['vx'],s['height'],s['fallen'],
                             1000*math.hypot(s['x'],s['y']),stage])
            if args.realtime or (args.streaming and p.fine is not None):
                time.sleep(max(0.,.020-(time.monotonic()-now)))
            elif p.fine and p.fine.planning:
                time.sleep(.006)
    except KeyboardInterrupt:
        send('stop')
    finally:
        p.close()
    summary=dict(engine=args.engine,form=args.form,streaming=args.streaming,
                 steps=p.steps,laps=p.laps,heartbeats=keeps,message=p.reason,
                 success=bool(p.fine and p.fine.success and p.reason.startswith('返航检验通过')),
                 stages=stages,wall_s=time.monotonic()-start)
    if p.fine:
        summary.update(plans=p.fine.plans,stop_mm=p.fine.stop_mm,after_mm=p.fine.after_mm,
                       max_mm=p.fine.max_mm,precision_status=p.fine.reason)
    dest=HERE/'pilot_runs'
    dest.mkdir(exist_ok=True)
    key=args.engine+'_'+args.form+('_stream' if args.streaming else '')
    if args.stop_after is not None or args.drop_after is not None or '手动停止' in p.reason:
        key+='_drop' if args.drop_after is not None else '_stop'
    if not summary['success'] and not key.endswith(('_drop','_stop')):
        key+='_failed'
    (dest/(key+'.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    with (dest/(key+'.csv')).open('w',encoding='utf8',newline='')as file:
        writer=csv.writer(file)
        writer.writerow(['time_s','x_m','y_m','yaw_rad','vx_m_s','height_m','fallen','err_mm','stage'])
        writer.writerows(rows)
    print(p.reason,flush=True)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='原 Pilot 综合仿真与返航精调')
    ap.add_argument('--engine',choices=['ft','physics'],default='ft')
    ap.add_argument('--form',choices=['walk','roll'],default='walk')
    ap.add_argument('--streaming',action='store_true',help='试验模式，预测期间也执行零指令物理步')
    ap.add_argument('--realtime',action='store_true',help='全程按 50 Hz 节拍运行')
    ap.add_argument('--stop-after',type=float,help='在指定墙钟秒数后发送停车')
    ap.add_argument('--drop-after',type=float,help='从指定墙钟秒数起停止心跳')
    result=run(ap.parse_args())
    raise SystemExit(0 if result['success'] else 2)
