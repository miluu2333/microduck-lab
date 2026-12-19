"""Cross-mode mission with explicit phase guards. The simulator pose never resets."""
from dataclasses import dataclass
import math
from senses import Gimbal
import arena

PHASES = {
    "lap": ("line", "1/5 赛道一圈", 85.),
    "pivot": ("centering", "2/5 收速并回正云台", 8.),
    "approach": ("brain", "3/5 联动识别与靠近", 45.),
    "inspect": ("look", "4/5 云台复查目标", 12.),
    "return": ("goal", "5/5 BFS 返回起点", 90.),
    "settle": ("centering", "5/5 确认返航停稳", 5.),
}


@dataclass
class Tour:
    origin: tuple
    phase: str = "lap"
    since: float = 0.
    count: int = 0

    @property
    def label(self):
        return PHASES[self.phase][1]

    def change(self, p, phase):
        self.phase = phase
        self.since = p.robot.state()["t"]
        self.count = 0
        p.mode = PHASES[phase][0]
        p.overlay = {}
        if phase != "settle" or p.form != "walk" or p.engine == "quick":
            p.robot.hold()
        # On arrival let the walking adapter ramp its drive down over real
        # simulation steps rather than forcing the posture network mid-stride.
        p.v = p.w = p.pan = p.tilt = 0.
        p.intent_until = 0.
        p.loss = 0
        p.gimbal = Gimbal()
        if phase == "approach":
            p.brain.reset()
            p.provider, p.fusion = "rua", True
            p.prompt = "寻找红色标志并靠近后停稳"
        if phase == "return":
            p.goal = self.origin
        p.note(self.label)
        p.reason = self.label

    def regulate_return(self,p,s):
        if self.phase!="return" or p.engine=="quick" or p.form!="walk":
            return
        distance=math.hypot(s["x"]-self.origin[0],s["y"]-self.origin[1])
        if p.v>0 and distance<.34:
            p.v=min(p.v,max(.075,.68*distance))
            p.w=max(-.36,min(.36,p.w))

    def accept_hold(self, p):
        # Only a stop in front of the target can start inspection.
        # Search timeout, conflicting ToF and visual evidence never count.
        if self.phase != "approach" or p.distance is None or not .29 < p.distance < .76:
            p.stop("尚未确认红标距离，已暂停综合任务")
            return
        self.change(p, "inspect")

    def update(self, p, s):
        elapsed = s["t"] - self.since
        if elapsed >= PHASES[self.phase][2]:
            p.stop(self.label + "超时，已暂停")
            return
        if self.phase == "lap" and p.laps:
            self.change(p, "pivot")
        elif self.phase == "pivot":
            good = abs(s["pan"]) < .16 and abs(s["tilt"]) < .18 and abs(s["vx"]) < .045
            self.count = self.count + 1 if good else 0
            if elapsed > 1. and self.count >= 3:
                self.change(p, "approach")
        elif self.phase == "inspect":
            marker = p.overlay.get("marker")
            good = marker and abs(marker[0]-arena.CX)<24 and abs(marker[1]-arena.CY)<25
            self.count = self.count + 1 if good else 0
            if elapsed > 1.5 and self.count >= 5:
                self.change(p, "return")
        elif self.phase == "settle":
            err = math.hypot(s["x"]-self.origin[0], s["y"]-self.origin[1])
            self.count = self.count + 1 if abs(s["vx"])<.045 else 0
            if elapsed > .8 and self.count >= 3:
                if err <= .16:
                    p.stop("综合任务完成，距起点 %.1f cm" % (100*err))
                else:
                    p.stop("越过返航范围，已暂停")

