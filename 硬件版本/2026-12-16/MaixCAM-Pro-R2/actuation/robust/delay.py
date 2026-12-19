"""Latency belongs to a separate plant-side transport model, inaccessible to policy."""
from collections import deque
from control import np
from protocol import MODES


class Delayed:
    def __init__(self,command,mode,seed):
        assert mode in MODES
        self.command=command
        self.mode=mode
        self.rng=np.random.default_rng(seed+982021)
        self.tick=0
        self.queue=deque()
        self.arrivals=[]
        self.output=command.policy.zero.copy()

    @property
    def events(self):
        return self.command.events

    @property
    def brake_time(self):
        return self.command.brake_time

    def act(self,frame):
        old=self.command.packets
        q=self.command.act(frame)
        if self.command.packets!=old:
            if self.mode=='pulse':slow=old%10>=8
            elif self.mode in ('mix6','mix75'):
                slow=self.rng.random() < (.2 if self.mode=='mix6' else .5)
            else:slow=self.mode=='d10'
            lag=1+int(slow)
            self.queue.append((self.tick+lag,q))
            self.arrivals.append((self.tick,self.tick+lag))
        if self.queue and self.queue[0][0]==self.tick:
            self.output=self.queue.popleft()[1]
        self.tick+=1
        return self.output
