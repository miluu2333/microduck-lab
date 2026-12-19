"""One active desktop simulation, cooperative cancellation; no device access."""
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4
from contracts import parse_command
from search import Search
from sim_field import SimField
from demo import export

class DeskSession:
    def __init__(self, out, *, factory=SimField, seconds=30, engine=None):
        if not 0 < seconds <= 300: raise ValueError('invalid session duration')
        self.out, self.factory, self.seconds = out, factory, seconds
        self.engine=engine
        self.lock=Lock(); self.thread=None; self.cancel=Event(); self.state={'status':'idle'}

    def submit(self, text, scenario='target'):
        try: task=parse_command(text)
        except ValueError: return {'status':'rejected'}
        with self.lock:
            if task=='status': return self.state.copy()
            active=self.thread is not None and self.thread.is_alive()
            if task=='stop':
                self.cancel.set()
                return {'status':'stopping' if active else 'idle','id':self.state.get('id')}
            if task!='red_marker' or active: return {'status':'refused'}
            id=uuid4().hex; self.cancel=Event(); deadline=monotonic()+self.seconds
            self.state={'status':'running','id':id}; self.thread=Thread(target=self._execute,args=(id,scenario,text,deadline))
            self.thread.start(); return self.state.copy()

    def _execute(self,id,scenario,text,deadline):
        try:
            abort=lambda:self.cancel.is_set() or monotonic()>=deadline
            if self.engine:
                result,evidence=self.engine(scenario,self.out/id,abort)
            else:
                field=self.factory(scenario); solver=Search(field,cancelled=abort)
                result=solver.run(); evidence=solver.evidence
                result.update(source='simulation',route_basis='simulated displacement; not odometry',stop_calls=field.stops)
            if result['status']=='cancelled' and not self.cancel.is_set():
                result.update(status='incomplete',reason='deadline'); result['events'][-1].update(status='incomplete',reason='deadline')
            result.update(id=id,scenario=scenario,command=text)
            export(self.out/id,result,evidence)
            end={k:result[k] for k in ('id','status','reason','steps')}
        except Exception as exc:
            end={'id':id,'status':'fault','reason':f'{type(exc).__name__}: {exc}'}
        with self.lock:self.state=end

    def join(self,timeout=None):
        if self.thread:self.thread.join(timeout)
        with self.lock:return self.state.copy()
