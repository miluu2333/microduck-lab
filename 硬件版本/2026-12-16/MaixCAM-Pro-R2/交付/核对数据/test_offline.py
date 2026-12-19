"""Fault-injection checks on in-memory plain copies. Never edits source files."""
from unittest.mock import patch
from copy import deepcopy
from functools import lru_cache
import verify_portable as audit
import unittest,hashlib
if not __debug__:raise SystemExit('Do not run with -O')
baseline=audit.HERE/'基准_修改前.epro2'
raw_archive={p:audit.read_export(p)for p in [baseline,audit.release]}
simple=lru_cache(None)(audit.load)
def component(ref,data):
 return next(e for e in data['components'].values()if e['props']['Designator']==ref)
def pcb(ref,data):
 return next(e for e in data['result']['components'] if e['designator']==ref)
def pad(ref,pin,data):
 return next(e for e in pcb(ref,data)['pads']if e['padNumber']==str(pin))
def inject_fault(filename,mutate):
 d=deepcopy(simple(filename))
 mutate(d)
 def fake(s):return d if s==filename else simple(s)
 with patch.object(audit,'load',fake),patch.object(audit,'read_export',lambda p:raw_archive[p]):
  return audit.crosscheck()
class NetConsistency(unittest.TestCase):
 def test_source(self):
  a=audit.crosscheck()
  self.assertEqual(a['archive_sha256'],'693520f72743d48710e7498436283039ebf7c7fc8a9382ba4391a5e46b853da1')
  d=audit.load('复核摘要.json')
  self.assertEqual(audit.json.loads(audit.json.dumps(a)),d)
 def test_fixed_connections(self):
  for ref,pin,net in [('J2',6,'MAIX_SERVO_DIR'),('J7',8,'MAIX_SERVO_DIR_N'),('J1',6,'MAIX_UART1_RX'),
                      ('U2',2,'+7V4_RIGHT'),('U9',2,'+7V4_LEFT'),('U3',2,'+7V4_HEAD'),
                      ('J3',1,'+7V4_HEAD'),('J4',1,'VBAT_3S'),('J5',2,'+7V4_HEAD')]:
   with self.subTest(ref=ref,pin=pin):
    with self.assertRaises(AssertionError):
     inject_fault('sch-netlist.json',lambda d:component(ref,d)['pinInfoMap'][str(pin)].update(net=net))
 def test_feedback_and_enable(self):
  for ref in ('R2','RP1','RP2','RP3','R9','R13','R15'):
   with self.subTest(ref=ref):
    with self.assertRaises(AssertionError):
     inject_fault('sch-netlist.json',lambda d:component(ref,d)['props'].update(Value='0Ω'))
 def test_pin_locations(self):
  for ref in ('J1','J2','J7','U9','U2','U3'):
   with self.subTest(ref=ref):
    def alter(d):
     pt=pad(ref,1,d);pt['x']+=0.0001/.0254
    with self.assertRaises(AssertionError):
     inject_fault('placed-parts.json',alter)
 def test_wrong_pcb_net(self):
  for ref,pin,net in [('J2',1,'MAIX_3V3'),('U9',2,'+7V4_LEFT'),('J4',1,'GND')]:
   with self.subTest(ref=ref):
    with self.assertRaises(AssertionError):
     inject_fault('placed-parts.json',lambda d:pad(ref,pin,d).update(net=net))
 def test_copper_outline_and_rules(self):
  for mut in [lambda d:d.update(routedLines=1),lambda d:d['copper']['vias'].append({'x':-1}),
              lambda d:d.update(outline=[]),lambda d:d['copper']['regions'].clear(),lambda d:d.update(rules=[])]:
   with self.subTest(mut=mut):
    with self.assertRaises(AssertionError):inject_fault('placed.json',mut)
 def test_outside_scope(self):
  z=deepcopy(raw_archive[audit.release])
  other=next(d for uid,d in z['docs'].items()if d['kind']=='PCB'and uid!=audit.PCB and not d['deleted'])
  other['sha256']='7'*64
  with patch.object(audit,'read_export',lambda p:z if p==audit.release else raw_archive[p]):
   with self.assertRaises(AssertionError):audit.crosscheck()
 def test_historical_poured(self):
  a,b=[audit.unpack(raw_archive[p])[0]for p in (baseline,audit.release)]
  self.assertFalse(a['POUR'] or b['POUR'])
  self.assertEqual(set(b['POURED']),{'["POURED","e620"]','["POURED","e724"]'})
  self.assertEqual(a['POURED'],b['POURED'])
  self.assertEqual(set(len(r['pourFill']) for r in b['POURED'].values()),{103,29})
  self.assertTrue(all(set(o)=={'pourFill'}for o in b['POURED'].values()))
if __name__=='__main__':unittest.main(verbosity=2)
