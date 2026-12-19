"""Read stored native archive and two independent snapshots. No calls to EDA."""
from extract import *
from collections import defaultdict
import zipfile
def readjson(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def native(stem):
 build=ROOT/"build";ep=build/(stem+".epro2");pl=build/(stem+".json");pp=build/(stem+"-parts.json")
 data=readjson(pp)["result"]["components"];flat=readjson(pl)
 assert len(data)==len(flat['components'])==92
 parts={m["designator"]:m for m in data}
 readback={m["designator"]:m for m in flat['components']}
 with zipfile.ZipFile(ep) as z:
  raw=z.read(next(n for n in z.namelist()if n.endswith(".epru")))
  lines=raw.decode('utf16'if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else "utf-8-sig").splitlines()
 pcb=readjson(pp)['context']['documentUuid'];footprints=defaultdict(dict);attrs={};net={};components={}
 for line in lines:
  if not line.startswith('{"type":'):continue
  header,v=line.split('||',1)
  key=json.loads(header);t=key["type"]
  if len(v)<3:continue
  if t=="DOCHEAD":
   doc=json.loads(v[:-1]);typ=doc["docType"];uid=doc["uuid"];continue
  if typ=="FOOTPRINT" and t=="PAD":
   b=json.loads(v[:-1]);footprints[uid][b["num"]]=b
  if typ!="PCB" or uid!=pcb or t not in ("ATTR","COMPONENT","PAD_NET"):continue
  b=json.loads(v[:-1])
  if t=="ATTR" and b.get('key')=='Footprint':attrs[b["parentId"]]=b["value"]
  elif t=="COMPONENT":components[key['id']]=b
  elif t=="PAD_NET":
   _,ref,n,pid=json.loads(key['id']);net[(ref,str(n))]=b['padNet']
 assert set(parts)==set(readback)
 out={};plates={}
 for r,m in parts.items():
  other=readback[r];pid=m["primitiveId"];source=components[pid]
  assert all(abs(source[k]-m[k])<.001 for k in ("x","y")),(r,source["x"],m["x"],source["y"],m["y"])
  assert source["layerId"]==m["layer"]
  assert abs(math.remainder(source["angle"]-m["rotation"],360))<.001
  assert all(abs(other[k]-m[k])<.0001 for k in ("x","y","rotation","layer"))
  x,y,ang,l=m['x']*u,m['y']*u,m['rotation'],m['layer']
  b=[m['bbox'][i]*u for i in ('minX','minY','maxX','maxY')]
  ps={};pads={}
  for v in m['pads']:
   n=v['padNumber']
   if n in ps or 'width'not in v:continue
   x0,y0,w,h0=(v[k]*u for k in ('x','y','width','height'))
   ps[n]=[x0-w/2,y0-h0/2,x0+w/2,y0+h0/2]
   if r not in ('J3','J4','J5','J6','R27','R28','R29','U2','U3','U9'):continue
   a0=next(i for i in other["pads"]if i["padNumber"]==n)
   assert all(a0[k]==v[k]for k in ('x','y','net','width','height'))
   if v['net']:assert net[pid,n]==v['net']
   fp=footprints[attrs[pid]][n]
   phi=math.radians(ang);s,c=math.sin(phi),math.cos(phi)
   dx,dy=fp['centerX']*u,fp['centerY']*u*(1 if l==1 else -1)
   px=x+c*dx-s*dy;py=y+s*dx+c*dy
   assert math.hypot(px-x0,py-y0)<.005
   if fp['defaultPad']['padType'] in ("RECT","OVAL","ROUND","ELLIPSE"):
    fw,fh=(fp["defaultPad"][k]*u for k in ("width","height"))
    if abs((ang+fp.get('padAngle',0))%180-90)<.5:fw,fh=fh,fw
    assert max(abs(fw-w),abs(fh-h0))<.005,(r,fw,fh,w,h0)
   pads[n]=dict(net=v["net"],center=[x0,y0],size=[w,h0],type=v["shape"][0],native_center=[px,py],footprint=attrs[pid])
  if pads:plates[r]=pads
  changed=r not in orig or any(abs(a0-b0)>.001 for a0,b0 in zip(orig[r],(x,y,ang,l)))
  out[r]=dict(pos=[x,y,ang,l],bbox=b,h=h(r),model=m['manufacturerId'],pads=ps,moved=changed,through=m['pads'][0]['layer']==12)
 for j,feed in zip(["J3","J4","J5"],["+7V4_LEFT","+7V4_RIGHT","+7V4_HEAD"]):
  assert plates[j]["1"]["net"]==feed and plates[j]["2"]["net"]=="GND" and plates[j]["1"]["center"][1]>plates[j]["2"]["center"][1]
 write("native-pads.json",plates)
 write("parts.json",dict(source=str(pp),sha256=sha(pp),sources={p.name:sha(p)for p in (ep,pl,pp)},parts=out))
 if not Path("stage0-parts.json").exists():return
 old=read("stage0-parts.json")["parts"]
 d=sorted([(max(abs(v-z)for v,z in zip(m['bbox'],old[r]['bbox'])),r)for r,m in out.items()if m['pos'][3]==2],reverse=True)
 print("max bottom bbox change",d[:8])
 print("J4",plates['J4'])
if __name__=='__main__':native(sys.argv[1]if len(sys.argv)>1 else 'placed')

