from audit76 import *
import layout4 as la
from legplan import parse
from html import escape as esc
from base64 import b64encode
from collections import Counter
import math
la.startup('final-parts.json')
marks=parse('final')
W,H=board.bounds[2:]
cops=read('final.json')['copper']
pa='#4276c6';pb='#008b84';aux='#a26823';io='#50647d';serv='#356361';mix='#a34d28'
def cat(r):
 if r in ('U4','F1','RP1','C10','C11','C12','C13','C14','C15','C17','C40','C41','R8','R9','R10','R21','R22','L1','R27'):return pa
 if r in ('U5','F2','RP2','C20','C21','C22','C23','C24','C25','C27','C42','C43','R11','R12','R13','R23','R24','L2','R28'):return pb
 if r in ('U9','U2','U3','C2'):return mix
 if r in ('J1','J2','J7','J6','U1','R1','R2','R3','R4','C1','R7','R17','R18'):return io
 return aux
def draw(side):
 def pt(x,y):return (x if side==1 else W-x,H-y)
 def path(g,attr):
  q=' '.join('%.4f,%.4f'%pt(x,y) for x,y in g.exterior.coords)
  return '<polygon points="'+q+'" '+attr+'/>'
 def rect(g,attr,rx=.19):
  x,y,xx,yy=g.bounds
  X,Y=pt(x if side==1 else xx,yy)
  return f'<rect x="{X:.4f}" y="{Y:.4f}" width="{xx-x:.4f}" height="{yy-y:.4f}" rx="{rx}" {attr}/>'
 def circ(x,y,r,attr):
  X,Y=pt(x,y)
  return f'<circle cx="{X:.4f}" cy="{Y:.4f}" r="{r:.4f}" {attr}/>'
 def txt(x,y,s,h,w,fill,wt='700'):
  X,Y=pt(x,y)
  return f'<text x="{X:.4f}" y="{Y+.35*h:.4f}" font-family="Arial, sans-serif" text-anchor="middle" font-size="{h:.3f}" font-weight="{wt}" textLength="{w:.3f}" lengthAdjust="spacingAndGlyphs" fill="{fill}">{esc(s)}</text>'
 out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="PCB {side}" viewBox="{-1.5 if side==1 else -9.65} -6.15 73.80 53.45">']
 add=out.append
 add(path(board,'fill="#153238" stroke="#0b4247" stroke-width=".21"'))
 add(rect(fan,'fill="none" stroke="#93c6c3" stroke-width=".085" stroke-dasharray=".45 .23"',.5))
 for m in cops['lines']:
  if m['layer']!=side:continue
  sx,sy=pt(m['startX']*u,m['startY']*u);ex,ey=pt(m['endX']*u,m['endY']*u)
  add(f'<line x1="{sx:.4f}" x2="{ex:.4f}" y1="{sy:.4f}" y2="{ey:.4f}" stroke="#6e9799" stroke-width="{m["lineWidth"]*u:.4f}" opacity=".61" stroke-linecap="round"/>')
 for m in cops['vias']:
  add(circ(m['x']*u,m['y']*u,m['diameter']*u*.5,'fill="#d3ab63"'))
  add(circ(m['x']*u,m['y']*u,m['holeDiameter']*u*.5,'fill="#0b151c"'))
 for m in cops['fills']:
  assert m['layer']==12 and len(cops['fills'])==9
  bb=m['bbox'];x=(bb['minX']+bb['maxX'])*u/2;y=(bb['minY']+bb['maxY'])*u/2;radius=(bb['maxX']-bb['minX']-m['lineWidth'])*u/2
  add(circ(x,y,radius,'fill="#f7fafa" stroke="#8fb4b2" stroke-width=".09"'))
  if radius>5:
   add(txt(x,y+.58,'FAN',1.40,2.97,'#557675'))
   add(txt(x,y-1.08,'15 x 15 mm',1.06,5.65,'#557675','500'))
 for r in sorted(la.loc,key=nat):
  layer=la.loc[r][3]
  if layer!=side and not la.th(r):continue
  color=cat(r); c=la.a[r]
  add('<g class="dev" data-ref="'+r+'"><title>'+esc(r+' · '+bom[r]['Manufacturer Part']+' '+bom[r].get('Value',''))+'</title>')
  if layer==side:
   add(rect(la.gg[r],f'fill="{color}" fill-opacity=".76" stroke="{color}" stroke-width=".115"',.17))
   if r in ['C2','C14','C24','C17','C27','C40','C41','C42','C43']:
    g=la.gg[r];x,y=g.centroid.coords[0];qx,qy,qxx,qyy=g.bounds
    add(circ(x,y,min(qxx-qx,qyy-qy)/2-.11,'fill="none" stroke="#dceefc" stroke-opacity=".64" stroke-width=".105"'))
  assert len(la.pads[r])==len(c['pads'])
  for z,pad in zip(la.pads[r],c['pads']):
   ns=pad['net']or'NC';number=pad['padNumber'];x=pad['x']*u;y=pad['y']*u
   assert math.dist((x,y),z.centroid.coords[0])<.025,(r,number)
   color={'GND':'#a6c3cf','+7V4_SERVO':'#ff8852','VBAT_3S':'#ffbc6c','DATA':'#b4f6ab'}.get(ns,'#e1bf7f'if ns!='NC'else'#8a9aab')
   add(f'<g class="pin" data-net="{esc(ns)}"><title>{r}.{number} · {esc(ns)}</title>')
   add(path(z,f'fill="{color}" stroke="#102534" stroke-width=".042"'))
   if pad['layer']==12:
    add(circ(x,y,.235*min(pad['width'],pad['height'])*u,'fill="#0d2229"'))
   if ns==net and r in ('U9','U2','U3'):
    add(circ(x,y,1.02,'fill="none" stroke="#ff935a" stroke-width=".145"'))
   add('</g>')
  add('</g>')
 for k,m in marks.items():
  if m.side!=side:continue
  x,y=m.ref()
  t='#f8f9f4' if m.own else '#f8e7ab'
  if m.label=='7.4V':t='#ffa470'
  if not m.own and m.label in ('EasyDuck R4','MaixCAM Pro','FAN 15x15'):t='#b6ece3'
  add(txt(x,y,m.label,m.height*1.10,m.width*.99,t))
 add('</svg>')
 svg=''.join(out)
 return svg
if __name__=='__main__':
 for i in (1,2):
  svg=draw(i)
  Path('p'+str(i)+'.svg').write_text(svg,'utf-8')
  print(i,len(svg),svg.count('<text'),svg.count('class="pin"'))


