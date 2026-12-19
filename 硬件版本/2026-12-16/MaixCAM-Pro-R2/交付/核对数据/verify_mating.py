"""Read-only alignment against saved MaixCAM Pro socket opening coordinates.
Numbers refer to the same TOP view in the original assembly. Do not mirror again."""
from pathlib import Path
import csv,math,json,sys
from verify_portable import HERE,load,read_export,unpack,release
if not __debug__:raise SystemExit('Use ordinary Python without -O')
# H2 and H3 are oppositely oriented. Pin 1 coordinates taken from 60174
# assembly orientation and signal names from schematic page 5.
pinout={'H2':'GND GND 5V_OUT 5V_OUT A19 A18 A29 A28'.split(),
        'H3':'3V3 3V3 GND GND A16 A22 A17 A23 A15 A25 A27 A24'.split()}
net={'A28':'MAIX_SERVO_DIR_N','A19':'MAIX_UART1_TX','A18':'MAIX_UART1_RX',
 'GND':'GND','A29':'','5V_OUT':'','3V3':'MAIX_3V3','A27':'TOF_A27','A15':'TOF_A15',
 'A16':'H3_A16_TX0','A17':'H3_A17_RX0','A22':'TOF_SPI4_SCK','A23':'TOF_SPI4_MISO',
 'A25':'TOF_SPI4_MOSI','A24':'TOF_SPI4_CS'}
targets={'A28':'R2 上拉，R1 → U1.1 / U1.7','A19':'R4 → U1.2','A18':'R18 ← U1.3','GND':'GND','5V_OUT':'NC，防反供','A29':'NC，预留'}
def socket(sku,header):
 openings=sku[header]['openings'];count=len(pinout[header])
 assert len(openings)==count
 cols=sorted(set(x for x,y in openings),reverse=header=='H2')
 rows=sorted(set(y for x,y in openings),reverse=header=='H2')
 assert len(cols)==count//2 and len(rows)==2
 assert all(abs(abs(u-v)-2.54)<.00002 for seq in (cols,rows)for u,v in zip(seq,seq[1:]))
 return {1+2*cols.index(x)+rows.index(y):(x,y) for x,y in openings}
def mapping():
 doc=load('official-step-anchors.json');a=doc['3D_MaixCAM_Pro_60174_2024-11-15.step'];b=doc['MaixCAM_Pro_60173.step']
 assert 'H3'not in b and socket(a,'H2')==socket(b,'H2')
 assert abs((a['H2']['box'][5]-a['H3']['box'][5])-1.4)<.0001
 _,native=unpack(read_export(release))
 facts={v['designator']:{int(p['padNumber']):p for p in v['pads']}for v in load('placed.json')['components']}
 pre={v['designator']:{int(p['padNumber']):p for p in v['pads']}for v in load('before.json')['components']}
 for k in ['J1','J2','J7','U9','U2','U3']:
  assert {int(i):v for i,v in native[k]['pads']}=={i:v['net']for i,v in facts[k].items()}
  assert all(tuple(v.get(z)for z in ('x','y','rotation','layer'))==tuple(pre[k][i].get(z)for z in ('x','y','rotation','layer'))for i,v in facts[k].items())
 rows=[['顶视扩展板','扩展板X_mm','扩展板Y_mm','60174主板','主板口X_mm','主板口Y_mm','中心差_mm','主板功能','修改前','R2实际网名','对应端','60173几何复核']]
 for k,h in [('J1','H2'),('J2','H3')]:
  mate=socket(a,h);used=set()
  for n,p in sorted(facts[k].items()):
   x=p['x']*.0254;y=p['y']*.0254
   result=sorted((math.dist((x,y),pos),i)for i,pos in mate.items())
   delta,i=result[0];assert delta<.001<result[1][0]and i not in used
   used.add(i)
   wire=pinout[h][i-1]
   assert p['net']==net[wire],(k,n,p['net'],net[wire])
   if k=='J2':
    assert facts['J7'][i]['net']==p['net']
    other='J7.'+str(i)
    assert i==[11,12,9,10,7,8,5,6,3,4,1,2][n-1]
   else:
    other=targets[wire]
    assert i==[7,8,5,6,3,4,1,2][n-1]
   rows.append([k+'.'+str(n),f'{x:.6f}',f'{y:.6f}',h+'.'+str(i),*[f'{u:.6f}'for u in mate[i]],f'{delta:.9f}',wire,pre[k][n]['net']or'NC',p['net']or'NC',other,'H2 同坐标'if k=='J1'else'未识别同名 H3，待量实物'])
  assert used==set(mate)
 assert {p['net']for p in facts['J1'].values()}&{p['net']for p in facts['J2'].values()}=={'GND'}
 for k,wires in {'R1':['TX_EN_N','MAIX_SERVO_DIR_N'],'R2':['MAIX_3V3','MAIX_SERVO_DIR_N'],'R4':['SERVO_TX','MAIX_UART1_TX'],'R18':['SERVO_RX','MAIX_UART1_RX']}.items():
  assert [facts[k][n]['net']for n in (1,2)]==wires
 assert len(rows)==21
 return rows
if __name__=='__main__':
 rows=mapping();f=HERE/'排针对接与配准.csv'
 if '--emit'in sys.argv and Path(__file__).parent.name=='build':
  with f.open('w',encoding='utf-8-sig',newline='')as o:csv.writer(o).writerows(rows)
 with f.open('r',encoding='utf-8-sig',newline='')as o:assert list(csv.reader(o))==rows
 print('PASS 20/20 sockets on 60174. Max CAD centre difference',max(float(row[6])for row in rows[1:]),'mm. 60173 H2 only. No physical tolerance claim.')

