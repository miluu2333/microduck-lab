from live3 import *
f=load('R3/ttlbase');ids=[v['primitiveId'] for v in f['components'] if v['componentType']=='short_symbol' or (v['x'],v['y']) in [(220,700),(355,735)]];ids+=sorted({w['primitiveId'] for w in f['wires'] if w['net'] in ['VCC5V0_SYS','PWM14_M0','UART3_RX_M1','UART3_TX_M1'] or w['primitiveId'] in ['405f9e8ac28d998b','07e8e77d4f70c0d4','be688929305b020b','f924b534fe276545','8f2d853bb77773b7']});print(len(ids),ids);assert len(ids)==15
steps=[delete(ids)]
for n,l in [('MAIX_3V3',[(220,695,220,730),(370,695,310,695),(495,725,495,755),(470,590,470,615)]),('TX_ENABLE',[(370,685,330,685),(450,695,470,695,470,730)]),('MAIX_UART1_RX',[(375,550,430,550),(470,550,470,545,550,545)]),('MAIX_UART1_TX',[(375,540,430,540)]),('MAIX_SERVO_DIR',[(375,530,430,530),(470,530,470,535,550,535)])]:
 for xy in l:steps.append(wire(n,*xy))
export('R3/logic',ttl,steps)
